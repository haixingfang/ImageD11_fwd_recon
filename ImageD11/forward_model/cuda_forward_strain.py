# -*- coding: utf-8 -*-
# Author: Haixing Fang
# Email: haixingfang868@gmail.com
"""Sparse-pixel elastic strain refinement for scanning 3DXRD.

Initialize one sample-frame stretch strain per grain while preserving every
voxel orientation. Select a conservative illumination subset of sparse data,
optionally restricted by detector ROIs supplied by a later forward projector.
Use CUDA forward events or a supplied N x 25 table. The CPU profile fit keeps
the measured pixels fixed. Missing sparse pixels are unobserved, not zeros.
"""
from __future__ import division

import copy
import logging
import math
import numpy as np
from numba import njit

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def strain_to_stretch(strain=None):
    """Convert six sample-frame stretch-strain components to a positive stretch.
    Args:
        strain: Dimensionless [xx, yy, zz, xy, xz, yz]; None means zero strain.
            Shears are tensor components, not engineering shear strains.
    Returns:
        stretch: Symmetric positive-definite matrix V = I + E_sample.
    Raises:
        ValueError: If components are nonfinite or the stretch is not positive.
    """
    values = np.zeros(6) if strain is None else np.asarray(strain, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError('strain must contain six finite components: xx, yy, zz, xy, xz, yz.')
    xx, yy, zz, xy, xz, yz = values
    stretch = np.array([[1 + xx, xy, xz], [xy, 1 + yy, yz], [xz, yz, 1 + zz]])
    if np.linalg.eigvalsh(stretch).min() <= 0:
        raise ValueError('I + E_sample must be positive definite.')
    return stretch


def _unit_to_mm(unit):
    """Return the conversion from an explicitly named length unit to mm."""
    if unit not in ('um', 'mm'):
        raise ValueError("Length unit must be 'um' or 'mm'.")
    return 0.001 if unit == 'um' else 1.0


def _mask_3d(value, name):
    """Validate a binary yx or zyx mask and normalize it to zyx."""
    array = np.asarray(value)
    if array.ndim not in (2, 3) or not np.isin(array, [0, 1]).all():
        raise ValueError('{} must be a binary 2D or 3D mask.'.format(name))
    return array.astype(bool, copy=True)[np.newaxis] if array.ndim == 2 else array.astype(bool, copy=True)


def initialize_grain_strain(DS, grain_mask, B0, strain=None, voxel_size_unit='um', position_offset_mm=None):
    """Initialize a grain-average sample-frame stretch without modifying DS.
    Args:
        DS: Grain map with U and voxel_size; mask, labels and phase_ids optional.
            Spatial axes are zyx, or yx for a single slice. U ends in (3, 3).
        grain_mask: Binary mask in the full DS grid, not a cropped grain image.
            If labels/phase_ids exist, selection must contain one indexed grain
            and one indexed phase. Invalid selected orientations raise an error.
        B0: Explicit unstrained crystal reciprocal basis (3, 3), normally in
            inverse angstroms. DS['B'] is deliberately NOT used as a reference.
        strain: Initial [xx, yy, zz, xy, xz, yz], dimensionless; default all zero.
        voxel_size_unit: 'um' or 'mm' for DS['voxel_size'], independent of dty.
            Voxel size is a scalar or three lengths ordered zyx.
        position_offset_mm: Optional xyz translation added to centered DS voxel
            coordinates. Default zero, following get_voxel_list_from_DS.
    Returns:
        grain: Independent arrays for mask (zyx), indices_zyx, positions_mm
            (xyz), U, B0, strain, stretch, E_sample and UB. UB[v] is
            inv(stretch).T * U[v] * B0. Also contains voxel_size_mm (zyx),
            bounding_box_mm (two xyz corners including voxel extent), and
            optional grain_id/phase_id. No strain is inferred from orientation.
    """
    mask = _mask_3d(grain_mask, 'grain_mask')
    if not mask.any():
        raise ValueError('grain_mask contains no voxels.')
    rotations = np.asarray(DS['U'])
    if rotations.ndim == 4:
        rotations = rotations[np.newaxis]
    if rotations.shape != mask.shape + (3, 3):
        raise ValueError('DS U and grain_mask must describe the same full spatial grid.')
    if 'mask' in DS:
        sample_mask = _mask_3d(DS['mask'], "DS['mask']")
        if sample_mask.shape != mask.shape or np.any(mask & ~sample_mask):
            raise ValueError('grain_mask must be a subset of DS mask with the same spatial shape.')
    selected_u = rotations[mask].astype(float, copy=True)
    gram = np.einsum('nji,njk->nik', selected_u, selected_u)
    if (not np.isfinite(selected_u).all() or not np.allclose(gram, np.eye(3), atol=0.0001, rtol=0)
            or not np.allclose(np.linalg.det(selected_u), 1, atol=0.0001, rtol=0)):
        raise ValueError('Selected DS U matrices must be finite proper rotations; no repair is applied.')
    reference = np.asarray(B0, dtype=float)
    if reference.shape != (3, 3) or not np.isfinite(reference).all():
        raise ValueError('B0 must be a finite 3 by 3 unstrained reciprocal basis.')
    if np.linalg.det(reference) <= 0 or np.linalg.cond(reference) > 1e12:
        raise ValueError('B0 must be right handed and nonsingular.')
    sizes = np.asarray(DS['voxel_size'], dtype=float)
    if sizes.size == 1:
        sizes = np.repeat(sizes, 3)
    if sizes.shape != (3,) or not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError('voxel_size must be a positive scalar or three positive zyx lengths.')
    sizes = sizes * _unit_to_mm(voxel_size_unit)
    offset = np.zeros(3) if position_offset_mm is None else np.asarray(position_offset_mm, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError('position_offset_mm must contain three finite xyz values.')
    indices = np.argwhere(mask)
    positions = ((indices - np.asarray(mask.shape)/2.0 + 0.5)*sizes)[:, ::-1] + offset
    stretch = strain_to_stretch(strain)
    values = np.zeros(6) if strain is None else np.asarray(strain, dtype=float).copy()
    ub = compute_strained_UB(selected_u, reference, strain)
    bounds = np.array([positions.min(axis=0) - sizes[::-1]/2, positions.max(axis=0) + sizes[::-1]/2])
    grain = dict(mask=mask, indices_zyx=indices, positions_mm=positions, U=selected_u,
                 B0=reference.copy(), strain=values, stretch=stretch, E_sample=stretch - np.eye(3),
                 UB=ub, voxel_size_mm=sizes, bounding_box_mm=bounds, strain_frame='sample')
    for key, output_key in [('labels', 'grain_id'), ('phase_ids', 'phase_id')]:
        if key in DS:
            array = np.asarray(DS[key])
            if array.ndim == 2:
                array = array[np.newaxis]
            if array.shape != mask.shape:
                raise ValueError('{} does not match the spatial grid.'.format(key))
            ids = np.unique(array[mask])
            if len(ids) != 1 or not np.isfinite(ids[0]) or ids[0] < 0 or ids[0] != int(ids[0]):
                raise ValueError('Selected {} must contain one nonnegative integer ID.'.format(key))
            grain[output_key] = int(ids[0])
    return grain


def _integer_vector(value, name):
    """Validate integer counts/offsets without silently truncating floats."""
    array = np.asarray(value)
    if array.dtype.kind not in 'iu' or np.any(array < 0) or np.any(array >= 2**63):
        raise ValueError('{} must contain nonnegative int64-compatible integers.'.format(name))
    return array.astype(np.int64, copy=False).ravel()


def _sparse_layout(sparse):
    """Check rectangular scan layout, accepting legacy end or current start offsets."""
    nrot_value = np.asarray(sparse['nr_rot_per_dty'])
    if nrot_value.ndim != 0 or nrot_value.dtype.kind not in 'iu' or nrot_value <= 0:
        raise ValueError('nr_rot_per_dty must be a positive integer.')
    nrot = int(nrot_value)
    dtys = np.asarray(sparse['dtys'], dtype=float)
    if dtys.ndim != 1 or not len(dtys) or not np.isfinite(dtys).all():
        raise ValueError('dtys must be a nonempty finite vector.')
    counts = _integer_vector(sparse['nnzs'], 'nnzs')
    if counts.size != len(dtys)*nrot:
        raise ValueError('nnzs must contain exactly one count per dty/rotation frame.')
    pixel_count = len(sparse['rows'])
    for key in ('rows', 'cols', 'intensities'):
        array = np.asarray(sparse[key])
        if array.ndim != 1 or len(array) != pixel_count:
            raise ValueError('{} must be a vector aligned with rows.'.format(key))
    # Sum in Python integers before cumsum so an int64 overflow cannot be hidden.
    if sum(int(value) for value in counts) != pixel_count:
        raise ValueError('Sum of nnzs must equal the sparse pixel count.')
    ends = np.cumsum(counts, dtype=np.int64)
    starts = ends - counts
    expected_dty = starts[::nrot]
    offsets = _integer_vector(sparse['dty_indices'], 'dty_indices')
    if not np.array_equal(offsets, expected_dty):
        raise ValueError('dty_indices disagrees with nnzs.')
    relative = _integer_vector(sparse['nnzs_sum'], 'nnzs_sum')
    base = np.repeat(offsets, nrot)
    if np.array_equal(relative, starts - base):
        convention = 'start'
    elif np.array_equal(relative, ends - base):
        convention = 'end'
    else:
        raise ValueError('nnzs_sum must contain relative frame start or legacy end offsets.')
    rots = np.asarray(sparse['rots'], dtype=float)
    if rots.shape != counts.shape or not np.isfinite(rots).all():
        raise ValueError('rots must contain the actual finite angle for every frame.')
    if 'rot_start_each_dty' in sparse:
        origins = np.asarray(sparse['rot_start_each_dty'])
        if origins.shape != dtys.shape or not np.isfinite(origins).all():
            raise ValueError('rot_start_each_dty must contain one finite angle per translation scan.')
    return nrot, dtys, rots, counts, starts, convention


def extract_grain_sparse_pixels(sparse_cuda_dict, grain, beam_width, omega_half_width,
                               y0=0.0, dty_unit='um', dty_margin=0.0, detector_rois=None,
                               dty_positions_kind=None, pixel_keys=(), return_pixel_indices=False, verbose=1):
    """Extract conservative grain illumination frames and optional detector ROIs.
    Args:
        sparse_cuda_dict: Existing rows/cols/intensities, nnzs, nnzs_sum,
            dty_indices, dtys, rots and nr_rot_per_dty dictionary. rots is per
            frame in degrees; repeated scans and their original order survive.
        grain: Result of initialize_grain_strain, using the full DS grid.
        beam_width: Full retained beam support width in dty units, not a Gaussian
            FWHM unless truncation at that width is intentional. Must be positive.
        omega_half_width: Half exposure interval in degrees, 0 for point angles.
            Required explicitly; used to conservatively bound angular motion.
        y0: Rotation-axis translation in dty units, matching the forward model.
        dty_unit: 'um' or 'mm' for dtys, dty_positions, y0, beam_width and margin.
        dty_margin: Additional nonnegative translation uncertainty in dty units.
        detector_rois: Optional (N, 5) rectangles [original_frame, row_min,
            row_max, col_min, col_max], with half-open bounds in pixel coordinates.
            Rectangles are unioned; frames without an ROI are excluded. Supply
            already expanded ROIs covering strain/geometry/profile uncertainty.
            None keeps ALL stored detector pixels in selected frames. No detector
            projection or automatic strain-dependent ROI generation is done here.
        dty_positions_kind: 'frame' or 'pixel' for optional dty_positions; None
            infers from length unless ambiguous, in which case it raises.
        pixel_keys: Extra first-axis pixel-aligned fields to copy/subset. Known
            gxyz, ds, eta_deg and rot_angles are handled automatically.
        return_pixel_indices: Also return int64 indices into the supplied pixel
            arrays. Default False avoids an extra 8 bytes per retained pixel.
        verbose: Log retained frame/pixel counts when at least 1.
    Returns:
        subset: Independent arrays, original dty/rotation grid, zero nnzs for
            excluded frames, rebuilt int64 relative START offsets and absolute
            dty offsets. All input values/dtypes/order are preserved for pixels.
        selection: frame_mask, source_frame_indices, detector_rois, counts,
            units and input_offset_convention; optional source_pixel_indices.
            Keep this alongside subset: exclusion is NOT a measured zero.
    Notes:
        Uses dty = y0 - x*sin(omega) - y*cos(omega), matching cuda_forward_calc.
        The projected bounding box includes voxel extent, beam width and angular
        motion. It can over-select holes/disconnected parts; it does not assign
        intensity exclusively to this grain or filter by intensity/completeness.
        Z illumination and general tilted scan axes are not inferred. Extraction
        assumes the existing single-slice scanning geometry. It reads no raw
        images and cannot restore background removed by sparse thresholding.
    """
    nrot, dtys, rots, counts, starts, convention = _sparse_layout(sparse_cuda_dict)
    scale = _unit_to_mm(dty_unit)
    parameters = np.asarray([beam_width, omega_half_width, y0, dty_margin], dtype=float)
    if (not np.isfinite(parameters).all() or beam_width <= 0 or dty_margin < 0
            or not 0 <= omega_half_width <= 180):
        raise ValueError('Use positive beam_width, nonnegative margin, and omega_half_width in [0, 180].')
    bounds = np.asarray(grain['bounding_box_mm'], dtype=float)/scale
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] < bounds[0]):
        raise ValueError('grain bounding_box_mm must contain two finite ordered xyz corners.')
    nframes = len(counts)
    npixels = len(sparse_cuda_dict['rows'])
    per_pixel = set(['rows', 'cols', 'intensities', 'gxyz', 'ds', 'eta_deg', 'rot_angles'])
    reserved = set(['nnzs', 'nnzs_sum', 'dty_indices', 'dtys', 'rots', 'nr_rot_per_dty', 'rot_start_each_dty', 'dty_positions'])
    if set(pixel_keys) & reserved:
        raise ValueError('pixel_keys must not override scan metadata; use dty_positions_kind for dty_positions.')
    for key in pixel_keys:
        if key not in sparse_cuda_dict:
            raise ValueError('Requested pixel field {} is missing.'.format(key))
    per_pixel.update(pixel_keys)
    frame_low = np.repeat(dtys, nrot)
    frame_high = frame_low.copy()
    kind = None
    if dty_positions_kind not in (None, 'frame', 'pixel'):
        raise ValueError("dty_positions_kind must be None, 'frame' or 'pixel'.")
    if 'dty_positions' in sparse_cuda_dict:
        positions = np.asarray(sparse_cuda_dict['dty_positions'])
        if positions.ndim != 1:
            raise ValueError('dty_positions must be one dimensional.')
        kind = dty_positions_kind
        if kind is None:
            if len(positions) == nframes and len(positions) == npixels:
                raise ValueError('Ambiguous dty_positions length; specify dty_positions_kind.')
            kind = 'frame' if len(positions) == nframes else 'pixel'
        if kind == 'frame':
            if positions.shape != (nframes,) or not np.isfinite(positions).all():
                raise ValueError('Frame dty_positions must have one finite value per frame.')
            frame_low = positions.astype(float, copy=True)
            frame_high = frame_low.copy()
        else:
            if positions.shape != (npixels,):
                raise ValueError('Pixel dty_positions must have one value per sparse pixel.')
            per_pixel.add('dty_positions')
            for frame in np.flatnonzero(counts):
                block = positions[starts[frame]:starts[frame] + counts[frame]]
                if not np.isfinite(block).all():
                    raise ValueError('Pixel dty_positions contains nonfinite values.')
                frame_low[frame], frame_high[frame] = block.min(), block.max()
    # Validate aligned fields before allocating any retained pixel arrays.
    for key, value in sparse_cuda_dict.items():
        array = np.asarray(value) if isinstance(value, (np.ndarray, list, tuple)) else None
        if key in per_pixel:
            if array is None or array.ndim == 0 or array.shape[0] != npixels:
                raise ValueError('{} must have a first axis aligned with sparse pixels.'.format(key))
        elif key not in reserved and array is not None and array.ndim and array.shape[0] == npixels:
            raise ValueError('Declare pixel-aligned field {} in pixel_keys.'.format(key))
    # Exact projection of the spatial bounding box at frame centers.
    corners = np.array([[x, y] for x in bounds[:, 0] for y in bounds[:, 1]])
    angle = np.radians(rots)
    projected = y0 - corners[:, 0, None]*np.sin(angle) - corners[:, 1, None]*np.cos(angle)
    radius = np.sqrt(np.sum(corners**2, axis=1)).max()
    angular_margin = 2*radius*np.sin(np.radians(omega_half_width)/2)
    margin = beam_width/2 + dty_margin + angular_margin
    lower, upper = projected.min(axis=0) - margin, projected.max(axis=0) + margin
    frame_mask = (frame_high >= lower) & (frame_low <= upper)
    roi_groups = None
    rois = None
    if detector_rois is not None:
        rois = np.asarray(detector_rois, dtype=float)
        if rois.ndim != 2 or rois.shape[1] != 5 or not np.isfinite(rois).all():
            raise ValueError('detector_rois must be a finite (N, 5) array.')
        frames = rois[:, 0]
        if np.any(frames != np.floor(frames)) or np.any(frames < 0) or np.any(frames >= nframes):
            raise ValueError('Detector ROI frame indices must refer to original frames.')
        if np.any(rois[:, 2] <= rois[:, 1]) or np.any(rois[:, 4] <= rois[:, 3]):
            raise ValueError('Detector ROI upper bounds must exceed lower bounds.')
        roi_groups = {}
        for row in rois:
            roi_groups.setdefault(int(row[0]), []).append(row[1:])
        roi_frame_mask = np.zeros(nframes, dtype=bool)
        roi_frame_mask[frames.astype(np.int64)] = True
        frame_mask &= roi_frame_mask
    # Store slices for full frames and local indices only for detector-filtered
    # frames. Never allocate a mask or a frame-index vector over the full dataset.
    pieces = []
    new_counts = np.zeros(nframes, dtype=np.int64)
    for frame in np.flatnonzero(frame_mask & (counts > 0)):
        start, end = starts[frame], starts[frame] + counts[frame]
        index = slice(start, end)
        if roi_groups is not None:
            rows = np.asarray(sparse_cuda_dict['rows'])[index]
            cols = np.asarray(sparse_cuda_dict['cols'])[index]
            keep = np.zeros(len(rows), dtype=bool)
            for row_min, row_max, col_min, col_max in roi_groups[frame]:
                keep |= (rows >= row_min) & (rows < row_max) & (cols >= col_min) & (cols < col_max)
            index = np.flatnonzero(keep) + start
            new_counts[frame] = len(index)
        else:
            new_counts[frame] = end - start
        if new_counts[frame]:
            pieces.append((index, int(new_counts[frame])))
    retained = int(new_counts.sum())
    subset = {}
    for key, value in sparse_cuda_dict.items():
        array = np.asarray(value) if isinstance(value, (np.ndarray, list, tuple)) else None
        if key in per_pixel:
            output = np.empty((retained,) + array.shape[1:], dtype=array.dtype)
            cursor = 0
            for index, size in pieces:
                output[cursor:cursor + size] = array[index]
                cursor += size
            subset[key] = output
        elif key not in ('nnzs', 'nnzs_sum', 'dty_indices'):
            subset[key] = copy.deepcopy(value)
    cumulative = np.cumsum(new_counts, dtype=np.int64)
    absolute_starts = cumulative - new_counts
    subset['nnzs'] = new_counts
    subset['dty_indices'] = absolute_starts[::nrot].copy()
    subset['nnzs_sum'] = absolute_starts - np.repeat(subset['dty_indices'], nrot)
    selection = dict(frame_mask=frame_mask, source_frame_indices=np.arange(nframes, dtype=np.int64),
                     detector_rois=None if rois is None else rois.copy(), dty_unit=dty_unit, dty_positions_kind=kind,
                     source_pixel_count=npixels, selected_pixel_count=retained,
                     input_offset_convention=convention, excluded_pixels_are_zeros=False)
    if return_pixel_indices:
        indices = np.empty(retained, dtype=np.int64)
        cursor = 0
        for index, size in pieces:
            indices[cursor:cursor + size] = np.arange(index.start, index.stop) if isinstance(index, slice) else index
            cursor += size
        selection['source_pixel_indices'] = indices
    if verbose >= 1:
        logging.info('Grain subset retains {} / {} stored pixels in {} / {} candidate frames.'.format(
            retained, npixels, np.count_nonzero(frame_mask), nframes))
    return subset, selection


def compute_strained_UB(U, B0, strain=None):
    """Apply a shared sample-frame stretch to one or more crystal-to-sample rotations.
    Args:
        U: Rotation matrix or array (N, 3, 3).
        B0: Strain-free reciprocal basis [1/Angstrom], without 2*pi.
        strain: Tensor components [xx, yy, zz, xy, xz, yz].
    Returns:
        UB: V**(-T) U B0, with the same leading dimensions as U.
    """
    inverse = np.linalg.inv(strain_to_stretch(strain)).T
    return np.einsum('ij,...jk,kl->...il', inverse, U, B0)


class _ProjectionError(ValueError):
    """A trial left the physical domain of a selected diffraction branch."""


def _event_geometry(grain, peaks, p, y0):
    """Cache fixed voxel geometry and the Bragg branch of each CUDA event."""
    zyx = np.asarray(peaks[:, 1:4], dtype=np.int64)
    shape = grain['mask'].shape
    if np.any(zyx != peaks[:, 1:4]) or np.any(zyx < 0) or np.any(zyx >= shape):
        raise ValueError('Invalid forward voxel indices.')
    voxel = np.full(shape, -1, dtype=np.int64)
    voxel[grain['mask']] = np.arange(len(grain['U']))
    idx = voxel[tuple(zyx.T)]
    if np.any(idx < 0):
        raise ValueError('Forward events refer to voxels outside this grain.')
    w = np.radians(p.get('wedge', 0.))
    wedge = [[np.cos(w), 0., np.sin(w)], [0., 1., 0.], [-np.sin(w), 0., np.cos(w)]]
    sample = np.dot(wedge, p['S'])
    pos = grain['positions_mm'][idx]
    ref = np.einsum('nij,nj->ni', np.dot(grain['U'], grain['B0'])[idx], peaks[:, 12:15])
    omega = np.radians(peaks[:, 9].astype(float))
    start = np.dot(sample, np.linalg.inv(grain['stretch']).T)
    gx, gy = np.dot(ref, start[:2].T).T
    side = np.where(gx*np.sin(omega) + gy*np.cos(omega) >= 0., 1., -1.)
    return dict(pos=pos, rotated=np.dot(pos, sample.T), sample=sample, ref=ref,
                omega=omega, side=side, p=p, y0=y0)


def _project_events(events, strain):
    """Solve Bragg's law and intersect the tilted detector using cuda_forward_calc conventions."""
    p = events['p']
    wavelength = p['wavelength']
    transform = np.dot(events['sample'], np.linalg.inv(strain_to_stretch(strain)).T)
    gx, gy, gz = np.dot(events['ref'], transform.T).T
    radius = np.hypot(gx, gy)
    target = -0.5*wavelength*(gx*gx + gy*gy + gz*gz)
    if np.any(np.abs(target) >= radius):
        raise _ProjectionError('Strain moves a reflection through a Bragg turning point.')
    # Keep the sign of the transverse scattering vector at the supplied omega.
    omega = events['omega']
    angle = events['side']*np.arccos(target/radius) - np.arctan2(gy, gx)
    angle = omega + (angle - omega + np.pi) % (2*np.pi) - np.pi
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = events['pos'].T
    shift = -x*s - y*c
    rx, ry, rz = events['rotated'].T
    origin = np.column_stack((rx*c - ry*s, rx*s + ry*c + shift, rz))
    ray = np.column_stack((1. + wavelength*target, wavelength*(gx*s + gy*c), wavelength*gz))
    detector = np.asarray(p['RotDet'])
    delta = origin - [p['Lsam2det'], p['dety00'], p['detz00']]
    denom = np.dot(ray, detector[:, 0])
    if np.any(np.abs(denom) < 1.e-10):
        raise _ProjectionError('Diffracted ray is parallel to the detector.')
    distance = -np.dot(delta, detector[:, 0])/denom
    if np.any(distance <= 0):
        raise _ProjectionError('Detector intersection lies behind the voxel.')
    dy, dz = np.dot(delta + distance[:, None]*ray, detector[:, 1:]).T
    fc = p['dety0'] + (1. if p['flip_lr_flag'] else -1.)*dy/p['pixelysize']
    sc = p['detz0'] + (1. if p['flip_ud_flag'] else -1.)*dz/p['pixelzsize']
    return np.column_stack((events['y0'] + shift*1000., np.degrees(angle), fc, sc))


def strain_jacobian(grain, fwd_peaks, p, y0, step=1.e-6):
    """Differentiate the four forward coordinates on fixed reflection branches.
    Args:
        grain: initialize_grain_strain output for a single grain.
        fwd_peaks: CUDA N x 25 array for this grain, including voxel indices and HKLs.
        p: Geometry from pars_conversion.convert_ImageD11pars2p.
        y0: Axis position [um]. step is a dimensionless central difference increment.
    Returns:
        positions, jacobian: (N, 4) and (N, 4, 6) in um, deg, pixel, pixel per unit strain.
            Coordinate order is dty, omega, detector column and detector row.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError('Supply a positive strain increment.')
    events = _event_geometry(grain, fwd_peaks, p, y0)
    start = grain['strain']
    return _project_events(events, start), _coordinate_derivatives(events, start, step, False)


def _coordinate_derivatives(events, start, step, rms):
    """Reduce derivatives one component at a time when only RMS values are needed."""
    jac = np.empty((4, 6) if rms else (len(events['ref']), 4, 6))
    for j, delta in enumerate(np.eye(6)*step):
        diff = _project_events(events, start + delta) - _project_events(events, start - delta)
        diff[:, 1] = (diff[:, 1] + 180.) % 360. - 180.
        diff /= 2.*step
        jac[..., j] = np.sqrt(np.mean(diff**2, axis=0)) if rms else diff
    return jac


def _positive_vector(value, size, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all() or np.any(vector <= 0):
        raise ValueError('{} requires {} positive finite values.'.format(name, size))
    return vector


def _match_profiles(peaks, sparse, window, unit, assignment):
    """Freeze the experimental observations once across all competing grains."""
    from ImageD11.forward_model import cuda_sparse_tomo as tomo
    dt, dw, radius = _positive_vector(window, 3, 'window')
    if assignment not in ('nearest', 'exclusive'):
        raise ValueError("Use 'nearest' or 'exclusive'.")
    matches, layout, dty = tomo._prepare_matches(peaks, sparse, dt, dw, radius, unit, 200000)
    rots, starts = layout[2], layout[4]
    scale = _unit_to_mm(unit)*1000.
    blocks = []
    for pixels, idx, ambiguous in matches:
        frame = np.searchsorted(starts, pixels, side='right') - 1
        blocks.append(np.column_stack((dty[frame]*scale, rots[frame], sparse['cols'][pixels],
                                       sparse['rows'][pixels], sparse['intensities'][pixels], idx, ambiguous)))
    if not blocks:
        return {}
    data = np.concatenate(blocks)
    if not np.isfinite(data).all() or np.any(data[:, 4] < 0):
        raise ValueError('Invalid experimental intensity or scan coordinate.')
    ids = peaks[data[:, 5].astype(np.int64), 0]
    order = np.argsort(ids)
    grains, start = np.unique(ids[order], return_index=True)
    result = {}
    for gid, a, b in zip(grains, start, np.r_[start[1:], len(order)]):
        rows = data[order[a:b]]
        conflicts = int(rows[:, 6].sum())
        if assignment == 'exclusive':
            rows = rows[rows[:, 6] == 0]
        result[int(gid)] = (rows, conflicts)
    return result


def prepare_strain_refinement(grain, peaks, observations, p, y0, sigma, window, frame_width, holdout_every=None):
    """Prepare one fixed set of measured profile samples and their voxel contributions.
    Args:
        grain: Output of initialize_grain_strain for this label.
        peaks: Grain-specific CUDA events, N x 25.
        observations: Rows [dty_um, omega_deg, fc, sc, intensity, local forward row, ...].
        p, y0: Converted detector geometry and rotation-axis offset [um].
        sigma: Gaussian standard deviations [beam_um, rocking_deg, detector_fc_px, detector_sc_px].
        window: Fixed initial matching limits [dty_um, omega_deg, detector_radius_px].
        frame_width: Full rotation exposure [deg], zero for point sampling.
        holdout_every: Reserve every nth distinct Friedel pair of HKLs for validation.
    Returns:
        fit: Compact array dictionary for the fixed set of observed pixels, or None
            if no reflection has three samples and a nonconstant measured profile.
    """
    sigma = _positive_vector(sigma, 4, 'sigma')
    dt, dw, radius = _positive_vector(window, 3, 'window')
    if not np.isfinite(frame_width) or frame_width < 0 or frame_width > 180:
        raise ValueError('Expected frame_width in [0, 180] degrees.')
    if holdout_every is not None and (not isinstance(holdout_every, (int, np.integer)) or holdout_every < 2):
        raise ValueError('holdout_every must be an integer >= 2.')
    if not len(observations):
        return None
    keys = np.column_stack((peaks[:, 12:15], peaks[:, 11] > 0)).astype(np.int64)
    hkle, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    owner = group[observations[:, 5].astype(np.int64)]
    # Group by hkl/eta branch and sort voxel events by translation for bounded searches.
    order = np.lexsort((peaks[:, 8], group))
    rows = np.argsort(owner)
    limits = np.r_[0, np.cumsum(np.bincount(group, minlength=len(hkle)))]
    cuts = np.r_[0, np.cumsum(np.bincount(owner, minlength=len(hkle)))]
    use, samples, first, last, groups, labels = [], [], [], [], [], []
    offset = 0
    for j, key in enumerate(hkle):
        obs = observations[rows[cuts[j]:cuts[j+1]]]
        if len(obs) < 3 or np.ptp(obs[:, 4]) == 0:
            continue
        inds = order[limits[j]:limits[j+1]]
        coord = peaks[inds, 8].astype(float)
        first.append(offset + np.searchsorted(coord, obs[:, 0] - dt))
        last.append(offset + np.searchsorted(coord, obs[:, 0] + dt, side='right'))
        groups.append(np.full(len(obs), len(labels), dtype=np.int64))
        use.append(inds)
        labels.append(key)
        samples.append(obs[:, :5])
        offset += len(inds)
    if not use:
        return None
    events = peaks[np.concatenate(use)]
    obs = np.concatenate(samples)
    labels = np.asarray(labels)
    group = np.concatenate(groups)
    held = np.zeros(len(labels), dtype=bool)
    if holdout_every is not None:
        hkl = labels[:, :3]
        sign = np.sign(hkl[np.arange(len(hkl)), np.argmax(hkl != 0, axis=1)])
        pairs = np.unique(hkl*sign[:, None], axis=0, return_inverse=True)[1].ravel()
        held = (pairs + 1) % holdout_every == 0
    geometry = _event_geometry(grain, events, p, y0)
    coords = _project_events(geometry, grain['strain'])
    initial = events[:, [8, 9, 18, 19]].astype(float)
    mismatch = coords - initial
    mismatch[:, 1] = (mismatch[:, 1] + 180.) % 360. - 180.
    if (not np.isfinite(mismatch).all() or np.any(np.abs(mismatch[:, :2]) > [dt, dw])
            or np.any(np.hypot(mismatch[:, 2], mismatch[:, 3]) > radius)):
        raise ValueError('Forward table disagrees with B0, initial strain or geometry beyond the supplied window.')
    counts = np.bincount(group)
    measured = _normalise(obs[:, 4], group, counts)
    return dict(grain=grain, observations=obs, group=group, hkle=labels, held=held, sigma=sigma,
                measured=measured, counts=counts,
                first=np.concatenate(first), last=np.concatenate(last), frame_width=float(frame_width),
                initial=initial, window=np.asarray(window, dtype=float), events=geometry,
                sensitivity_rms=_coordinate_derivatives(geometry, grain['strain'], 1.e-6, True))


@njit
def _profile_values(obs, initial, positions, first, last, sigma, window, width):
    """Sum the contributing voxel responses at each observed detector pixel."""
    values = np.zeros(len(obs))
    half = width/2.
    for i in range(len(obs)):
        total = 0.
        for j in range(first[i], last[i]):
            # Keep the neighbourhood fixed even when a trial strain moves the spot.
            if abs((initial[j, 1] - obs[i, 1] + 180.) % 360. - 180.) > window[1]:
                continue
            if (initial[j, 2] - obs[i, 2])**2 + (initial[j, 3] - obs[i, 3])**2 > window[2]**2:
                continue
            dt = (positions[j, 0] - obs[i, 0])/sigma[0]
            dy = (positions[j, 2] - obs[i, 2])/sigma[2]
            dz = (positions[j, 3] - obs[i, 3])/sigma[3]
            dw = (positions[j, 1] - obs[i, 1] + 180.) % 360. - 180.
            if width == 0.:
                rocking = math.exp(-0.5*(dw/sigma[1])**2)
            else:
                den = math.sqrt(2.)*sigma[1]
                rocking = 0.5*(math.erf((dw + half)/den) - math.erf((dw - half)/den))
            total += rocking*math.exp(-0.5*(dt*dt + dy*dy + dz*dz))
        values[i] = total
    return values


def _normalise(values, group, counts):
    """Remove the mean and normalize each observed reflection to unit L2 contrast."""
    centred = values - (np.bincount(group, weights=values)/counts)[group]
    norm = np.sqrt(np.bincount(group, weights=centred*centred))
    return centred/np.maximum(norm[group], np.finfo(float).tiny)


def compute_strain_residuals(strain, fit):
    """Compare measured and simulated profiles at fixed samples for all reflections.
    Args:
        strain: Six sample-frame components.
        fit: Prepared grain from prepare_strain_refinement.
    Returns:
        residuals: One signed difference per observed pixel. Both profiles have
            their own per-reflection mean and contrast removed.
    """
    positions = _project_events(fit['events'], strain)
    values = _profile_values(fit['observations'], fit['initial'], positions, fit['first'], fit['last'],
                             fit['sigma'], fit['window'], fit['frame_width'])
    group = fit['group']
    simulated = _normalise(values, group, fit['counts'])
    flat = np.bincount(group, weights=simulated**2) < 0.5
    residual = simulated - fit['measured']
    residual[flat[group]] = -2.*fit['measured'][flat[group]]
    return residual


def refine_grain_strain(fit, max_strain, max_nfev=40, max_condition=None):
    """Fit a constant sample-frame elastic strain while fixing every voxel orientation.
    Args:
        fit: Prepared profiles for a single grain.
        max_strain: Positive absolute component bound, dimensionless and below 1/3.
        max_nfev: Evaluation budget for the bounded least-squares solver.
        max_condition: Optional rejection limit on the strain-profile Jacobian condition.
    Returns:
        result: Candidate, fit status, conditioning, shifts and train/validation errors.
            Errors are mean squared profile distances per reflection, not per pixel.
    """
    from scipy.optimize import least_squares
    if not 0 < max_strain < 1./3.:
        raise ValueError('Require 0 < max_strain < 1/3 for positive stretch throughout the search.')
    if max_condition is not None and not max_condition >= 1.:
        raise ValueError('max_condition must be at least one.')
    start = fit['grain']['strain']
    if np.any(np.abs(start) >= max_strain):
        raise ValueError('Initial strain must be inside the supplied bounds.')
    held = fit['held']
    check = held[fit['group']]
    train = ~check
    info = dict(nr_reflections=len(held), nr_holdout=int(held.sum()), nr_samples=len(check),
                sensitivity_rms=fit['sensitivity_rms'])
    if train.sum() < 6:
        info['status'] = 'insufficient_data'
        return info

    def objective(e):
        return compute_strain_residuals(e, fit)[train]

    def errors(residual):
        by_group = np.bincount(fit['group'], weights=residual**2)
        return by_group[~held].mean(), by_group[held].mean() if held.any() else np.nan

    before, held_before = errors(compute_strain_residuals(start, fit))
    solution = least_squares(objective, start, bounds=(-max_strain, max_strain),
                             loss='soft_l1', x_scale='jac', max_nfev=max_nfev)
    after, held_after = errors(compute_strain_residuals(solution.x, fit))
    singular = np.linalg.svd(solution.jac, compute_uv=False)
    rank = int(np.sum(singular > singular[0]*np.sqrt(np.finfo(float).eps)))
    condition = singular[0]/singular[-1] if singular[-1] > 0 else np.inf
    delta = _project_events(fit['events'], solution.x) - fit['initial']
    delta[:, 1] = (delta[:, 1] + 180.) % 360. - 180.
    shifts = np.array([np.max(np.abs(delta[:, 0])), np.max(np.abs(delta[:, 1])),
                       np.max(np.hypot(delta[:, 2], delta[:, 3]))])
    status = 'ok'
    if not solution.success:
        status = 'not_converged'
    elif rank < 6 or (max_condition is not None and condition > max_condition):
        status = 'poor_conditioning'
    elif np.any(solution.active_mask):
        status = 'at_bound'
    elif np.any(shifts >= fit['window']):
        status = 'outside_window'
    elif after > before:
        status = 'training_worse'
    elif held.any() and held_after > held_before:
        status = 'validation_worse'
    info.update(status=status, strain=solution.x, rank=rank, condition=condition, singular_values=singular,
                train_before=before, train_after=after, held_before=held_before, held_after=held_after,
                nfev=solution.nfev, max_shift=shifts)
    return info


def _store_strain(output, grain, strain):
    """Store effective crystal basis with the original U so the CUDA product U B remains exact."""
    mask = grain['mask']
    ub = compute_strained_UB(grain['U'], grain['B0'], strain)
    output['B'][mask] = np.einsum('nji,njk->nik', grain['U'], ub)
    output['UB'][mask] = ub
    output['UBI'][mask] = np.linalg.inv(ub)
    output['eps_sample'][mask] = strain_to_stretch(strain) - np.eye(3)


def refine_grainmap_strain(dset_file, phase_str, DS, sparse_cuda_dict, y0, sigma, window, max_strain,
                           grain_ids=None, dsmax=None, SF_normalized=None, B0=None, initial_strain=None,
                           sparse_dty_unit='um', frame_width=None, assignment='nearest', holdout_every=None,
                           max_nfev=40, max_condition=None, fwd_peaks=None, geometry=None, verbose=1):
    """Refine selected grains jointly for pixel assignment and independently for profile fitting.
    Args:
        dset_file, phase_str: ImageD11 dataset and phase. Use one indexed slice and phase.
        DS: Labelled map with U, B and voxel_size [um unless voxel_size_unit is 'mm'].
        sparse_cuda_dict: Raw or filtered rectangular sparse scans.
        y0, sparse_dty_unit: Axis offset and motor units ('um' or 'mm').
        sigma: Measured Gaussian widths [beam_um, rocking_deg, detector_fc_px, detector_sc_px].
        window: Fixed matching bounds [dty_um, omega_deg, detector_radius_px].
        max_strain: Absolute component bound, e.g. 0.002 means 2000 microstrain.
        grain_ids: Competing labels, or None for all indexed grains of this phase.
        dsmax, SF_normalized: CUDA projection settings used to generate the reference events.
        B0: Strain-free reciprocal basis without 2*pi. Defaults to the dataset phase.
        initial_strain: Initial six components shared by the selected grains, default zero.
        frame_width: Exposure [deg], defaults to the absolute scan step.
        assignment: 'nearest' or 'exclusive' for ambiguous experimental pixels.
        holdout_every: Optional stride for withholding entire HKL/Friedel groups.
        max_nfev, max_condition: Solver budget and optional condition-number rejection limit.
        fwd_peaks: Optional N x 25 reference events projected at B0 and initial_strain.
        geometry: Optional converted parameters. With B0, frame_width and fwd_peaks this
            permits a completely offline CPU fit without loading the dataset.
        verbose: Log status for each grain when positive.
    Returns:
        result: DS with accepted effective B, UB, UBI and eps_sample, and grains by ID.
            Unchanged fields share memory with DS. Regenerate forward peaks for tomography.
            The effective B need not be triangular. Original quality metrics are not rescored.
    """
    from ImageD11.forward_model import cuda_sparse_tomo as tomo
    from ImageD11.forward_model.cuda_tomo_refinement import get_grain_properties
    ids = sorted(get_grain_properties(DS, grain_ids=grain_ids))
    voxel_unit = DS.get('voxel_size_unit', 'um')
    if isinstance(voxel_unit, bytes):
        voxel_unit = voxel_unit.decode('ascii')
    y0_um = y0*_unit_to_mm(sparse_dty_unit)*1000.
    if B0 is None or geometry is None or frame_width is None:
        from ImageD11.sinograms import dataset
        ds = dataset.load(dset_file)
        if B0 is None:
            B0 = ds.get_phases_from_disk().unitcells[phase_str].B
        if geometry is None:
            from ImageD11 import parameters
            from ImageD11.forward_model import pars_conversion
            geometry = pars_conversion.convert_ImageD11pars2p(parameters.read_par_file(ds.parfile))
        if frame_width is None:
            frame_width = abs(ds.ostep)
    labels = np.asarray(DS['labels'])
    if fwd_peaks is None:
        reference = dict(DS)
        reference['B'] = np.array(DS['B'], dtype=float, copy=True)
        selected = np.isin(labels, ids)
        u = DS['U'][selected]
        ub = compute_strained_UB(u, B0, initial_strain)
        reference['B'][selected] = np.einsum('nji,njk->nik', u, ub)
        fwd_peaks = tomo.fwd_peaks_for_grain_ids(
            dset_file, phase_str, ids, DS=reference, dsmax=dsmax, SF_normalized=SF_normalized,
            y0=y0_um/(1000.*_unit_to_mm(voxel_unit)), is_um_by_default=voxel_unit == 'um', verbose=verbose)[0]
        del reference, u, ub
    peaks = np.asarray(fwd_peaks)
    if peaks.ndim != 2 or peaks.shape[1] != 25:
        raise ValueError('Expected an N x 25 forward table with voxel indices.')
    selected = np.isin(peaks[:, 0], ids)
    if not selected.all():
        peaks = peaks[selected]
    observations = _match_profiles(peaks, sparse_cuda_dict, window, sparse_dty_unit, assignment)
    order = np.argsort(peaks[:, 0])
    sorted_ids = peaks[order, 0]
    output = dict(DS)
    for name in ('B', 'UB', 'UBI', 'eps_sample'):
        if name in DS:
            output[name] = np.array(DS[name], dtype=float, copy=True)
        else:
            output[name] = np.full(labels.shape + (3, 3), np.nan)
    results = {}
    for gid in ids:
        if gid not in observations:
            results[gid] = dict(status='no_matches', nr_pixels=0, nr_ambiguous=0)
            continue
        data, conflicts = observations.pop(gid)
        a = np.searchsorted(sorted_ids, gid)
        b = np.searchsorted(sorted_ids, gid, side='right')
        indices = np.sort(order[a:b])
        data[:, 5] = np.searchsorted(indices, data[:, 5].astype(np.int64))
        grain = initialize_grain_strain(DS, labels == gid, B0, initial_strain, voxel_unit)
        fit = None
        try:
            fit = prepare_strain_refinement(grain, peaks[indices], data, geometry, y0_um,
                                            sigma, window, frame_width, holdout_every)
            if fit is None:
                info = dict(status='insufficient_data')
            elif holdout_every is not None and not fit['held'].any():
                info = dict(status='no_holdout')
            else:
                info = refine_grain_strain(fit, max_strain, max_nfev, max_condition)
        except _ProjectionError as exc:
            info = dict(status='invalid_projection', message=str(exc))
        if info['status'] == 'ok':
            _store_strain(output, grain, info['strain'])
        info.update(nr_pixels=len(data), nr_ambiguous=conflicts)
        results[gid] = info
        if verbose:
            logging.info('Strain fit grain {} with {} pixels: {}'.format(gid, len(data), info['status']))
        del fit
    return dict(DS=output, grains=results)
