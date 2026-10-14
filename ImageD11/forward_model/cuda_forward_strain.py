# -*- coding: utf-8 -*-
# Author: Haixing Fang
# Email: haixingfang868@gmail.com
"""Preparation for sparse-pixel strain refinement; no fitting or CUDA launch yet.

Initialize one sample-frame stretch strain per grain while preserving every
voxel orientation. Select a conservative illumination subset of sparse data,
optionally restricted by detector ROIs supplied by a later forward projector.
NumPy-only preparation is intentional: importing this module creates no CUDA
context. Excluded frames/pixels are unobserved here, NOT measured zeros.
"""
from __future__ import division

import copy
import logging
import numpy as np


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
    if sizes.ndim == 0:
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
    ub = np.einsum('ij,njk,kl->nil', np.linalg.inv(stretch).T, selected_u, reference)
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
