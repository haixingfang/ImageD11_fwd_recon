"""Select measured sparse pixels around CUDA predictions for scanning 3DXRD.

Example for a scan with translations and voxel sizes in um::

    peaks, cf_fwd, gm = fwd_peaks_for_grain_ids(dset_file, phase_str, [4, 11],
                                               DS=DS, y0=y0)
    sub = match_grain_sparse_pixels(cf_fwd, sparse_cuda_dict, tol_dty, tol_omega, tol_pixel)
    cf = make_cf_for_sinogram(sub, cf_fwd)
    sinos = build_grain_sinograms(cf, ds)
    image = recon_grain(sinos[4], y0, method='iradon')
    image_gpu = recon_grain(sinos[4], y0, method='astra', astra_method='EM_CUDA', niter=100)

Match competing grains together to avoid counting a measured pixel twice.
The sinograms use measured intensities. Unmatched bins have no assigned signal.
"""
from __future__ import division

import logging
from timeit import default_timer as timer
import numpy as np
from numba import njit

from ImageD11.forward_model.cuda_forward_strain import _sparse_layout

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def fwd_peaks_for_grain_ids(dset_file, phase_str, grain_ids,
                            grainmap_file=None, dsmax=None, SF_normalized=None,
                            y0=0, is_um_by_default=True, int_factor=100.0,
                            max_grid_dim=2e9, verbose=1, DS=None):
    """Project selected labels in the original map coordinates without writing fpks_cuda.h5.
    Args:
        dset_file, phase_str: ImageD11 dataset path and phase name.
        grain_ids: One integer label or a sequence of labels from the same phase.
        grainmap_file: TensorMap HDF5 path. The default refined map is used if both inputs are omitted.
        dsmax, SF_normalized: Reciprocal cutoff [1/Angstrom] and ring weights.
        y0, is_um_by_default: Axis offset and map voxel sizes in um if True, mm otherwise.
        int_factor, max_grid_dim, verbose: Options passed to ds_fwd_calc.
        DS: In-memory grain map with labels, U, B and voxel_size. Omit grainmap_file when supplied.
    Returns:
        fwd_peaks, cf_fwd, gm: N x 25 array, columnfile and grain map. Forward dty is always in um.
            For an in-memory map, gm.DS references the input dictionary.
    """
    from ImageD11.forward_model import cuda_forward_calc
    if grain_ids is None:
        raise ValueError('Supply one or more grain IDs.')
    if cuda_forward_calc.forward_calc_kernel is None:
        raise RuntimeError('CUDA forward projection requires PyCUDA and a working forward_calc_kernel.')
    return cuda_forward_calc.ds_fwd_calc(
        dset_file, phase_str, grainmap_file=grainmap_file, dsmax=dsmax,
        SF_normalized=SF_normalized, y0=y0, is_um_by_default=is_um_by_default,
        int_factor=int_factor, max_grid_dim=max_grid_dim, verbose=verbose,
        grain_ids=grain_ids, write_output=False, DS=DS)


def _forward_columns(peaks):
    """Expose the same column views for ds_fwd_calc arrays and io.convert_fwd_peaks_to_cf."""
    names = ('grainID', 'dty', 'omega', 'eta', 'h', 'k', 'l', 'det_pixel_y', 'det_pixel_z')
    if isinstance(peaks, np.ndarray):
        if peaks.ndim != 2 or peaks.shape[1] != 25:
            raise ValueError('Expected an N x 25 forward peak array.')
        return dict((name, peaks[:, i]) for name, i in zip(names, (0, 8, 9, 11, 12, 13, 14, 18, 19)))
    if peaks is None:
        raise ValueError('No forward peaks available.')
    return dict((name, np.asarray(peaks[name])) for name in names)


def _frame_dty(sparse, nrot, dtys, starts, counts, scale):
    """Raw motor readings follow the scan grid. Derived per-pixel dty_positions are in mm."""
    positions = sparse.get('dty_positions')
    if positions is None:
        return np.repeat(dtys, nrot)
    if 'rot_angles' in sparse:
        # compute_gxyz_gpu repeats one motor reading in mm for every pixel of a frame.
        positions = np.asarray(positions)
        if positions.shape != np.shape(sparse['rows']):
            raise ValueError('Filtered dty_positions must be aligned with sparse pixels.')
        measured = np.repeat(dtys, nrot)
        active = counts > 0
        measured[active] = positions[starts[active]].astype(float)*(1000./scale)
        if not np.isfinite(measured).all():
            raise ValueError('Nonfinite filtered dty positions.')
        return measured
    positions = np.asarray(positions, dtype=float).ravel()
    if positions.size != len(dtys)*nrot or not np.isfinite(positions).all():
        raise ValueError('Expected one finite raw dty_positions value per frame.')
    return positions


@njit
def _match_frames(frames, starts, counts, rows, cols, first, last, pred, data, radius, chunk_size, dty, tol_dty, indices, angles, sigma):
    """Search detector rows in each candidate frame. Work space is bounded by one frame or chunk."""
    pixels = []
    matches = []
    ambiguous = []
    confidence = []
    weighted = len(sigma) > 0
    for j in range(len(frames)):
        frame = frames[j]
        start = starts[frame]
        stop = start + counts[frame]
        for begin in range(start, stop, chunk_size):
            end = min(begin + chunk_size, stop)
            z = rows[begin:end]
            size = len(z)
            best = np.full(size, -1, dtype=np.int64)
            distance = np.full(size, np.inf)
            second = np.full(size if weighted else 0, np.inf)
            overlap = np.zeros(size, dtype=np.bool_)
            # Reversed scans and unsorted sparse frames must keep their original indices.
            descending = z[0] > z[-1]
            sorted_z = z[::-1] if descending else z
            ordered = True
            for i in range(1, size):
                if sorted_z[i] < sorted_z[i-1]:
                    ordered = False
                    break
            for k in range(first[j], last[j]):
                p = pred[k]
                if abs(data[p, 7] - dty[j]) > tol_dty:
                    continue
                motor = 0.
                if weighted:
                    dw = (data[p, 8]-angles[frame]+180.) % 360. - 180.
                    motor = ((data[p, 7]-dty[j])/sigma[0])**2 + (dw/sigma[1])**2
                y0, z0 = data[p, 0], data[p, 1]
                lo, hi = 0, size
                if ordered:
                    lo = np.searchsorted(sorted_z, z0 - radius)
                    hi = np.searchsorted(sorted_z, z0 + radius, side='right')
                    if descending:
                        lo, hi = size - hi, size - lo
                for i in range(lo, hi):
                    dz = z[i] - z0
                    if abs(dz) > radius:
                        continue
                    dy = cols[begin+i] - y0
                    r2 = dy*dy + dz*dz
                    if r2 > radius*radius:
                        continue
                    if weighted:
                        r2 = motor + (dy/sigma[2])**2 + (dz/sigma[3])**2
                    previous = best[i]
                    competing = False
                    if previous >= 0:
                        for field in range(2, 7):
                            if data[p, field] != data[previous, field]:
                                competing = True
                                overlap[i] = True
                                break
                    if previous < 0 or r2 < distance[i] or (r2 == distance[i] and indices[p] < indices[previous]):
                        if weighted and competing:
                            second[i] = distance[i]
                        best[i] = p
                        distance[i] = r2
                    elif weighted and competing and r2 < second[i]:
                        second[i] = r2
            for i in range(size):
                if best[i] >= 0:
                    pixels.append(begin + i)
                    matches.append(best[i])
                    ambiguous.append(overlap[i])
                    if weighted:
                        # Only the nearest distinct grain/HKL/eta branch competes with the winner.
                        confidence.append(1./(1. + np.exp(0.5*(distance[i]-second[i]))))
    return np.asarray(pixels, dtype=np.int64), np.asarray(matches, dtype=np.int64), np.asarray(ambiguous, dtype=np.bool_), np.asarray(confidence, dtype=np.float64)


def _half_step(values, circular=False):
    """Use the median nonzero spacing on a sampled axis."""
    steps = np.diff(values)
    if circular:
        steps = (steps + 180.) % 360. - 180.
    steps = np.abs(steps[steps != 0])
    if not steps.size:
        raise ValueError('Supply an explicit tolerance for a single-position axis.')
    return np.median(steps)/2.


def match_grain_sparse_pixels(cf_fwd_sub, sparse_cuda_dict, tol_dty, tol_omega, tol_pixel,
                              sparse_dty_unit='um', batch_size=200000, verbose=1):
    """Select all measured pixels within translation, circular omega and radial detector tolerances.
    Args:
        cf_fwd_sub: Forward columnfile or N x 25 array for one or more grains.
        sparse_cuda_dict: Raw or filtered cuda_sparse_pixel dictionary with rectangular scans.
        tol_dty: Translation half-width [um], also for mm scans. None uses half a scan step.
        tol_omega: Angular half-width [deg]. None uses half the median step in each scan.
        tol_pixel: Euclidean radius [pixels] about the unrounded (column, row) prediction.
        sparse_dty_unit: 'um' or 'mm' for the experimental translation axis.
        batch_size: Maximum number of experimental pixels per detector search chunk.
        verbose: Log retained pixel counts when positive.
    Returns:
        sub: Selected sparse dictionary in acquisition order, with relative frame starts,
            original pixel_idx, frame_idx and matched_fwd_idx. Nearest detector position wins,
            then lowest input row on ties. ambiguous flags competing grain or (h,k,l,eta side)
            assignments. Several predictions for the same reflection count only once per pixel.
    """
    sp = sparse_cuda_dict
    matches, layout, dty = _prepare_matches(cf_fwd_sub, sp, tol_dty, tol_omega, tol_pixel, sparse_dty_unit, batch_size)
    nrot, dtys, rots, counts, starts, unused = layout
    pieces = list(matches)
    if pieces:
        keep, matched, overlap = [np.concatenate(part) for part in zip(*pieces)]
    else:
        keep = matched = np.empty(0, dtype=np.int64)
        overlap = np.empty(0, dtype=bool)
    frames = np.searchsorted(starts, keep, side='right') - 1
    nnzs = np.bincount(frames, minlength=len(counts)).astype(np.int64)
    offsets = np.cumsum(nnzs, dtype=np.int64) - nnzs
    origin = offsets[::nrot].copy()
    sub = dict(dtys=sp['dtys'], rots=sp['rots'], nr_rot_per_dty=nrot, nnzs=nnzs,
               nnzs_sum=(offsets.reshape(-1, nrot) - origin[:, None]).ravel(), dty_indices=origin,
               pixel_idx=keep, frame_idx=frames, matched_fwd_idx=matched, ambiguous=overlap,
               measured_dty=dty[frames])
    for key in ('rows', 'cols', 'intensities', 'gxyz', 'ds', 'eta_deg', 'rot_angles'):
        if key in sp:
            sub[key] = np.asarray(sp[key])[keep]
    if 'rot_start_each_dty' in sp:
        sub['rot_start_each_dty'] = sp['rot_start_each_dty']
    if 'dty_positions' in sp:
        sub['dty_positions'] = np.asarray(sp['dty_positions'])[keep] if 'rot_angles' in sp else dty
    if verbose:
        logging.info('Matched {} of {} sparse pixels ({} ambiguous).'.format(len(keep), len(sp['rows']), overlap.sum()))
    return sub


def _prepare_matches(cf_fwd_sub, sparse_cuda_dict, tol_dty, tol_omega, tol_pixel, sparse_dty_unit, batch_size, sigma=None):
    """Validate once and share the same assignment rule between individual and whole-map workflows."""
    sp = sparse_cuda_dict
    if sparse_dty_unit not in ('mm', 'um'):
        raise ValueError("sparse_dty_unit must be 'mm' or 'um'.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError('batch_size must be a positive integer.')
    layout = _sparse_layout(sp)
    nrot, dtys, rots, counts, starts, unused = layout
    scale = 1000. if sparse_dty_unit == 'mm' else 1.
    if tol_dty is None:
        tol_dty = _half_step(np.unique(dtys))*scale
    for tol in (tol_dty, tol_omega, tol_pixel):
        if tol is not None and (not np.isfinite(tol) or tol < 0):
            raise ValueError('Tolerances must be finite and nonnegative.')
    if tol_pixel is None or (tol_omega is not None and tol_omega > 180):
        raise ValueError('Supply a detector radius and an omega tolerance no larger than 180 degrees.')
    fwd = _forward_columns(cf_fwd_sub)
    for key, values in fwd.items():
        if values.ndim != 1 or values.size != len(fwd['dty']) or not np.isfinite(values).all():
            raise ValueError('Invalid forward column {}.'.format(key))
    dty = _frame_dty(sp, nrot, dtys, starts, counts, scale)
    matches = _iter_matches(fwd, sp, layout, dty, scale, tol_dty, tol_omega, tol_pixel, batch_size, sigma)
    return matches, layout, dty


def _iter_matches(fwd, sp, layout, dty, scale, tol_dty, tol_omega, tol_pixel, batch_size, sigma):
    """Yield pixel indices, assigned forward rows and ambiguity flags one translation at a time."""
    nrot, dtys, rots, counts, starts, unused = layout
    rows, cols = np.asarray(sp['rows']), np.asarray(sp['cols'])
    widths = np.empty(0) if sigma is None else np.asarray(sigma, dtype=float)
    by_dty = np.argsort(fwd['dty'])
    sorted_dty = np.asarray(fwd['dty'][by_dty], dtype=float)
    for scan in range(len(dtys)):
        base = scan*nrot
        block = slice(base, base + nrot)
        measured = dty[block]*scale
        left = np.searchsorted(sorted_dty, measured.min() - tol_dty)
        right = np.searchsorted(sorted_dty, measured.max() + tol_dty, side='right')
        if left == right or not counts[block].any():
            continue
        indices = by_dty[left:right]
        angles = np.asarray(fwd['omega'][indices], dtype=float) % 360.
        width = _half_step(rots[block], True) if tol_omega is None else tol_omega
        # Extend only predictions near the wrap, keeping the measured frame order.
        order = np.argsort(angles)
        angles = angles[order]
        before, after = angles >= 360. - width, angles <= width
        pred = np.concatenate((order[before], order, order[after]))
        angles = np.concatenate((angles[before] - 360., angles, angles[after] + 360.))
        omega = rots[block] % 360.
        first = np.searchsorted(angles, omega - width)
        last = np.searchsorted(angles, omega + width, side='right')
        active = np.flatnonzero((first < last) & (counts[block] > 0))
        if not active.size:
            continue
        data = np.empty((len(indices), 9), dtype=float)
        for i, key in enumerate(('det_pixel_y', 'det_pixel_z', 'grainID', 'h', 'k', 'l', 'eta', 'dty')):
            data[:, i] = fwd[key][indices]
        data[:, 6] = data[:, 6] > 0
        if sigma is not None:
            data[:, 8] = fwd['omega'][indices]
        hit, matched, overlap, confidence = _match_frames(active + base, starts, counts, rows, cols,
                                              first[active], last[active], pred, data,
                                              float(tol_pixel), batch_size, measured[active], tol_dty, indices, rots, widths)
        if hit.size:
            if sigma is None:
                yield hit, indices[matched], overlap
            else:
                yield hit, indices[matched], overlap, confidence


def select_sparse_pixels_near_fwd_peaks(sparse_cuda_dict, fwd_peaks, pixel_tol=1, dty_tol=None,
                                        omega_tol=None, chunk_size=50000000, verbose=1):
    """Return the selected sparse dictionary and corresponding forward row numbers for um scans."""
    sub = match_grain_sparse_pixels(fwd_peaks, sparse_cuda_dict, dty_tol, omega_tol, pixel_tol,
                                    batch_size=chunk_size, verbose=verbose)
    if not sub['pixel_idx'].size:
        raise ValueError('No sparse pixel matched any forward peak.')
    return sub, sub['matched_fwd_idx']


def make_cf_for_sinogram(sparse_selected, fwd_peaks):
    """Make a columnfile with one row per matched experimental pixel.
    Args:
        sparse_selected: Output of match_grain_sparse_pixels.
        fwd_peaks: The original forward array or columnfile in unchanged order.
    Returns:
        cf: Measured omega [deg], dty [native scan units], fc/sc [pixel], sum_intensity,
            source indices, ambiguity flags and predicted grainID, hkl and eta [deg].
    """
    from ImageD11.columnfile import colfile_from_dict
    sub = sparse_selected
    frame = sub['frame_idx']
    fwd = _forward_columns(fwd_peaks)
    idx = sub['matched_fwd_idx']
    if idx.size and (idx.min() < 0 or idx.max() >= len(fwd['dty'])):
        raise ValueError('Forward indices do not refer to the supplied peaks.')
    columns = dict(omega=np.asarray(sub['rots'])[frame], dty=sub['measured_dty'],
                   fc=sub['cols'], sc=sub['rows'], sum_intensity=np.asarray(sub['intensities'], dtype=float))
    for key in ('grainID', 'h', 'k', 'l', 'eta'):
        columns[key] = fwd[key][idx]
    for key in ('pixel_idx', 'frame_idx', 'matched_fwd_idx', 'ambiguous'):
        columns[key] = sub[key]
    return colfile_from_dict(columns)


def build_grain_sinograms(cf, ds):
    """Sum measured pixel intensities by grain, hkl, eta side and translation bin.
    Args:
        cf: Pixel columnfile from make_cf_for_sinogram. Each input row contributes once.
        ds: Dataset with increasing, equally spaced ybincens in the same units as cf.dty.
    Returns:
        sinograms: Dictionary keyed by grain ID. raw, hits_sorted and ssino are sorted
            (dty, reflection) arrays of measured intensity, counts and normalized intensity.
            sinoangles are circular intensity-weighted omega means [deg]. hkle records
            (h,k,l,eta>0). Keys sino, hits, proj_scale and ssino follow cuda_forward_calc.
            A grain without assigned pixels has no entry.
    """
    return _build_grain_sinograms(cf, ds)


def _translation_grid(ds):
    """Check the grid used by both backprojection and translation binning."""
    bins = np.asarray(ds.ybincens, dtype=float)
    if bins.ndim != 1 or bins.size < 2 or not np.isfinite(bins).all():
        raise ValueError('Supply at least two finite translation bin centres.')
    step = (bins[-1] - bins[0])/(len(bins) - 1)
    if step <= 0 or not np.allclose(bins, np.linspace(bins[0], bins[-1], len(bins)), rtol=0, atol=step*1e-3):
        raise ValueError('Tomography requires uniformly increasing ds.ybincens.')
    return bins, step


class _UndefinedOmega(ValueError):
    """An intensity-weighted reflection direction could not be determined."""


def _build_grain_sinograms(cf, ds, pixel_counts=None):
    """Preserve hit counts also when pixels have already been summed within each frame."""
    bins, step = _translation_grid(ds)
    if not np.isfinite(cf.dty).all() or not np.isfinite(cf.sum_intensity).all() or np.any(cf.sum_intensity < 0):
        raise ValueError('Check measured translations and nonnegative intensities.')
    iy = np.rint((cf.dty - bins[0])/step).astype(np.int64)
    if np.any(iy < 0) or np.any(iy >= len(bins)):
        raise ValueError('Matched translations are outside ds.ybincens. Check translation units.')
    sinograms = {}
    order = np.argsort(cf.grainID)
    grains, starts = np.unique(cf.grainID[order], return_index=True)
    for gid, start, end in zip(grains, starts, np.r_[starts[1:], len(order)]):
        pos = order[start:end]
        hkle = np.column_stack((cf.h[pos], cf.k[pos], cf.l[pos], cf.eta[pos] > 0)).astype(np.int64)
        groups, rows = np.unique(hkle, axis=0, return_inverse=True)
        rows = rows.ravel()
        address = rows*len(bins) + iy[pos]
        size = len(groups)*len(bins)
        intensity = np.asarray(cf.sum_intensity[pos], dtype=float)
        raw = np.bincount(address, weights=intensity, minlength=size).reshape(-1, len(bins))
        weights = None if pixel_counts is None else pixel_counts[pos]
        hits = np.bincount(address, weights=weights, minlength=size).astype(np.int64, copy=False).reshape(raw.shape)
        omega = np.radians(np.asarray(cf.omega[pos], dtype=float))
        x = np.bincount(rows, weights=intensity*np.cos(omega))
        y = np.bincount(rows, weights=intensity*np.sin(omega))
        scale = raw.max(axis=1)
        if np.any(np.hypot(x, y) <= np.finfo(float).eps*raw.sum(axis=1)):
            raise _UndefinedOmega('Undefined mean omega for a reflection in grain {}.'.format(gid))
        angles = np.degrees(np.arctan2(y, x))
        sort = np.argsort(angles, kind='mergesort')
        sino = raw/scale[:, None]
        sinograms[int(gid)] = dict(raw=raw[sort].T, hits=hits, hits_sorted=hits[sort].T,
                                   sino=sino, ssino=sino[sort].T, proj_scale=scale[sort],
                                   sinoangles=angles[sort], hkle=groups[sort].T, ybincens=bins)
    return sinograms


def recon_grain(sinogram, y0, method='iradon', **kwargs):
    """Reconstruct one grain using ImageD11's normalized reflection projections.
    Args:
        sinogram: One entry from build_grain_sinograms.
        y0: Rotation-axis translation in the units of ds.ybincens.
        method: 'iradon' or 'mlem' on CPU, or 'astra' for ImageD11's ASTRA backend.
        kwargs: Override shift and pad [pixels], or supply mask in reconstruction coordinates.
            For ASTRA, astra_method defaults to 'SIRT_CUDA' (alias 'CUDA'). Other methods
            are 'EM_CUDA', 'SART_CUDA', 'CGLS_CUDA', 'BP_CUDA', 'FBP_CUDA', 'BP' and 'SIRT'.
            ASTRA defaults to niter=100. EM_CUDA applies mask after reconstruction.
            CUDA requests raise an error if unavailable. CPU iradon and mlem accept workers.
    Returns:
        image: Two-dimensional ImageD11 reconstruction in reconstruction coordinates.
    """
    from ImageD11.sinograms.geometry import sino_shift_and_pad
    from ImageD11.sinograms.roi_iradon import run_iradon, run_mlem
    bins = sinogram['ybincens']
    shift, pad = sino_shift_and_pad(y0, len(bins), bins[0], bins[1] - bins[0])
    kwargs.setdefault('shift', shift)
    kwargs.setdefault('pad', pad)
    if method == 'astra':
        from ImageD11.sinograms.sinogram import run_astra
        astra_method = kwargs.pop('astra_method', 'SIRT_CUDA').upper()
        if astra_method == 'CUDA':
            astra_method = 'SIRT_CUDA'
        try:
            import astra
        except ImportError as error:
            raise ImportError("method='astra' requires astra-toolbox in the active environment: {}".format(error))
        if astra_method.endswith('_CUDA') and not astra.use_cuda():
            raise RuntimeError('{} requires a CUDA-enabled ASTRA installation and an available GPU.'.format(astra_method))
        return run_astra(sinogram['ssino'], sinogram['sinoangles'], astra_method=astra_method, **kwargs)
    methods = {'iradon': run_iradon, 'mlem': run_mlem}
    if method not in methods:
        raise ValueError("Use 'iradon', 'mlem' or 'astra'.")
    if 'astra_method' in kwargs:
        raise ValueError("Set method='astra' when supplying astra_method.")
    return methods[method](sinogram['ssino'], sinogram['sinoangles'], **kwargs)


def _sum_matched_frames(fwd, sparse, layout, matches, assignment):
    """Compress assigned pixels to one row per (grain, hkl, eta side, frame)."""
    if assignment not in ('nearest', 'exclusive'):
        raise ValueError("Use assignment='nearest' or 'exclusive'.")
    starts = layout[4]
    intensity = np.asarray(sparse['intensities'])
    dtype = [('grainID', 'i8'), ('h', 'i4'), ('k', 'i4'), ('l', 'i4'), ('side', '?'), ('frame', 'i8')]
    pieces = []
    for pixels, idx, ambiguous in matches:
        values = intensity[pixels].astype(float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Matched intensities must be finite and nonnegative.')
        keys = np.empty(len(idx), dtype=dtype)
        for name in ('grainID', 'h', 'k', 'l'):
            keys[name] = fwd[name][idx]
        keys['side'] = fwd['eta'][idx] > 0
        keys['frame'] = np.searchsorted(starts, pixels, side='right') - 1
        groups, inverse = np.unique(keys, return_inverse=True)
        inverse = inverse.ravel()
        counts = np.bincount(inverse)
        conflicts = np.bincount(inverse[ambiguous], minlength=len(groups))
        if assignment == 'exclusive':
            values[ambiguous] = 0.
            counts -= conflicts
        rows = np.empty(len(groups), dtype=dtype + [('total', 'f8'), ('hits', 'i8'), ('ambiguous', 'i8')])
        for name in groups.dtype.names:
            rows[name] = groups[name]
        rows['total'] = np.bincount(inverse, weights=values)
        rows['hits'] = counts
        rows['ambiguous'] = conflicts
        pieces.append(rows)
    if not pieces:
        return {}
    data = np.concatenate(pieces)
    del pieces
    order = np.argsort(data['grainID'])
    ids, starts = np.unique(data['grainID'][order], return_index=True)
    return dict((int(gid), data[order[start:stop]]) for gid, start, stop in zip(ids, starts, np.r_[starts[1:], len(order)]))


def recon_grains(cf_fwd, sparse_cuda_dict, ds, y0, tol_dty, tol_omega, tol_pixel,
                 sparse_dty_unit='um', assignment='nearest', batch_size=200000,
                 method='iradon', **kwargs):
    """Match grains together and reconstruct one image at a time.
    Args:
        cf_fwd: Predictions for all competing grains, as a columnfile, dictionary or N x 25 array.
        sparse_cuda_dict: Raw or filtered sparse pixels. Matching is streamed by translation.
        ds, y0: Dataset and rotation-axis offset in the units of ds.ybincens.
        tol_dty, tol_omega, tol_pixel: Half widths [um, deg] and detector radius [pixels].
        sparse_dty_unit: 'um' or 'mm' for dtys, ds.ybincens and y0.
        assignment: 'nearest' counts a competing pixel once. 'exclusive' rejects ambiguous pixels.
        batch_size: Maximum detector search chunk in pixels.
        method, kwargs: recon_grain backend and options. Shift is set from the actual bin centres.
    Returns:
        Iterator of (grain ID, reconstruction or None, diagnostics) for grains with matches.
        Ambiguities are counted against the nearest owner before any exclusion.
        Grains without positive signal, defined reflection angles or two nonparallel
        directions are reported separately. Inspect max_gap_deg for incomplete coverage.
    """
    from ImageD11.columnfile import colfile_from_dict
    timings = kwargs.pop('_timings', None)
    start = timer()
    bins, step = _translation_grid(ds)
    if method not in ('iradon', 'mlem', 'astra') or not np.isfinite(y0):
        raise ValueError('Supply a valid reconstruction method and finite y0.')
    if 'shift' in kwargs:
        raise ValueError('Set y0 to register the reconstruction. Do not supply shift separately.')
    # The padded ASTRA geometry in sinogram._astra_geoms places the detector
    # origin at n//2, including for even scans. Keep older callers' convention.
    if not kwargs.pop('use_dataset_shift', False):
        centre = _recon_centre(len(bins), method)
        kwargs['shift'] = centre - (y0 - bins[0])/step
    fwd = _forward_columns(cf_fwd)
    matches, layout, dty = _prepare_matches(fwd, sparse_cuda_dict, tol_dty, tol_omega,
                                            tol_pixel, sparse_dty_unit, batch_size)
    rots = layout[2]
    records = _sum_matched_frames(fwd, sparse_cuda_dict, layout, matches, assignment)
    del matches, layout, fwd, cf_fwd
    if timings is not None:
        timings['matching'] = timer() - start
    for gid in sorted(records):
        rows = records.pop(gid)
        info = dict(nr_pixels=int(rows['hits'].sum()), nr_ambiguous=int(rows['ambiguous'].sum()),
                    sum_intensity=float(rows['total'].sum()), nr_reflections=0, max_gap_deg=np.nan)
        rows = rows[rows['total'] > 0]
        if not len(rows):
            info['status'] = 'no_positive_signal'
            yield gid, None, info
            continue
        start = timer()
        frame = rows['frame']
        cf = colfile_from_dict(dict(grainID=rows['grainID'], h=rows['h'], k=rows['k'], l=rows['l'],
                                    eta=rows['side'], omega=rots[frame], dty=dty[frame], sum_intensity=rows['total']))
        try:
            sino = _build_grain_sinograms(cf, ds, rows['hits'])[gid]
        except _UndefinedOmega:
            if timings is not None:
                timings['sinograms'] += timer() - start
            info['status'] = 'undefined_omega'
            yield gid, None, info
            continue
        if timings is not None:
            timings['sinograms'] += timer() - start
        angles = np.sort(sino['sinoangles'] % 180.)
        info['nr_reflections'] = len(angles)
        info['max_gap_deg'] = float(np.diff(np.r_[angles, angles[0] + 180.]).max())
        if 180. - info['max_gap_deg'] <= 1.e-12:
            info['status'] = 'insufficient_angles'
            yield gid, None, info
            continue
        start = timer()
        image = recon_grain(sino, y0, method=method, **kwargs)
        info['backprojection_seconds'] = timer() - start
        if timings is not None:
            timings['backprojection'] += info['backprojection_seconds']
        info['status'] = 'reconstructed'
        yield gid, image, info


def _recon_centre(size, method):
    """ASTRA uses the geometric centre. ImageD11 iradon and MLEM use the middle index."""
    if method == 'astra':
        return (size - 1)/2.
    if method not in ('iradon', 'mlem'):
        raise ValueError('Unknown reconstruction method.')
    return size//2


def transform_recon_to_DS(rec, shape, voxel_size, ystep, bbox=None, method='iradon'):
    """Sample the tomogram on a centred DS grid without fitting it to the original labels.
    Args:
        rec: Two-dimensional unrotated image from recon_grains.
        shape: Full DS slice shape (ny, nx).
        voxel_size: Positive scalar or (z, y, x) spacings in the units of ystep.
        ystep: Translation step in the same length units as voxel_size.
        bbox: Optional (y0, y1, x0, x1) in DS indices with exclusive upper bounds.
        method: Reconstruction backend used by recon_grains.
    Returns:
        image: Float32 DS crop [y, x]. Samples outside the reconstruction are NaN.
    """
    from scipy.ndimage import map_coordinates
    rec = np.asarray(rec)
    spacing = np.asarray(voxel_size, dtype=float).ravel()
    if spacing.size == 1:
        spacing = np.repeat(spacing, 3)
    if rec.ndim != 2 or spacing.size != 3 or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('Supply a 2D image and positive scalar or (z, y, x) voxel size.')
    if not np.isfinite(ystep) or ystep <= 0:
        raise ValueError('ystep must be finite and positive.')
    ny, nx = shape
    y0, y1, x0, x1 = (0, ny, 0, nx) if bbox is None else bbox
    if not (0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
        raise ValueError('Crop lies outside the DS slice.')
    # dty - y0 = -x*sin(omega) - y*cos(omega) = col*cos(omega) - row*sin(omega).
    x = (np.arange(x0, x1) - (nx - 1)/2.)*(spacing[2]/ystep)
    y = (np.arange(y0, y1) - (ny - 1)/2.)*(spacing[1]/ystep)
    rows = _recon_centre(rec.shape[0], method) + x
    cols = _recon_centre(rec.shape[1], method) - y
    coords = np.broadcast_arrays(rows[None, :], cols[:, None])
    return map_coordinates(rec, coords, order=1, mode='constant', cval=np.nan, output=np.float32)


def estimate_grain_occupancy(image, grain_mask, reference_mask=None):
    """Estimate relative tomographic support, retaining signal outside the original grain.
    Args:
        image: Registered image crop [y, x].
        grain_mask: Original grain in this crop.
        reference_mask: Optional trusted subset of the grain. Otherwise use the eroded
            interior, falling back to the whole grain if erosion removes all finite voxels.
    Returns:
        occupancy, background, reference: Clipped relative contrast and the two medians.
            Missing background, missing reference or nonpositive contrast gives a NaN map.
            Occupancy is a relative intensity score, not a calibrated volume fraction.
    """
    from scipy.ndimage import binary_erosion
    image = np.asarray(image)
    grain = np.asarray(grain_mask, dtype=bool)
    if image.ndim != 2 or image.shape != grain.shape:
        raise ValueError('The image and grain mask must have the same 2D shape.')
    finite = np.isfinite(image)
    outside = finite & ~grain
    if reference_mask is None:
        inside = finite & binary_erosion(grain)
        if not inside.any():
            inside = finite & grain
    else:
        if np.shape(reference_mask) != image.shape:
            raise ValueError('Reference mask must match the crop.')
        inside = finite & grain & np.asarray(reference_mask, dtype=bool)
    background = float(np.median(image[outside])) if outside.any() else np.nan
    reference = float(np.median(image[inside])) if inside.any() else np.nan
    occupancy = np.full(image.shape, np.nan, dtype=np.float32)
    if reference > background:
        occupancy[finite] = np.clip((image[finite] - background)/(reference - background), 0., 1.)
    return occupancy, background, reference
