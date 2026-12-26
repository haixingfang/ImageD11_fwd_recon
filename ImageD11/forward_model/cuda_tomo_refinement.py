"""Stage 1 of scanning 3DXRD refinement: compare grain shapes on the forward reconstruction grid.

The input DS supplies voxel positions and orientations. All selected grains compete
for the same measured pixels. No orientation, label or strain map is modified.
"""
from __future__ import division

import logging
from timeit import default_timer as timer
import numpy as np

from ImageD11.forward_model import cuda_sparse_tomo as tomo

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def get_grain_properties(DS, margin=25, grain_ids=None):
    """Group indexed voxels once, including grain zero and nonconsecutive labels.
    Args:
        DS: Single-slice grain map with labels [1, ny, nx].
        margin: Nonnegative number of extra DS pixels around each grain.
        grain_ids: One ID, a sequence of IDs or None for all indexed grains of a single phase.
    Returns:
        grains: Dictionary keyed by label with original centroid (x, y), voxel count and
            bbox (y0, y1, x0, x1) in full DS coordinates, excluding upper bounds.
    """
    labels = np.asarray(DS['labels'])
    if labels.ndim != 3 or labels.shape[0] != 1:
        raise ValueError('Stage 1 expects one DS slice with labels shaped (1, ny, nx).')
    if not isinstance(margin, (int, np.integer)) or margin < 0:
        raise ValueError('margin must be a nonnegative integer in DS pixels.')
    valid = np.isfinite(labels) & (labels >= 0)
    if grain_ids is not None:
        ids = np.asarray(grain_ids).ravel()
        if not ids.size or ids.dtype.kind not in 'iu' or np.any(ids < 0):
            raise ValueError('Supply nonnegative integer grain IDs.')
        valid &= np.isin(labels, ids)
    if 'phase_ids' in DS:
        phases = np.asarray(DS['phase_ids'])[valid]
        if np.unique(phases[np.isfinite(phases) & (phases >= 0)]).size > 1:
            raise ValueError('Select grain IDs belonging to one phase at a time.')
    y, x = np.nonzero(valid[0])
    values = labels[0, y, x]
    if not len(values) or np.any(values != np.floor(values)):
        raise ValueError('No valid grains selected or noninteger grain labels.')
    order = np.argsort(values)
    groups, starts = np.unique(values[order], return_index=True)
    if grain_ids is not None and np.setdiff1d(ids, groups).size:
        raise ValueError('Grain IDs missing from DS: {}'.format(np.setdiff1d(ids, groups)))
    grains = {}
    ny, nx = labels.shape[1:]
    for gid, start, end in zip(groups, starts, np.r_[starts[1:], len(values)]):
        ind = order[start:end]
        yy, xx = y[ind], x[ind]
        bbox = (max(0, yy.min() - margin), min(ny, yy.max() + margin + 1),
                max(0, xx.min() - margin), min(nx, xx.max() + margin + 1))
        grains[int(gid)] = dict(bbox=bbox, nr_voxels=len(ind), centroid_xy=(xx.mean(), yy.mean()),
                                status='no_matches', nr_pixels=0, nr_ambiguous=0, sum_intensity=0.,
                                nr_reflections=0, max_gap_deg=np.nan, dice=np.nan, recovery=np.nan,
                                intensity=None, occupancy=None)
    return grains


def _project(dset_file, phase_str, DS, ids, y0, voxel_size_unit, batch, options):
    """Reduce host memory per projection call while keeping all IDs in one matching pass."""
    if batch is None:
        batch = len(ids)
    if not isinstance(batch, (int, np.integer)) or batch <= 0:
        raise ValueError('projection_batch must be a positive number of grains.')
    pieces = []
    for start in range(0, len(ids), batch):
        peaks = tomo.fwd_peaks_for_grain_ids(dset_file, phase_str, ids[start:start + batch],
                                             DS=DS, y0=y0, is_um_by_default=voxel_size_unit == 'um',
                                             **options)[0]
        columns = tomo._forward_columns(peaks)
        if batch >= len(ids):
            return columns
        pieces.append(dict((key, col.copy()) for key, col in columns.items()))
        del peaks, columns
    return dict((key, np.concatenate([part.pop(key) for part in pieces])) for key in list(pieces[0]))


def _slice_mask(mask, shape):
    """Accept both original 2D sample masks and singleton z stacks."""
    mask = np.asarray(mask)
    if mask.shape == shape[1:]:
        mask = mask[None, :, :]
    if mask.shape != shape or not np.isfinite(mask).all():
        raise ValueError('Supply a finite sample mask on the DS grid.')
    return mask.astype(bool)


def reconstruct_grainmap(dset_file, phase_str, DS, sparse_cuda_dict, y0, tol_dty=None, tol_omega=None,
                         tol_pixel=1.5, margin=25, occupancy_threshold=0.5, grain_ids=None,
                         fwd_peaks=None, sparse_dty_unit='um',
                         method='iradon', assignment='nearest', projection_batch=None,
                         forward_options=None, sample_mask=None, reference_mask=None,
                         verbose=1, **recon_options):
    """Reconstruct relative grain support from jointly matched sparse intensities.
    Args:
        dset_file, phase_str: ImageD11 dataset path for scan geometry and phase for projection.
        DS: Single-slice forward map. labels, voxel_size and a sample mask are required.
            voxel_size is a scalar or (z, y, x) in um. For maps in mm set DS['voxel_size_unit'] to 'mm'.
            U and B are also needed for projection. All selected labels must be in one phase.
        sparse_cuda_dict: Rectangular measured sparse scans, including their actual omega values.
        y0: Rotation-axis position in ds.ybincens units.
        tol_dty: Matching half-width [um]. None uses half the absolute dataset translation step.
        tol_omega: Matching half-width [deg]. None uses one absolute dataset rotation step.
        tol_pixel: Detector radius [pixels], default 1.5.
        margin: Extra DS pixels around each grain for background estimation, default 25.
        occupancy_threshold: Diagnostic support threshold in (0, 1], default 0.5.
        grain_ids: IDs to project together, or None for the whole indexed slice.
        fwd_peaks: Optional existing forward array or columnfile. Only selected IDs compete.
        sparse_dty_unit: 'um' or 'mm' for the motor, dataset translation axis and y0.
        method, assignment: 'iradon', 'mlem' or 'astra', and 'nearest' or 'exclusive'.
        projection_batch: Optional number of grains per CUDA call. Matching remains joint.
        forward_options: Optional dsmax, SF_normalized, max_grid_dim, int_factor or verbose.
        sample_mask: Physical sample [ny, nx] or [1, ny, nx]. Defaults to DS['mask'].
        reference_mask: Optional mask of reliable voxels for interior intensity normalization.
        verbose: Log summary when positive.
        recon_options: Extra options for recon_grain, e.g. niter, astra_method, workers or pad.
    Returns:
        result: grains holds local intensity and occupancy crops plus diagnostics by ID.
            DS-shaped occupancy is the maximum score, NaN where unevaluated. overlap_count
            counts above-threshold grains. tomo_labels gives a diagnostic ID only for
            unique support. Missing and unknown masks distinguish weak from absent evidence.
            For a subset, these diagnostics refer only to the selected competition.
    """
    from ImageD11.sinograms import dataset
    if 'ds' in recon_options or 'voxel_size_unit' in recon_options:
        raise TypeError("Remove ds and voxel_size_unit. Scan geometry comes from dset_file and voxel spacing from DS.")
    units = {'um': 1., 'mm': 1000.}
    voxel_size_unit = DS.get('voxel_size_unit', 'um')
    if isinstance(voxel_size_unit, bytes):
        voxel_size_unit = voxel_size_unit.decode('ascii')
    if sparse_dty_unit not in units or voxel_size_unit not in units:
        raise ValueError("Specify 'mm' or 'um' for both length units.")
    if not np.isfinite(y0) or not 0 < occupancy_threshold <= 1:
        raise ValueError('Supply a finite y0 and occupancy_threshold in (0, 1].')
    labels = np.asarray(DS['labels'])
    grains = get_grain_properties(DS, margin, grain_ids)
    ids = sorted(grains)
    if sample_mask is None and 'mask' not in DS:
        raise ValueError("Supply sample_mask or DS['mask'] for whole-sample diagnostics.")
    sample = _slice_mask(DS['mask'] if sample_mask is None else sample_mask, labels.shape)
    if reference_mask is not None:
        reference_mask = _slice_mask(reference_mask, labels.shape)
    ds = dataset.load(dset_file)
    _, step = tomo._translation_grid(ds)
    # Forward peaks and the detector matcher always express dty in um.
    if tol_dty is None:
        tol_dty = abs(ds.ystep)*units[sparse_dty_unit]/2.
    if tol_omega is None:
        tol_omega = abs(ds.ostep)
    scale = units[sparse_dty_unit]/units[voxel_size_unit]
    voxel_size = np.asarray(DS['voxel_size'], dtype=float)
    timings = dict(projection=0., matching=0., sinograms=0., backprojection=0.)
    if fwd_peaks is None:
        start = timer()
        options = dict(forward_options or {})
        options.setdefault('verbose', verbose)
        fwd_peaks = _project(dset_file, phase_str, DS, ids, y0*scale, voxel_size_unit, projection_batch, options)
        timings['projection'] = timer() - start
    else:
        columns = tomo._forward_columns(fwd_peaks)
        keep = np.isin(columns['grainID'], ids)
        if not keep.all():
            columns = dict((key, col[keep]) for key, col in columns.items())
        fwd_peaks = columns
        del columns, keep
    images = tomo.recon_grains(fwd_peaks, sparse_cuda_dict, ds, y0, tol_dty, tol_omega,
                               tol_pixel, sparse_dty_unit=sparse_dty_unit, assignment=assignment,
                               method=method, _timings=timings, **recon_options)
    del fwd_peaks
    counts = np.zeros(labels.shape, dtype=np.int32)
    owner = np.full(labels.shape, -1, dtype=np.int64)
    maximum = np.full(labels.shape, np.nan, dtype=np.float32)
    for gid, rec, info in images:
        grain = grains[gid]
        grain.update(info)
        if rec is None:
            continue
        y1, y2, x1, x2 = grain['bbox']
        region = np.s_[0, y1:y2, x1:x2]
        original = labels[region] == gid
        trusted = None if reference_mask is None else reference_mask[region]
        image = tomo.transform_recon_to_DS(rec, labels.shape[1:], voxel_size, step*scale, grain['bbox'], method)
        occupancy, bg, ref = tomo.estimate_grain_occupancy(image, original, trusted)
        grain.update(intensity=image, occupancy=occupancy, background=bg, reference=ref)
        if not np.isfinite(occupancy).any():
            grain['status'] = 'insufficient_contrast'
            continue
        score = np.where(sample[region], occupancy, np.nan)
        supported = score >= occupancy_threshold
        counts[region] += supported
        owner[region][supported] = gid
        np.fmax(maximum[region], score, out=maximum[region])
        common = np.count_nonzero(supported & original)
        size = np.count_nonzero(supported)
        edge = supported[[0, -1], :].any() or supported[:, [0, -1]].any()
        grain.update(status='ok', nr_supported=size, touches_crop=bool(edge),
                     nr_outside_fov=int(np.count_nonzero(original & ~np.isfinite(image))),
                     recovery=common/grain['nr_voxels'], dice=2.*common/(size + grain['nr_voxels']))
    logging.info('Tomography times (s): projection=%.3f matching=%.3f sinograms=%.3f backprojection=%.3f',
                 timings['projection'], timings['matching'], timings['sinograms'], timings['backprojection'])
    owner[counts != 1] = -1
    evaluated = np.isfinite(maximum)
    if verbose:
        nr_ok = sum(grain['status'] == 'ok' for grain in grains.values())
        logging.info('Reconstructed support for {}/{} grains. {} voxels with competing support.'.format(
            nr_ok, len(grains), np.count_nonzero(counts > 1)))
    return dict(grains=grains, occupancy=maximum, tomo_labels=owner, overlap_count=counts,
                overlap_mask=counts > 1, missing_mask=evaluated & (counts == 0),
                unknown_mask=sample & ~evaluated, sample_mask=sample,
                occupancy_threshold=occupancy_threshold, method=method, assignment=assignment)
