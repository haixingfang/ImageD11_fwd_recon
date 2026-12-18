"""Small single-grain sparse diffraction benchmarks with known strain fields."""
from __future__ import division

import numpy as np
from scipy.special import erf

from ImageD11.forward_model import cuda_forward_strain as strain
from ImageD11.forward_model import strain_profiles as profiles

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def simulate_sparse_grain(DS, gid, peaks, geometry, B0, field, dtys, omega, sigma, frame_width,
                          y0, detector_shape, counts, background, threshold, seed=None, support=4.):
    """Simulate a single grain on an experimental scan grid, summing overlaps before noise.
    Args:
        DS, gid: Single-slice input map with voxel U and the label to simulate.
        peaks: Zero-strain forward table (N, 25), defining HKLs and branches.
        geometry, B0: Converted detector geometry and stress-free reciprocal basis (1/Angstrom).
        field: Sample strains (number of grain voxels, 6), in mask order.
        dtys, omega: Translation (um) and common rotation grid (deg), both 1D.
        sigma: Gaussian widths in um, deg, fc and sc pixels.
        frame_width, y0: Rocking exposure (deg) and rotation-axis position (um).
        detector_shape: Number of detector rows and columns.
        counts, background: Peak counts per event and background counts per sampled pixel.
        threshold: Minimum synthetic intensity retained. Only event neighbourhoods are simulated.
        seed: Integer for Poisson sampling or None for expected counts.
        support: Simulation half-width in Gaussian standard deviations.
    Returns:
        dict: Sparse frames for this grain, with dty in um. Intended for small tests.
    """
    dtys, omega = np.asarray(dtys, float), np.asarray(omega, float)
    if any(v.ndim != 1 or not v.size or not np.isfinite(v).all() for v in (dtys, omega)):
        raise ValueError('Supply finite scan vectors')
    if not np.isfinite([counts, background, threshold, support, frame_width]).all() or (
            min(background, threshold, frame_width) < 0. or min(counts, support) <= 0.):
        raise ValueError('Invalid synthetic intensity or exposure settings')
    st, sw, sf, ss = strain._positive_vector(sigma, 4, 'sigma')
    mask = DS['labels'] == gid
    grain = strain.initialize_grain_strain(DS, mask, B0, voxel_size_unit=DS.get('voxel_size_unit', 'um'))
    if np.shape(field) != (int(mask.sum()), 6) or not np.isfinite(field).all():
        raise ValueError('Expected six finite sample strains per grain voxel')
    rows = peaks[peaks[:, 0] == gid]
    if not len(rows):
        raise ValueError('No events for grain {}'.format(gid))
    events = strain._event_geometry(grain, rows, geometry, y0)
    ids = np.full(mask.shape, -1, dtype=int)
    ids[mask] = np.arange(len(field))
    voxel = ids[tuple(rows[:, 1:4].astype(int).T)]
    # Independent diffraction projection using the original event solver.
    events['ref'] = np.einsum('nij,nj->ni', profiles.inverse_stretch(field)[voxel], events['ref'])
    centres = strain._project_events(events, np.zeros(6))
    nr, nc = detector_shape
    frames = {}
    for t, w, fc, sc in centres:
        dw = (omega-w+180.) % 360.-180.
        angular = np.flatnonzero(abs(dw) <= support*sw+frame_width/2.)
        if frame_width:
            lo, hi = (dw[angular]-frame_width/2.)/sw, (dw[angular]+frame_width/2.)/sw
            rocking = 0.5*(erf(hi/np.sqrt(2.))-erf(lo/np.sqrt(2.)))
        else:
            rocking = np.exp(-0.5*(dw[angular]/sw)**2)
        cols = np.arange(max(0, int(np.ceil(fc-support*sf))), min(nc, int(np.floor(fc+support*sf))+1))
        lines = np.arange(max(0, int(np.ceil(sc-support*ss))), min(nr, int(np.floor(sc+support*ss))+1))
        if not len(cols) or not len(lines):
            continue
        pixel = (lines[:, None]*nc+cols).ravel()
        profile = counts*np.exp(-0.5*(((lines[:, None]-sc)/ss)**2+((cols-fc)/sf)**2)).ravel()
        for i in np.flatnonzero(abs(dtys-t) <= support*st):
            beam = np.exp(-0.5*((dtys[i]-t)/st)**2)
            for j, value in zip(angular, rocking):
                frames.setdefault(i*len(omega)+j, []).append((pixel, profile*(beam*value)))
    rng = np.random.RandomState(seed) if seed is not None else None
    nnzs = np.zeros(len(dtys)*len(omega), dtype=np.int64)
    indices, values = [], []
    for frame in sorted(frames):
        pixel, amplitude = zip(*frames.pop(frame))
        ids, inverse = np.unique(np.concatenate(pixel), return_inverse=True)
        signal = background+np.bincount(inverse.ravel(), weights=np.concatenate(amplitude))
        if rng is not None:
            signal = rng.poisson(signal)
        keep = (signal >= threshold) & (signal > 0.)
        indices.append(ids[keep])
        values.append(signal[keep])
        nnzs[frame] = keep.sum()
    if not nnzs.sum():
        raise ValueError('No simulated signal on the specified grid')
    ids = np.concatenate(indices)
    starts = np.cumsum(nnzs)-nnzs
    first = starts[::len(omega)]
    return dict(rows=ids//nc, cols=ids%nc, intensities=np.concatenate(values), dtys=dtys,
                rots=np.tile(omega, len(dtys)), nr_rot_per_dty=len(omega), nnzs=nnzs,
                dty_indices=first, nnzs_sum=starts-np.repeat(first, len(omega)))


def strain_metrics(indices, estimate, truth):
    """Return component bias, RMSE and neighbour-difference error in microstrain.
    Args:
        indices: (N, 3) z, y, x locations for one grain.
        estimate, truth: (N, 6) finite sample-frame strains.
    Returns:
        dict: Six errors in xx yy zz xy xz yz order, plus overall RMSE.
    """
    error = 1.e6*(np.asarray(estimate)-np.asarray(truth))
    if np.shape(estimate) != np.shape(truth) or error.shape != (len(indices), 6) or not np.isfinite(error).all():
        raise ValueError('Compare the same finite voxels')
    from ImageD11.forward_model.cuda_voxel_strain import build_voxel_neighbors
    a, b, unused = build_voxel_neighbors(dict(indices_zyx=indices), dict(sigma_deg=None))
    roughness = np.sqrt(np.mean((error[a]-error[b])**2, axis=0)) if len(a) else np.full(6, np.nan)
    peak = np.asarray(indices)[np.argmax(estimate, axis=0)]
    target = np.asarray(indices)[np.argmax(truth, axis=0)]
    return dict(bias=error.mean(axis=0), rmse=np.sqrt(np.mean(error**2, axis=0)),
                peak_error=1.e6*(np.max(estimate, axis=0)-np.max(truth, axis=0)),
                peak_offset_voxels=np.linalg.norm(peak-target, axis=1),
                roughness_error=roughness, overall_rmse=np.sqrt(np.mean(error**2)))
