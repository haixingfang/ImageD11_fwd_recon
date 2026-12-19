"""Directional strain increments from sparse, fixed-ownership diffraction profiles."""
from __future__ import division

import math
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix

from ImageD11.forward_model import strain_profiles as profiles

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def extract_radial_shift(ray, measured, predicted, derivative, weight, pixel_sigma=None):
    """Fit background + gain * (prediction + shift * derivative) per ray.
    Args:
        ray: Contiguous zero-based ray IDs, one per measured sparse pixel.
        measured, predicted: Measured and simulated intensities, shape (N,).
        derivative: Simulated intensity derivative per radian of two theta.
        weight: Nonnegative relative pixel precision (assignment confidence).
        pixel_sigma: Optional positive noise floor in measured intensity units.
    Returns:
        dict: Signed shifts and standard errors in radians. A ray needs
            residual degrees of freedom, independent columns and positive gain.
            Unresolved measurements have zero precision in the subsequent fit.
    """
    ray = np.asarray(ray)
    y, p, d, w = [np.asarray(v, dtype=float) for v in (measured, predicted, derivative, weight)]
    if (ray.ndim != 1 or not ray.size or ray.dtype.kind not in 'iu' or ray.min() < 0
            or ray.max() >= ray.size or any(v.shape != ray.shape or not np.isfinite(v).all()
                                            for v in (y, p, d, w)) or np.any(w < 0.)):
        raise ValueError('Check ray IDs, pixel vectors and nonnegative weights')
    ray = ray.astype(np.intp, copy=False)
    if pixel_sigma is not None and (not np.isfinite(pixel_sigma) or pixel_sigma <= 0.):
        raise ValueError('pixel_sigma must be positive')

    def total(x):
        return np.bincount(ray, weights=w*x)

    mass = total(1.)
    count = np.bincount(ray, weights=(w > 0.).astype(float))
    means = [total(v)/np.where(mass > 0., mass, 1.) for v in (y, p, d)]
    yc, pc, dc = [v-m[ray] for v, m in zip((y, p, d), means)]
    pp, dd, pd = total(pc*pc), total(dc*dc), total(pc*dc)
    py, dy = total(pc*yc), total(dc*yc)
    det = pp*dd-pd*pd
    resolved = (count > 3) & (det > np.finfo(float).eps*pp*dd*count)
    divisor = np.where(resolved, det, 1.)
    gain = np.where(resolved, (py*dd-dy*pd)/divisor, 0.)
    slope = np.where(resolved, (dy*pp-py*pd)/divisor, 0.)
    valid = resolved & (gain > 0.)
    shift = np.divide(slope, gain, out=np.zeros_like(gain), where=valid)
    residual = yc-gain[ray]*pc-slope[ray]*dc
    variance = total(residual**2)/np.maximum(count-3., 1.)
    # Prevent a numerically exact fit from acquiring infinite precision.
    floor = np.finfo(float).eps*total(y*y)/np.maximum(mass, 1.)
    if pixel_sigma is not None:
        floor = np.maximum(floor, pixel_sigma**2)
    variance = np.maximum(variance, floor)
    # Delta method for slope/gain, including their covariance.
    var = variance*(pp+2.*shift*pd+shift**2*dd)/divisor
    valid &= (var > 0.) & np.isfinite(var) & np.isfinite(shift)
    sigma = np.full_like(shift, np.inf)
    sigma[valid] = np.sqrt(var[valid])/gain[valid]
    valid &= np.isfinite(sigma) & (sigma > 0.)
    shift[~valid] = np.nan
    return dict(shift_rad=shift, sigma_rad=sigma, gain=gain, valid=valid, nr_pixels=count.astype(int))


def estimate_strain_uncertainty(shift_rad, sigma_rad, two_theta):
    """Convert angular displacements and standard errors (rad) to tensile-positive strain."""
    angle = np.asarray(two_theta, dtype=float)
    if not np.isfinite(angle).all() or np.any((angle <= 0.) | (angle >= np.pi)):
        raise ValueError('Two theta must lie between 0 and pi radians')
    scale = 2.*np.tan(0.5*angle)
    return -np.asarray(shift_rad)/scale, np.asarray(sigma_rad)/scale


def _radial_geometry(data, coords, field):
    """Detector pixel derivatives at fixed eta, omega and voxel origin, including tilt."""
    geom, events = data['geom'], data['events']
    detector = geom[9:18].reshape(3, 3)
    g = np.einsum('nij,nj->ni', profiles.inverse_stretch(field)[data['ids']], events[:, :3])
    length = np.linalg.norm(g, axis=1)
    angle = 2.*np.arcsin(0.5*geom[18]*length)
    c, s = np.cos(np.radians(coords[:, 1])), np.sin(np.radians(coords[:, 1]))
    x, y, z = events[:, 3:6].T
    origin = np.column_stack((x*c-y*s, x*s+y*c+(coords[:, 0]-geom[26])/1000., z))
    uv = (coords[:, 2:]-geom[22:24])/geom[24:26]
    ray = geom[19:22]+np.dot(uv, detector[:, 1:].T)-origin
    transverse = np.hypot(ray[:, 1], ray[:, 2])
    if np.any(transverse == 0.) or not np.isfinite(angle).all():
        raise ValueError('Invalid diffraction angles')
    tangent = np.column_stack((-transverse, ray[:, 1:]*((ray[:, 0]/transverse)[:, None])))
    normal = detector[:, 0]
    tangent -= ray*(np.dot(tangent, normal)/np.dot(ray, normal))[:, None]
    return angle, np.dot(tangent, detector[:, 1:])*geom[24:26], g/length[:, None]


@njit
def _templates(obs, initial, coords, config, ids, occupancy, slopes, order, cuts, starts, indptr, precision):
    """Integrate event contributions on exactly the raw ProfileModel support."""
    st, sw, sf, ss, angle, radius, width = config
    prediction = np.zeros(len(obs))
    derivative = np.zeros(len(obs))
    mass = np.zeros(indptr[-1])
    indices = np.empty(indptr[-1], dtype=np.int32)
    for r in range(len(starts)):
        for k in range(indptr[r], indptr[r+1]):
            j = starts[r]+k-indptr[r]
            indices[k] = j
            for index in range(cuts[r], cuts[r+1]):
                i = order[index]
                if abs((initial[j, 1]-obs[i, 1]+180.) % 360.-180.) > angle:
                    continue
                if (initial[j, 2]-obs[i, 2])**2+(initial[j, 3]-obs[i, 3])**2 > radius**2:
                    continue
                t = (obs[i, 0]-coords[j, 0])/st
                w = (obs[i, 1]-coords[j, 1]+180.) % 360.-180.
                f = (obs[i, 2]-coords[j, 2])/sf
                s = (obs[i, 3]-coords[j, 3])/ss
                if width == 0.:
                    rocking = math.exp(-0.5*(w/sw)**2)
                else:
                    lo, hi = (w-width/2.)/sw, (w+width/2.)/sw
                    rocking = 0.5*(math.erf(hi/math.sqrt(2.))-math.erf(lo/math.sqrt(2.)))
                value = occupancy[ids[j]]*rocking*math.exp(-0.5*(t*t+f*f+s*s))
                prediction[i] += value
                derivative[i] += value*(f*slopes[j, 0]/sf+s*slopes[j, 1]/ss)
                mass[k] += precision[i]*value
    return prediction, derivative, mass, indices


def build_strain_sinogram(data, field, occupancy, pixel_sigma=None):
    """Extract strain increments relative to a fixed voxel-wise forward projection.
    Args:
        data: Unmerged training observations with rays from cuda_tomo_strain.
        field: Sample-frame reference strains (N, 6), xx yy zz xy xz yz.
        occupancy: Continuous shape weights at the same N voxels.
        pixel_sigma: Optional intensity noise floor for shift fitting.
    Returns:
        measurements, projection: Ray diagnostics and cached ray-to-event
            weights, voxel indices and unit sample-frame scattering directions.
    """
    if data['obs'].shape[1] != 4 or field.shape != (len(occupancy), 6):
        raise ValueError('Use raw four-coordinate samples and fixed orientations')
    rays = data['rays']
    ray = rays['ray']
    order = np.argsort(ray)
    cuts = np.r_[0, np.cumsum(np.bincount(ray))]
    limits = data['limits'][order[cuts[:-1]]]
    if not np.array_equal(data['limits'], limits[ray]):
        raise ValueError('Expected one fixed event interval per translation and reflection')
    starts = limits[:, 0]
    indptr = np.r_[0, np.cumsum(limits[:, 1]-starts, dtype=np.int64)]
    weight = np.broadcast_to(np.asarray(rays['weight'], dtype=float), ray.shape)
    coords = profiles.project(data['events'], data['ids'], profiles.transform(field), data['geom'])[0]
    angles, slopes, directions = _radial_geometry(data, coords, field)
    p, d, mass, index = _templates(data['obs'], data['initial'], coords, data['config'], data['ids'],
                                   occupancy, slopes, order, cuts, starts, indptr, weight)
    fit = extract_radial_shift(ray, data['raw'], p, d, weight, pixel_sigma)
    matrix = csr_matrix((mass, index, indptr), shape=(len(starts), len(coords)))
    matrix.eliminate_zeros()
    total = np.asarray(matrix.sum(axis=1)).ravel()
    matrix.data /= np.repeat(total, np.diff(matrix.indptr))
    angle = matrix.dot(angles)
    valid = fit['valid']
    valid &= total > 0.
    y, sigma = estimate_strain_uncertainty(fit['shift_rad'][valid], fit['sigma_rad'][valid], angle[valid])
    fit.update(hkle=rays['hkle'][rays['group']], dty_um=rays['dty_um'], two_theta_rad=angle,
               strain=np.full(len(angle), np.nan), sigma_strain=np.full(len(angle), np.inf))
    fit['strain'][valid], fit['sigma_strain'][valid] = y, sigma
    return fit, dict(matrix=matrix[valid], ids=data['ids'], directions=directions, size=len(field))
