"""Radial profile initializer for grain strain on fixed sparse observations."""
from __future__ import division

import numpy as np
from numba import njit

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def detector_two_theta(data):
    """Return sample-origin scattering angles in radians for measured fc, sc.

    Tilt and signed pixel pitches follow strain_profiles.geometry_vector.
    Predictions retain voxel parallax through the original 4D projector.
    """
    geom = data['geom']
    axes = geom[9:18].reshape(3, 3)[:, 1:]
    angles = np.empty(len(data['obs']))
    for first in range(0, len(angles), 262144):
        part = slice(first, first+262144)
        uv = (data['obs'][part, 2:4]-geom[22:24])/geom[24:26]
        xyz = geom[19:22] + np.dot(uv, axes.T)
        angles[part] = np.arctan2(np.hypot(xyz[:, 1], xyz[:, 2]), xyz[:, 0])
    return angles


@njit
def _cdf(order, cuts, weight, values):
    """Compute each ray's weighted intensity CDF on the sorted angular support."""
    cdf = np.empty(len(order))
    inverse = np.zeros(len(cuts)-1)
    for k in range(len(inverse)):
        a, b = cuts[k], cuts[k+1]
        total = 0.
        for j in range(a, b):
            i = order[j]
            total += weight[i]*values[i]
            cdf[j] = total
        if total > 0.:
            inverse[k] = 1./total
            for j in range(a, b):
                cdf[j] /= total
    return cdf, inverse


@njit
def _product(order, cuts, weight, scale, cdf, inverse, x, transpose):
    """Apply the exact normalized cumulative-intensity derivative or its adjoint."""
    result = np.empty(len(order))
    for k in range(len(inverse)):
        a, b = cuts[k], cuts[k+1]
        total = 0.
        running = 0.
        if transpose:
            for j in range(a, b):
                total += scale[j]*x[j]*cdf[j]
            for j in range(b-1, a-1, -1):
                i = order[j]
                running += scale[j]*x[j]
                result[i] = weight[i]*inverse[k]*(running-total)
        else:
            for j in range(a, b):
                i = order[j]
                total += weight[i]*x[i]
            for j in range(a, b):
                i = order[j]
                running += weight[i]*x[i]
                result[j] = scale[j]*inverse[k]*(running-cdf[j]*total)
    return result


@njit
def _diagonal(order, cuts, weight, scale, cdf, inverse):
    """Diagonal of the radial normal operator in the original pixel order."""
    out = np.empty(len(order))
    for k in range(len(inverse)):
        a, b = cuts[k], cuts[k+1]
        total = 0.
        for j in range(a, b):
            total += (scale[j]*(1.-cdf[j]))**2
        for j in range(a, b):
            i = order[j]
            out[i] = max(0., total)*(weight[i]*inverse[k])**2
            total += scale[j]**2*(2.*cdf[j]-1.)
    return out


class RadialProfiles(object):
    """Compare angular intensity distributions within each (HKL, branch, dty).

    Integrate squared CDF differences over each ray's angular span. Equal
    weight per reflection, measured intensity fractions within a reflection.
    Tied radii have zero interval width. Empty or single-radius measured rays
    contain no shift information. No unmeasured detector pixels are invented.
    """

    def __init__(self, data):
        rays = data['rays']
        angle = detector_two_theta(data)
        self.order = np.lexsort((angle, rays['ray']))
        self.cuts = np.r_[0, np.cumsum(np.bincount(rays['ray']))]
        self.weight = np.broadcast_to(np.asarray(rays['weight'], dtype=float), angle.shape)
        angle = angle[self.order]
        span = angle[self.cuts[1:]-1]-angle[self.cuts[:-1]]
        mass = rays['measured']
        group = rays['group']
        valid = (span > 0.) & (mass > 0.)
        total = np.bincount(group, weights=mass*valid)
        self.count = int(valid.sum())
        self.scale = np.zeros(len(angle))
        if self.count:
            factor = np.zeros(len(mass))
            factor[valid] = mass[valid]/total[group[valid]]/span[valid]/np.count_nonzero(total)
            self.scale[:-1] = np.diff(angle)
            self.scale[self.cuts[1:]-1] = 0.
            self.scale = np.sqrt(self.scale*np.repeat(factor, np.diff(self.cuts)))
        self.measured = _cdf(self.order, self.cuts, self.weight, data['raw'])[0]
        self.valid = valid
        self.fraction = np.zeros(len(mass))
        if self.count:
            self.fraction[valid] = mass[valid]/total[group[valid]]/np.count_nonzero(total)

    def residual(self, values, linearize=False):
        """Return weighted CDF residuals. Missing predicted rays incur unit loss."""
        cdf, inverse = _cdf(self.order, self.cuts, self.weight, values)
        if linearize:
            self.args = (self.order, self.cuts, self.weight, self.scale, cdf, inverse)
        residual = self.scale*(cdf-self.measured)
        missing = self.valid & (inverse == 0.)
        if missing.any():
            residual[np.repeat(missing, np.diff(self.cuts))] = 0.
            residual[self.cuts[1:][missing]-1] = np.sqrt(self.fraction[missing])
        return residual

    def forward(self, x):
        return _product(*(self.args+(x, False)))

    def transpose(self, x):
        return _product(*(self.args+(x, True)))

    def diagonal(self):
        return _diagonal(*self.args)
