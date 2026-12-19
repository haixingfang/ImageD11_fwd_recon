"""Projection and sparse profile derivatives for tomographic strain fitting."""
from __future__ import division

import math
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def geometry_vector(events):
    p = events['p']
    return np.r_[events['sample'].ravel(), np.asarray(p['RotDet']).ravel(),
                 p['wavelength'], p['Lsam2det'], p['dety00'], p['detz00'],
                 p['dety0'], p['detz0'], (1. if p['flip_lr_flag'] else -1.)/p['pixelysize'],
                 (1. if p['flip_ud_flag'] else -1.)/p['pixelzsize'], events['y0']].astype(float)


def _projection(block, ids, inverse, geom, derivative):
    """Differentiate the implicit Bragg condition on a fixed transverse branch."""
    sample = geom[:9].reshape(3, 3)
    detector = geom[9:18].reshape(3, 3)
    wavelength = geom[18]
    joint = inverse.ndim == 4
    inv = inverse[ids, 0] if joint else inverse[ids]
    g = np.einsum('nij,nj->ni', inv, block[:, :3])
    gx, gy, gz = np.dot(g, sample.T).T
    target = -0.5*wavelength*(gx*gx + gy*gy + gz*gz)
    radius = np.hypot(gx, gy)
    if np.any(np.abs(target) >= radius):
        raise ValueError('Bragg turning point')
    angle = block[:, 8]*np.arccos(target/radius) - np.arctan2(gy, gx)
    angle = block[:, 9] + (angle - block[:, 9] + np.pi) % (2*np.pi) - np.pi
    c, s = np.cos(angle), np.sin(angle)
    transverse = s*gx + c*gy
    rx, ry, rz, x, y = block[:, 3:8].T
    shift = -x*s - y*c
    origin = np.column_stack((rx*c - ry*s, rx*s + ry*c + shift, rz))
    ray = np.column_stack((1. + wavelength*target, wavelength*transverse, wavelength*gz))
    delta = origin - geom[19:22]
    denom = np.dot(ray, detector[:, 0])
    if np.any(np.abs(denom) < 1.e-10):
        raise ValueError('Ray parallel to detector')
    dist = -np.dot(delta, detector[:, 0])/denom
    if np.any(dist <= 0.):
        raise ValueError('Detector behind voxel')
    pixels = np.dot(delta + dist[:, None]*ray, detector[:, 1:])*geom[24:26] + geom[22:24]
    coord = np.column_stack((geom[26] + 1000.*shift, np.degrees(angle), pixels))
    if not derivative:
        return coord, None
    jac = np.empty((len(ids), 4, 9 if joint else 6))
    # d(V^-1 g0) = -V^-1 dE g. Shears perturb both symmetric entries.
    components = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    for k in range(jac.shape[2]):
        if joint:
            dg = np.einsum('nij,nj->ni', inverse[ids, k+1], block[:, :3])
        else:
            i, j = components[k]
            dg = -inv[:, :, i]*g[:, j, None]
            if i != j:
                dg -= inv[:, :, j]*g[:, i, None]
        dx, dy, dz = np.dot(dg, sample.T).T
        dt = -wavelength*(gx*dx + gy*dy + gz*dz)
        da = (c*dx - s*dy - dt)/transverse
        dm = (-x*c + y*s)*da
        dray = wavelength*np.column_stack((dt, s*dx + c*dy + target*da, dz))
        offset = dist[:, None]*dray
        offset[:, 0] -= (rx*s + ry*c)*da
        offset[:, 1] += (rx*c - ry*s)*da + dm
        offset -= ray*(np.dot(offset, detector[:, 0])/denom)[:, None]
        jac[:, 0, k] = 1000.*dm
        jac[:, 1, k] = np.degrees(da)
        jac[:, 2:, k] = np.dot(offset, detector[:, 1:])*geom[24:26]
    return coord, jac


def project(events, ids, inverse, geom, derivative=False):
    """Return positions (um, deg, fc, sc) and local strain or joint derivatives."""
    coords = np.empty((len(ids), 4))
    jac = np.empty((len(ids), 4, 9 if inverse.ndim == 4 else 6)) if derivative else None
    for start in range(0, len(ids), 32768):
        section = slice(start, start + 32768)
        coords[section], local = _projection(events[section], ids[section], inverse, geom, derivative)
        if derivative:
            jac[section] = local
    return coords, jac


@njit
def profiles(obs, limits, start, initial, coords, jac, ids, basis, occupancy, config,
             result, residual, gradient, adjoint):
    """Evaluate P and dP/de, or apply the transpose to an occupancy residual."""
    st, sw, sf, ss, angle, radius, width = config
    nterm = (result.shape[1] - 1)//6
    width_j = jac.shape[2]
    local = np.empty(width_j)
    for row in range(len(result)):
        i = start + row
        amplitude = 1.
        if obs.shape[1] == 8:
            sw, sf, ss, amplitude = obs[i, 4:8]
        for j in range(limits[i, 0], limits[i, 1]):
            if abs((initial[j, 1] - obs[i, 1] + 180.) % 360. - 180.) > angle:
                continue
            if (initial[j, 2] - obs[i, 2])**2 + (initial[j, 3] - obs[i, 3])**2 > radius**2:
                continue
            v = ids[j]
            t = (obs[i, 0] - coords[j, 0])/st
            w = (obs[i, 1] - coords[j, 1] + 180.) % 360. - 180.
            f = (obs[i, 2] - coords[j, 2])/sf
            s = (obs[i, 3] - coords[j, 3])/ss
            beam = amplitude*math.exp(-0.5*(t*t + f*f + s*s))
            if width == 0.:
                rocking = math.exp(-0.5*(w/sw)**2)
                slope = rocking*w/(sw*sw)
            else:
                lo, hi = (w - width/2.)/sw, (w + width/2.)/sw
                rocking = 0.5*(math.erf(hi/math.sqrt(2.)) - math.erf(lo/math.sqrt(2.)))
                slope = (math.exp(-0.5*lo*lo) - math.exp(-0.5*hi*hi))/(math.sqrt(2.*math.pi)*sw)
            if adjoint == 1:
                gradient[v] += residual[i]*beam*rocking
                continue
            value = occupancy[v]*beam*rocking
            if adjoint == 0:
                result[row, 0] += value
            if nterm or adjoint >= 2:
                for k in range(width_j):
                    d = value*(t/st*jac[j, 0, k] + f/sf*jac[j, 2, k] + s/ss*jac[j, 3, k])
                    d += occupancy[v]*beam*slope*jac[j, 1, k]
                    if adjoint == 2:
                        result[row, 0] += d*gradient[width_j*v+k]
                    elif adjoint == 3:
                        gradient[width_j*v+k] += d*residual[i]
                    elif adjoint == 4:
                        local[k] = d
                        for l in range(k+1):
                            gradient[(width_j*v+k)*width_j+l] += residual[i]*d*local[l]
                    else:
                        for m in range(nterm):
                            result[row, 1 + m*6 + k] += basis[v, m]*d


class ProfileModel(object):
    """Keep fixed events and observations resident during one inner optimization."""

    def __init__(self, data, basis, backend, joint=False):
        self.data = data
        self.width = 9 if joint else 6
        self.basis = np.ascontiguousarray(basis, dtype=float)
        self.device = None
        if backend == 'cuda':
            from ImageD11.forward_model.cuda_strain_kernels import DeviceProfiles
            self.device = DeviceProfiles(data, self.basis, self.width)
        elif backend != 'cpu':
            raise ValueError("backend must be 'cpu' or 'cuda'")

    def linearize(self, field, occupancy):
        """Cache event derivatives at one Gauss-Newton iterate until the next evaluation."""
        if np.shape(field) != (len(self.basis), self.width) or np.shape(occupancy) != (len(self.basis),):
            raise ValueError('Check voxel component count and occupancy')
        self.weights = occupancy
        inv = transform(field, derivative=True)
        if self.device is not None:
            return self.device.linearize(inv, occupancy)
        d = self.data
        self.coords, self.jac = project(d['events'], d['ids'], inv, d['geom'], True)
        return self._product(0, None)

    def _product(self, mode, vector):
        """Modes 0/2/3/4 compute prediction, Jv, transpose and local Gram blocks."""
        if mode == 2 and np.shape(vector) != (len(self.weights), self.width):
            raise ValueError('Incorrect voxel step shape')
        if mode >= 3 and np.shape(vector) != (len(self.data['obs']),):
            raise ValueError('Expected a vector with one entry per observation')
        if self.device is not None:
            return self.device.product(mode, vector)
        d = self.data
        out = np.zeros((len(d['obs']), 1))
        gradient = np.zeros(len(self.weights)*(self.width**2 if mode == 4 else self.width))
        residual = np.empty(0)
        if mode == 2:
            gradient = vector.ravel()
        elif mode >= 3:
            residual = vector
        profiles(d['obs'], d['limits'], 0, d['initial'], self.coords, self.jac, d['ids'],
                 self.basis, self.weights, d['config'], out, residual, gradient, mode)
        return out[:, 0] if mode < 3 else gradient

    def product(self, field_step):
        """Apply the unnormalized pixel Jacobian to voxel increments."""
        return self._product(2, field_step)

    def transpose(self, residual):
        """Backproject the pixel residual into local parameter space."""
        return self._product(3, residual).reshape(-1, self.width)

    def blocks(self, weights):
        """Local event Gram approximation for block preconditioning."""
        lower = self._product(4, weights).reshape(-1, self.width, self.width)
        return lower + np.tril(lower, -1).transpose(0, 2, 1)

    def close(self):
        if self.device is not None:
            self.device.close()

    def evaluate(self, field, occupancy, derivative=False, residual=None):
        """Return profiles, per-reflection moments, or the occupancy backprojection."""
        d = self.data
        if derivative and (self.width != 6 or field.shape[1] != 6):
            raise ValueError('Use linearize for joint voxel derivatives')
        inverse = transform(field)
        if self.device is not None:
            return self.device.evaluate(inverse, occupancy, derivative, residual)
        coords, jac = project(d['events'], d['ids'], inverse, d['geom'], derivative)
        if jac is None:
            jac = np.empty((0, 4, 6))
        size = len(d['obs'])
        dim = 6*self.basis.shape[1] if derivative else 0
        moments = np.zeros((len(d['cuts']) - 1, dim + 3, dim + 3)) if derivative else None
        gradient = np.zeros(len(occupancy))
        values = np.empty(size)
        adjoint = residual is not None
        if not adjoint:
            residual = np.empty(0)
        for start in range(0, size, 32768):
            end = min(size, start + 32768)
            out = np.zeros((end - start, dim + 1))
            profiles(d['obs'], d['limits'], start, d['initial'], coords, jac, d['ids'],
                     self.basis, occupancy, d['config'], out, residual, gradient, int(adjoint))
            values[start:end] = out[:, 0]
            if derivative:
                root = np.ones(end-start)
                if 'root' in d:
                    root = d['root'][start:end]
                    out *= root[:, None]
                block = np.column_stack((root, d['measured'][start:end], out))
                for group, left, right in fragments(d['cuts'], start, end):
                    a = block[left:right]
                    moments[group] += np.dot(a.T, a)
        if adjoint:
            return gradient
        return values, moments


def fragments(cuts, start, end):
    """Split a bounded work buffer at reflection boundaries."""
    first = np.searchsorted(cuts, start, side='right') - 1
    last = np.searchsorted(cuts, end)
    for i in range(first, last):
        yield i, max(0, cuts[i] - start), min(end, cuts[i + 1]) - start


def tensors(field):
    return field[:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]


def inverse_stretch(field):
    return np.linalg.inv(np.eye(3) + tensors(field))


def _skew(v):
    """Matrix [v]x acting on sample-frame column vectors."""
    return np.cross(np.eye(3), v[:, None, :])


def rotation_matrices(phi):
    """Convert sample-frame rotation vectors in radians to rotation matrices."""
    rotation = Rotation.from_rotvec(phi)
    if hasattr(rotation, 'as_matrix'):
        return rotation.as_matrix()
    return rotation.as_dcm()  # SciPy 1.2 on Python 2.7


def transform(field, derivative=False):
    """Return A = (I+E)^-1 R for six strains and optional rotation vector in radians.

    For the joint Jacobian pack A and its nine partial derivatives per voxel.
    The six-component path retains the compact symmetric strain kernel.
    """
    inv = inverse_stretch(field)
    if field.shape[1] == 6:
        return inv
    if field.shape[1] != 9:
        raise ValueError('Expected six strain or nine joint components')
    phi = field[:, 6:]
    rotation = rotation_matrices(phi)
    matrix = np.matmul(inv, rotation)
    if not derivative:
        return matrix
    out = np.empty((len(field), 10, 3, 3))
    out[:, 0] = matrix
    for k, component in enumerate(tensors(np.eye(6))):
        out[:, k+1] = np.matmul(np.matmul(-inv, component), matrix)
    # dR = [J_left(phi) dphi]x R. Avoid cancellation near zero rotation.
    theta = np.linalg.norm(phi, axis=1)
    b = np.full_like(theta, 1./6.)
    np.divide(theta-np.sin(theta), theta**3, out=b, where=theta > 1.e-4)
    skew = _skew(phi)
    a = 0.5*np.sinc(theta/(2.*np.pi))**2
    left = np.eye(3) + a[:, None, None]*skew + b[:, None, None]*np.matmul(skew, skew)
    for k in range(3):
        out[:, 7+k] = np.matmul(np.matmul(inv, _skew(left[:, :, k])), rotation)
    return out


def normalize(values, data):
    """Return centred unit profiles and inverse norms for the weighted Jacobian."""
    g = data['group']
    if 'root' in data:
        root = data['root']
        means = np.bincount(g, weights=values*root*root)/data['mass']
        centred = root*(values-means[g])
    else:
        centred = values-(np.bincount(g, weights=values)/np.diff(data['cuts']))[g]
    norm = np.sqrt(np.bincount(g, weights=centred*centred))
    inverse = np.zeros_like(norm)
    np.divide(1., norm, out=inverse, where=norm > 0.)
    return centred*inverse[g], inverse
