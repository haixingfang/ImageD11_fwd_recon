"""Matrix-free voxel strain refinement on a single scanning 3DXRD slice."""
from __future__ import division

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from ImageD11.forward_model import strain_profiles as profiles

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def settings(options):
    """Validate the six-component direct profile solver settings."""
    cfg = dict(iterations=10, cg_steps=12, cg_tol=0.05, anchor=0.001, smoothness=0.01,
               sigma_deg=None, symmetry=None, local_condition=1.e4, voxel_strain_tol=1.e-5,
               voxel_relative_tol=1.e-4, voxel_patience=2, adaptive=True, max_regularization=4.)
    if options is not None:
        unknown = set(options).difference(cfg)
        if unknown:
            raise ValueError('Unsupported two-step strain options {}'.format(sorted(unknown)))
        cfg.update(options)
    for key in ('iterations', 'cg_steps', 'voxel_patience'):
        if not isinstance(cfg[key], (int, np.integer)) or cfg[key] < 1:
            raise ValueError('{} must be a positive integer'.format(key))
    for key in ('anchor', 'smoothness', 'cg_tol', 'local_condition', 'voxel_strain_tol',
                'voxel_relative_tol', 'max_regularization'):
        if not np.isfinite(cfg[key]) or cfg[key] < 0.:
            raise ValueError('Invalid {}'.format(key))
    if (not 0. < cfg['cg_tol'] < 1. or cfg['anchor'] <= 0. or cfg['local_condition'] < 1.
            or cfg['max_regularization'] < 1. or not isinstance(cfg['adaptive'], (bool, np.bool_))):
        raise ValueError('Invalid voxel tolerances or regularization')
    if cfg['sigma_deg'] is not None:
        if not np.isfinite(cfg['sigma_deg']) or cfg['sigma_deg'] <= 0.:
            raise ValueError('sigma_deg must be positive')
        ops = np.asarray(cfg['symmetry'], dtype=float)
        if (ops.ndim != 3 or ops.shape[1:] != (3, 3) or not len(ops)
                or not np.allclose(np.matmul(ops, ops.transpose(0, 2, 1)), np.eye(3), atol=1.e-6)
                or not np.allclose(np.linalg.det(ops), 1.)
                or not np.any(np.max(abs(ops-np.eye(3)), axis=(1, 2)) < 1.e-6)):
            raise ValueError('Supply proper Cartesian crystal rotations including identity')
        cfg['symmetry'] = ops
    return cfg


def build_voxel_neighbors(grain, cfg):
    """Connect four-neighbours within one grain, optionally weighting by disorientation.
    Args:
        grain: Single grain including its search halo, with crystal-to-sample U.
        cfg: Validated settings. symmetry contains Cartesian proper rotations.
    Returns:
        edges: Source, destination and Gaussian angular weights.
    """
    yx = grain['indices_zyx'][:, 1:]
    yx = yx-yx.min(axis=0)
    index = np.full(yx.max(axis=0)+1, -1, dtype=int)
    index[tuple(yx.T)] = np.arange(len(yx))
    a = np.r_[index[:-1].ravel(), index[:, :-1].ravel()]
    b = np.r_[index[1:].ravel(), index[:, 1:].ravel()]
    valid = (a >= 0) & (b >= 0)
    a, b = a[valid], b[valid]
    weight = np.ones(len(a))
    if cfg['sigma_deg'] is not None:
        U = grain['U']
        delta = np.matmul(U[a].transpose(0, 2, 1), U[b])
        trace = np.full(len(a), -1.)
        for op in cfg['symmetry']:
            trace = np.maximum(trace, np.einsum('nij,ji->n', delta, op))
        angle = np.degrees(np.arccos(np.clip((trace-1.)/2., -1., 1.)))
        weight = np.exp(-0.5*(angle/cfg['sigma_deg'])**2)
    return a, b, weight


class VoxelJacobian(object):
    """Linearization of centred unit profiles. Rebuild after changing the model."""

    def __init__(self, model, field, occupancy):
        self.model = model
        data = model.data
        self.group = data['group']
        self.root = data.get('root', 1.)
        self.mass = data.get('mass', np.diff(data['cuts']))
        self.values = model.linearize(field, occupancy)
        self.q, self.scale = profiles.normalize(self.values, data)
        self.residual = self.q-data['measured']

    def _project(self, x):
        # Remove both the weighted constant and unit profile directions.
        g = self.group
        mean = np.bincount(g, weights=x*self.root)/self.mass
        dot = np.bincount(g, weights=x*self.q)
        return (x-self.root*mean[g]-self.q*dot[g])*self.scale[g]

    def forward(self, step):
        return self._project(self.root*self.model.product(step))

    def transpose(self, vector):
        return self.model.transpose(self.root*self._project(vector))

    def sensitivity(self):
        """Approximate local information before mean/contrast removal."""
        return self.model.blocks((self.root*self.scale[self.group])**2)/len(self.mass)


def _pcg(apply, rhs, blocks, cfg):
    """Block-preconditioned conjugate gradients with a relative residual test."""
    pre = np.linalg.inv(blocks)
    x = np.zeros_like(rhs)
    r = rhs.copy()
    z = np.einsum('nij,nj->ni', pre, r)
    p = z.copy()
    rz = np.sum(r*z)
    initial = np.linalg.norm(r)
    if initial == 0.:
        return x, 0, 0.
    for k in range(cfg['cg_steps']):
        hp = apply(p)
        denom = np.sum(p*hp)
        if not np.isfinite(denom) or denom <= 0.:
            raise ValueError('Non-positive voxel curvature')
        x += (rz/denom)*p
        r -= (rz/denom)*hp
        relative = np.linalg.norm(r)/initial
        if relative <= cfg['cg_tol']:
            break
        z = np.einsum('nij,nj->ni', pre, r)
        new = np.sum(r*z)
        p = z+(new/rz)*p
        rz = new
    return x, k+1, relative


def local_information(blocks, occupancy, cfg):
    """Unregularized per-site sensitivity estimates, before profile projection."""
    eig = np.linalg.eigvalsh(blocks)
    least = np.maximum(eig[:, 0], 0.)
    condition = np.full(len(blocks), np.inf)
    valid = least > 0.
    condition[valid] = np.sqrt(eig[valid, -1]/least[valid])
    active = (occupancy >= 0.5) & (condition <= cfg['local_condition'])
    factor = np.ones(len(least))
    if cfg['adaptive'] and active.any():
        strength = np.sqrt(least[active])
        factor[active] = np.clip(np.median(strength)/strength, 1., cfg['max_regularization'])
    return dict(active=active, min_information=least, condition=condition, regularization_factor=factor)
