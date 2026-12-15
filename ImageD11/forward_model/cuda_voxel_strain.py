"""Matrix-free voxel strain refinement on a single scanning 3DXRD slice."""
from __future__ import division

import numpy as np
from ImageD11.forward_model import strain_profiles as profiles

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def settings(options):
    """Validate the optional voxel controls before loading experimental data."""
    cfg = dict(transition=10, iterations=10, fixed_iterations=4, cg_steps=12, cg_tol=0.05,
               anchor=0.001, smoothness=0.01, sigma_deg=None, symmetry=None,
               max_ambiguity=0.5, reopen_fraction=0.001, local_condition=1.e4,
               voxel_strain_tol=1.e-5, voxel_relative_tol=1.e-4, voxel_occupancy_tol=0.005, voxel_patience=2)
    if options is not None:
        unknown = set(options).difference(cfg)
        if unknown:
            raise ValueError('Unknown voxel options {}'.format(sorted(unknown)))
        cfg.update(options)
    for key in ('transition', 'iterations', 'fixed_iterations', 'cg_steps', 'voxel_patience'):
        if not isinstance(cfg[key], (int, np.integer)) or cfg[key] < 1:
            raise ValueError('{} must be a positive integer'.format(key))
    for key in ('anchor', 'smoothness', 'cg_tol', 'max_ambiguity', 'reopen_fraction', 'local_condition',
                'voxel_strain_tol', 'voxel_relative_tol', 'voxel_occupancy_tol'):
        if not np.isfinite(cfg[key]) or cfg[key] < 0.:
            raise ValueError('Invalid {}'.format(key))
    if (not 0. < cfg['cg_tol'] < 1. or cfg['anchor'] <= 0. or cfg['local_condition'] < 1.
            or max(cfg['max_ambiguity'], cfg['reopen_fraction']) > 1.):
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


def ownership_change(state, current):
    """Fraction of intensity added, lost or reassigned since the last fitted ownership."""
    old = state['train']
    if not len(old) or not len(current):
        return float(len(old) != len(current))
    # Rows arrive in increasing sparse pixel order. Ignore changes of nearest
    # voxel within the same grain, HKL and rocking branch.
    i = np.searchsorted(old[:, -1], current[:, -1])
    j = np.flatnonzero(i < len(old))
    i = i[j]
    groups = state['group']
    same = ((old[i, -1] == current[j, -1]) &
            (groups[old[i, 5].astype(int)] == groups[current[j, 5].astype(int)]))
    a, b = old[:, 4], current[:, 4]
    if 'match_sigma' in state:
        a, b = a*old[:, 6], b*current[:, 6]
    common = np.minimum(a[i[same]], b[j[same]]).sum()
    total = a.sum()+b.sum()-common
    return max(0., 1.-common/total) if total else 0.


def ready(state, cfg, tolerance, patience):
    """Allow an early handoff if strain has settled while the shape still evolves."""
    if state['status'] != 'pending' or 'best' not in state or state['best_score'] >= state['train_before']:
        return False
    for key in ('initial_ambiguity', 'ambiguity'):
        if not state[key]['ambiguous_fraction'] <= cfg['max_ambiguity']:
            return False
    if state.get('stable'):
        return True
    recent = state['history'][state.get('last_reopened', 0):][-patience:]
    return (len(recent) == patience and recent[-1]['iteration'] >= cfg['transition']
            and all(h.get('applied') and h['step_scale'] == 1. and h['strain_change'] <= tolerance
                    and h['status'] in ('iteration_limit', 'converged') for h in recent))


def track_plateau(log, cfg):
    """Count consecutive full voxel updates after shape refinement resumes.
    Args:
        log: Per-grain voxel report with the latest step appended.
        cfg: Validated voxel options. Strain is dimensionless.
    Returns:
        None. Store changes and the plateau count in the current history entry.
    """
    history = log['history']
    step = history[-1]
    previous = history[-2] if len(history) > 1 else {}
    before = previous.get('fixed_train', np.nan)
    after = step.get('fixed_train', np.nan)
    relative = np.nan
    if np.isfinite(before) and np.isfinite(after):
        relative = abs(after-before)/max(abs(before), np.finfo(float).eps)
    flat = (not step['fixed_shape'] and step['applied'] and step['status'] == 'updated'
            and step['step_scale'] == 1. and relative <= cfg['voxel_relative_tol']
            and step['strain_change_p95'] <= cfg['voxel_strain_tol']
            and step['occupancy_change'] <= cfg['voxel_occupancy_tol'])
    count = previous.get('plateau_count', 0)+1 if flat else 0
    step.update(relative_change=relative, plateau_count=count)
    if count >= cfg['voxel_patience']:
        log['status'] = 'plateau'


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


def direction(jac, delta, occupancy, edges, cfg, bound):
    """Jointly fit supported voxels with adequate local angular diversity.
    Args:
        jac: Normalized profile Jacobian for the current grain.
        delta: Local strain minus affine strain, (N, 6).
        occupancy: Continuous voxel weights, (N,).
        edges: Four-neighbour graph from build_voxel_neighbors.
        cfg: Validated solver controls.
        bound: Dimensionless strain scale.
    Returns:
        step, regularize, info: Increment, penalty operator and solver diagnostics.
    """
    blocks = jac.sensitivity()
    eig = np.linalg.eigvalsh(blocks)
    active = (occupancy >= 0.5) & (eig[:, 0] > 0.) & (eig[:, 0]*cfg['local_condition']**2 >= eig[:, -1])
    a, b, weights = edges
    use = active[a] & active[b]
    a, b = a[use], b[use]
    n = len(active)
    anchor = cfg['anchor']/(bound**2*max(1, int(active.sum())))
    smooth = weights[use]*cfg['smoothness']/(bound**2*max(1, len(a)))
    diag = anchor + np.bincount(a, weights=smooth, minlength=n) + np.bincount(b, weights=smooth, minlength=n)
    blocks += diag[:, None, None]*np.eye(6)

    def regularize(x):
        result = anchor*x
        diff = smooth[:, None]*(x[a]-x[b])
        np.add.at(result, a, diff)
        np.add.at(result, b, -diff)
        return result

    def apply(x):
        out = jac.transpose(jac.forward(x))/len(jac.mass) + regularize(x)
        out[~active] = 0.
        return out

    rhs = -jac.transpose(jac.residual)/len(jac.mass)-regularize(delta)
    rhs[~active] = 0.
    step, iterations, relative = _pcg(apply, rhs, blocks, cfg)
    return step, regularize, dict(active=active, cg_iterations=iterations, cg_relative=relative,
                                  nr_active=int(active.sum()), nr_supported=int((occupancy >= 0.5).sum()))
