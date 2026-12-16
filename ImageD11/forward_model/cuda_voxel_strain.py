"""Matrix-free voxel strain refinement on a single scanning 3DXRD slice."""
from __future__ import division

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from ImageD11.forward_model import strain_profiles as profiles

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def settings(options):
    """Validate the optional voxel controls before loading experimental data."""
    cfg = dict(transition=10, iterations=10, fixed_iterations=4, cg_steps=12, cg_tol=0.05,
               anchor=0.001, smoothness=0.01, sigma_deg=None, symmetry=None,
               max_ambiguity=0.5, reopen_fraction=0.001, local_condition=1.e4,
               voxel_strain_tol=1.e-5, voxel_relative_tol=1.e-4, voxel_occupancy_tol=0.005, voxel_patience=2,
               scales=(4, 2, 1), coarse_iterations=2, adaptive=True, max_regularization=4.,
               refine_orientation=False, orientation_iterations=4, max_rotation_deg=0.05,
               rotation_anchor=0.001, rotation_smoothness=0.01)
    if options is not None:
        unknown = set(options).difference(cfg)
        if unknown:
            raise ValueError('Unknown voxel options {}'.format(sorted(unknown)))
        cfg.update(options)
    for key in ('transition', 'iterations', 'fixed_iterations', 'cg_steps', 'voxel_patience',
                'coarse_iterations', 'orientation_iterations'):
        if not isinstance(cfg[key], (int, np.integer)) or cfg[key] < 1:
            raise ValueError('{} must be a positive integer'.format(key))
    for key in ('anchor', 'smoothness', 'cg_tol', 'max_ambiguity', 'reopen_fraction', 'local_condition',
                'voxel_strain_tol', 'voxel_relative_tol', 'voxel_occupancy_tol',
                'max_regularization', 'rotation_anchor', 'rotation_smoothness', 'max_rotation_deg'):
        if not np.isfinite(cfg[key]) or cfg[key] < 0.:
            raise ValueError('Invalid {}'.format(key))
    if (not 0. < cfg['cg_tol'] < 1. or cfg['anchor'] <= 0. or cfg['local_condition'] < 1.
            or max(cfg['max_ambiguity'], cfg['reopen_fraction']) > 1.):
        raise ValueError('Invalid voxel tolerances or regularization')
    scales = np.asarray(cfg['scales'])
    if (scales.ndim != 1 or not len(scales) or scales.dtype.kind not in 'iu'
            or scales[-1] != 1 or np.any(scales[1:] >= scales[:-1])):
        raise ValueError('scales must be decreasing integer widths ending in 1')
    cfg['scales'] = tuple(int(s) for s in scales)
    if (cfg['max_regularization'] < 1. or cfg['rotation_anchor'] <= 0.
            or not 0. < cfg['max_rotation_deg'] < 180.):
        raise ValueError('Check rotation bounds, anchor and adaptive multiplier')
    for key in ('adaptive', 'refine_orientation'):
        if not isinstance(cfg[key], (bool, np.bool_)):
            raise ValueError('{} must be boolean'.format(key))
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
    flat = (step.get('scale', 1) == previous.get('scale', 1) == 1
            and not step['fixed_shape'] and step['applied'] and step['status'] == 'updated'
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


def scale_at(index, cfg):
    """Spend the first iterations on coarse increments, always ending at full resolution."""
    count = min(len(cfg['scales'])-1, (cfg['iterations']-1)//cfg['coarse_iterations'])
    level = min((index-1)//cfg['coarse_iterations'], count)
    return cfg['scales'][level-count-1]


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


def _groups(indices, active, a, b, scale):
    """Tie increments only within connected parts of the same occupied tile."""
    if scale == 1:
        return np.arange(active.sum())
    yx = indices[:, 1:]
    tile = (yx-yx.min(axis=0))//scale
    same = np.all(tile[a] == tile[b], axis=1)
    graph = csr_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(len(active),)*2)
    labels = connected_components(graph, directed=False)[1]
    return np.unique(labels[active], return_inverse=True)[1].ravel()


def direction(jac, delta, occupancy, edges, cfg, bound, indices=None, scale=1):
    """Jointly fit supported voxels with adequate local angular diversity.
    Args:
        jac: Normalized profile Jacobian for the current grain.
        delta: Strain minus affine strain and optional rotation vector, (N, 6 or 9).
        occupancy: Continuous voxel weights, (N,).
        edges: Four-neighbour graph from build_voxel_neighbors.
        cfg: Validated solver controls.
        bound: Dimensionless strain scale.
        indices: Original voxel coordinates in z, y, x order for coarse levels.
        scale: Width of a tile sharing one increment, in voxels.
    Returns:
        step, regularize, info: Increment, penalty operator and solver diagnostics.
    """
    blocks = jac.sensitivity()
    quality = local_information(blocks, occupancy, cfg)
    active = quality['active']
    factor = quality['regularization_factor']
    a, b, weights = edges
    use = active[a] & active[b]
    a, b = a[use], b[use]
    n, width = delta.shape
    anchor = np.full(width, cfg['anchor']/bound**2)
    smooth = np.full(width, cfg['smoothness']/bound**2)
    if width == 9:
        angular = np.radians(cfg['max_rotation_deg'])
        anchor[6:] = cfg['rotation_anchor']/angular**2
        smooth[6:] = cfg['rotation_smoothness']/angular**2
    anchor = factor[:, None]*anchor/max(1, int(active.sum()))
    edge = weights[use]*np.sqrt(factor[a]*factor[b])/max(1, len(a))
    diag = np.bincount(a, weights=edge, minlength=n)+np.bincount(b, weights=edge, minlength=n)
    blocks[:, np.arange(width), np.arange(width)] += anchor+diag[:, None]*smooth
    group = _groups(indices, active, a, b, scale)
    count = int(group.max()+1) if len(group) else 0

    def regularize(x):
        result = anchor*x
        diff = edge[:, None]*smooth*(x[a]-x[b])
        np.add.at(result, a, diff)
        np.add.at(result, b, -diff)
        return result

    def expand(x):
        out = np.zeros_like(delta)
        out[active] = x[group]
        return out

    def restrict(x):
        if scale == 1:
            return x[active]
        out = np.zeros((count,)+x.shape[1:])
        np.add.at(out, group, x[active])
        return out

    def apply(x):
        field = expand(x)
        return restrict(jac.transpose(jac.forward(field))/len(jac.mass) + regularize(field))

    rhs = restrict(-jac.transpose(jac.residual)/len(jac.mass)-regularize(delta))
    step, iterations, relative = _pcg(apply, rhs, restrict(blocks), cfg)
    return expand(step), regularize, dict(active=active, cg_iterations=iterations, cg_relative=relative,
            scale=scale, nr_blocks=count, max_factor=float(factor.max()), nr_active=int(active.sum()),
            nr_supported=int((occupancy >= 0.5).sum()))
