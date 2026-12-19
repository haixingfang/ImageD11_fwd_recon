"""Hierarchical strain corrections on separate bilinear grids for each grain."""
from __future__ import division

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ImageD11.forward_model import cuda_voxel_strain as voxel
from ImageD11.forward_model import strain_profiles as profiles

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def settings(options):
    """Validate nested strain grids and optional orientation-aware edges."""
    options = dict(options or {})
    spacing = np.asarray(options.pop('control_spacing', (16, 8, 4, 2)))
    damping = options.pop('control_damping', 0.01)
    boundary = options.pop('control_boundary_deg', None)
    if (spacing.ndim != 1 or not spacing.size or spacing.dtype.kind not in 'iu'
            or np.any(spacing < 1) or np.any(spacing[1:] >= spacing[:-1])):
        raise ValueError('control_spacing needs decreasing positive integer spacings in voxels')
    if not np.isfinite(damping) or damping <= 0.:
        raise ValueError('control_damping must be finite and positive')
    if boundary is not None and (not np.isfinite(boundary) or boundary <= 0. or options.get('sigma_deg') is None):
        raise ValueError('control_boundary_deg needs a positive angle, sigma_deg and symmetry')
    cfg = voxel.settings(options)
    cfg.update(control_spacing=tuple(int(x) for x in spacing),
               control_damping=float(damping), control_boundary_deg=boundary)
    return cfg


def control_basis(indices, active, edges, spacing):
    """Build a sparse voxel-to-node interpolation matrix.
    Args:
        indices: Integer voxel positions (z, y, x), one slice and one grain.
        active: Supported, locally resolved sites. Other rows stay zero.
        edges: Within-domain neighbour edges (a, b, weight).
        spacing: Positive integer node spacing in original map pixels.
    Returns:
        basis: CSR matrix with at most four nonzeros per voxel. Disconnected
            regions never share a node, even inside the same grid square.
    """
    n = len(indices)
    ids = np.flatnonzero(active)
    if not ids.size:
        return csr_matrix((n, 0))
    a, b, weight = edges
    keep = active[a] & active[b] & (weight > 0.)
    graph = csr_matrix((weight[keep], (a[keep], b[keep])), shape=(n, n))
    regions = connected_components(graph, directed=False)[1][ids]
    yx = np.asarray(indices[ids, 1:], dtype=np.int64)
    yx -= yx.min(axis=0)
    y, x = (yx//spacing).T
    v, u = ((yx % spacing)/float(spacing)).T
    stride = x.max()+2
    node = (regions.astype(np.int64)*(y.max()+2)+y)*stride+x
    nodes = node[:, None]+np.array([0, 1, stride, stride+1])
    weights = np.column_stack(((1.-u)*(1.-v), u*(1.-v), (1.-u)*v, u*v))
    row, col = np.nonzero(weights)
    unique, compact = np.unique(nodes[row, col], return_inverse=True)
    return csr_matrix((weights[row, col], (ids[row], compact.ravel())), shape=(n, len(unique)))


def control_edges(grain, cfg):
    """Keep control interpolation and regularization within the same domains."""
    a, b, weight = voxel.build_voxel_neighbors(grain, cfg)
    if cfg['control_boundary_deg'] is not None:
        threshold = np.exp(-0.5*(cfg['control_boundary_deg']/cfg['sigma_deg'])**2)
        weight = np.where(weight >= threshold, weight, 0.)
    return a, b, weight


def _penalty(edges, quality, cfg, bound, width):
    """Penalize strain magnitude and differences along supported edges."""
    active = quality['active']
    factor = quality['regularization_factor']
    a, b, w = edges
    use = active[a] & active[b] & (w > 0.)
    a, b = a[use], b[use]
    anchor = np.full(width, cfg['anchor']/bound**2)
    smooth = np.full(width, cfg['smoothness']/bound**2)
    diagonal = (factor*active)[:, None]*anchor/max(1, int(active.sum()))
    weight = w[use]*np.sqrt(factor[a]*factor[b])/max(1, len(a))
    lap = csr_matrix((np.r_[weight, weight, -weight, -weight], (np.r_[a, b, a, b], np.r_[a, b, b, a])),
                     shape=(len(active), len(active)))

    def apply(x):
        return diagonal*x+lap.dot(x)*smooth

    return apply, diagonal+lap.diagonal()[:, None]*smooth


def _direction(jac, basis, penalty, diag, field, damping, cfg):
    """Solve the regularized normal equations with matrix-free profile derivatives."""
    norm = len(jac.mass)
    blocks = jac.sensitivity()
    ix = np.arange(6)
    blocks[:, ix, ix] += diag
    reduced = basis.multiply(basis).T.dot(blocks.reshape(len(blocks), -1)).reshape(-1, 6, 6)
    lm = damping*reduced[:, ix, ix]
    reduced[:, ix, ix] += lm
    rhs = -basis.T.dot(jac.transpose(jac.residual)/norm+penalty(field))

    def apply(x):
        dx = basis.dot(x)
        return basis.T.dot(jac.transpose(jac.forward(dx))/norm+penalty(dx))+lm*x

    step, count, relative = voxel._pcg(apply, rhs, reduced, cfg)
    increment = basis.dot(step)
    linear = np.sum(step*rhs)
    # Recover the undamped quadratic term even for an inexact PCG solve.
    signal = jac.forward(increment)
    quadratic = np.dot(signal, signal)/norm+np.sum(increment*penalty(increment))
    return increment, linear, quadratic, count, relative


def _loss(data, values):
    """Mean squared profile error after removing background and contrast."""
    q = profiles.normalize(values, data)[0]
    diff = q-data['measured']
    err = np.bincount(data['group'], weights=diff**2)
    err[np.bincount(data['group'], weights=q*q) < 0.5] = 4.
    return err.mean()


def _step(trial, model, basis, penalty, diag, cfg, context, damping):
    """Backtrack within physical limits and adapt damping using actual/predicted gain."""
    field = trial['field']
    weights = trial['occupancy']
    jac = voxel.VoxelJacobian(model, field, weights)
    dx, linear, quadratic, count, relative = _direction(jac, basis, penalty, diag, field, damping, cfg)
    loss = _loss(model.data, jac.values)
    before = loss+np.sum(field*penalty(field))
    info = dict(cg_iterations=count, cg_relative=relative, nr_controls=basis.shape[1],
                damping=damping, train_before=loss, train_after=loss, fixed_shape=True,
                step_scale=0., applied=False, status='no_descent', objective_before=before,
                strain_change_p95=0., strain_change=0., occupancy_change=0.)
    reject = dict(strain=0, projection=0, dty=0, omega=0, detector=0, objective=0)
    info['rejections'] = reject
    active = trial['quality']['active']
    for attempt in range(context['retries']+1):
        alpha = 0.5**attempt
        current = field+alpha*dx
        if not np.max(abs(current[:, :6])) < context['bound']:
            reject['strain'] += 1
            continue
        try:
            coords = context['coordinates'](dict(trial, field=current))
        except ValueError:
            reject['projection'] += 1
            continue
        shift = context['shifts'](coords, trial['reference_coords'])
        if not np.all(shift < context['window']):
            for key, limited in zip(('dty', 'omega', 'detector'), shift >= context['window']):
                if limited:
                    reject[key] += 1
            continue
        values = model.evaluate(current, weights)[0]
        loss = _loss(model.data, values)
        after = loss+np.sum(current*penalty(current))
        expected = 2.*alpha*linear-alpha**2*quadratic
        if expected <= 0. or not after < before:
            reject['objective'] += 1
            continue
        ratio = (before-after)/expected
        change = np.max(abs(alpha*dx[active, :6]), axis=1)
        info.update(step_scale=alpha, applied=True, status='updated', train_after=loss,
                    objective_after=after, gain_ratio=ratio, max_shift=shift,
                    strain_change=change.max(), strain_change_p95=np.percentile(change, 95),
                    relative_change=(before-after)/max(before, np.finfo(float).eps))
        trial.update(field=current, coords=coords)
        if alpha < 1. or ratio < 0.25 or relative > cfg['cg_tol']:
            damping *= 4.
        elif ratio > 0.75:
            damping /= 2.
        return info, np.clip(damping, 1.e-10, 1.e6)
    return info, min(1.e6, damping*10.)


def fit_level(state, spacing, cfg, context, log):
    """Fit all six strain components with frozen voxel orientations and support.
    Args:
        state: Accepted field, fixed training pixels and hard grain mask.
        spacing: Bilinear control pitch in map voxels.
        cfg: Settings from settings().
        context: Projection functions, geometry limits, backend and logger.
        log: Per-grain diagnostics updated in place.
    Returns:
        trial, reason: Candidate field and termination reason before validation.
    """
    trial = dict(state)
    model = profiles.ProfileModel(state['fixed'], state['basis'], context['backend'])
    try:
        jac = voxel.VoxelJacobian(model, state['field'], state['occupancy'])
        quality = voxel.local_information(jac.sensitivity(), state['occupancy'], cfg)
        del jac
        if not quality['active'].any():
            return None, 'no_support'
        edges = control_edges(state['grain'], cfg)
        basis = control_basis(state['grain']['indices_zyx'], quality['active'], edges, spacing)
        penalty, diag = _penalty(edges, quality, cfg, context['bound'], model.width)
        damping = cfg['control_damping']
        flat, failed = 0, 0
        reason = 'iteration_limit'
        trial['quality'] = quality
        for step in range(cfg['iterations']):
            info, damping = _step(trial, model, basis, penalty, diag, cfg, context, damping)
            info.update(stage='intensity', iteration=len(log['history'])+1, spacing=spacing,
                        nr_active=int(quality['active'].sum()), level_iteration=step+1,
                        fixed_train=info['train_after'])
            log['history'].append(info)
            small = (info['step_scale'] == 1. and info['relative_change'] <= cfg['voxel_relative_tol']
                     and info['strain_change_p95'] <= cfg['voxel_strain_tol']
                     and info['cg_relative'] <= cfg['cg_tol'] and info['damping'] <= 1.)
            flat = flat+1 if small else 0
            failed = 0 if info['applied'] else failed+1
            info['plateau_count'] = flat
            if context['verbose']:
                context['log_step'](state, info)
            if small and info['strain_change'] <= context['strain_tol']:
                reason = 'converged'
                break
            if flat >= cfg['voxel_patience']:
                reason = 'plateau'
                break
            if failed >= cfg['voxel_patience']:
                reason = 'stalled'
                break
        return trial, reason
    finally:
        model.close()
