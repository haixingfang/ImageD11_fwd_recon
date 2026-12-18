"""Hierarchical strain corrections on separate bilinear grids for each grain."""
from __future__ import division

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ImageD11.forward_model import cuda_voxel_strain as voxel
from ImageD11.forward_model import strain_profiles as profiles
from ImageD11.forward_model.strain_radial import RadialProfiles

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def settings(options):
    """Validate opt-in control settings without changing legacy voxel defaults."""
    options = dict(options)
    spacing = np.asarray(options.pop('control_spacing'))
    test_every = options.pop('test_every', None)
    if test_every is not None and (not isinstance(test_every, (int, np.integer)) or test_every < 2):
        raise ValueError('test_every must be an integer >= 2')
    radial = options.pop('radial_iterations', 3)
    damping = options.pop('control_damping', 0.01)
    boundary = options.pop('control_boundary_deg', None)
    if (spacing.ndim != 1 or not spacing.size or spacing.dtype.kind not in 'iu'
            or np.any(spacing < 1) or np.any(spacing[1:] >= spacing[:-1])):
        raise ValueError('control_spacing needs decreasing positive integer spacings in voxels')
    if not isinstance(radial, (int, np.integer)) or radial < 0:
        raise ValueError('radial_iterations must be a nonnegative integer')
    if not np.isfinite(damping) or damping <= 0.:
        raise ValueError('control_damping must be finite and positive')
    if boundary is not None and (not np.isfinite(boundary) or boundary <= 0. or options.get('sigma_deg') is None):
        raise ValueError('control_boundary_deg needs a positive angle, sigma_deg and symmetry')
    cfg = voxel.settings(options)
    cfg.update(control_spacing=tuple(int(x) for x in spacing), radial_iterations=int(radial),
               control_damping=float(damping), control_boundary_deg=boundary, test_every=test_every)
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
    """Anchor to the affine field and smooth its correction along supported edges."""
    active = quality['active']
    factor = quality['regularization_factor']
    a, b, w = edges
    use = active[a] & active[b] & (w > 0.)
    a, b = a[use], b[use]
    anchor = np.full(width, cfg['anchor']/bound**2)
    smooth = np.full(width, cfg['smoothness']/bound**2)
    if width == 9:
        angle = np.radians(cfg['max_rotation_deg'])
        anchor[6:] = cfg['rotation_anchor']/angle**2
        smooth[6:] = cfg['rotation_smoothness']/angle**2
    diagonal = (factor*active)[:, None]*anchor/max(1, int(active.sum()))
    weight = w[use]*np.sqrt(factor[a]*factor[b])/max(1, len(a))
    lap = csr_matrix((np.r_[weight, weight, -weight, -weight], (np.r_[a, b, a, b], np.r_[a, b, b, a])),
                     shape=(len(active), len(active)))

    def apply(x):
        return diagonal*x+lap.dot(x)*smooth

    return apply, diagonal+lap.diagonal()[:, None]*smooth


def _direction(jac, radial, basis, penalty, diag, delta, damping, cfg):
    """Solve the damped normal equations in control space using J and J transpose."""
    model = jac.model
    if radial is None:
        residual = jac.residual
        norm = len(jac.mass)
        blocks = jac.sensitivity()
        forward, transpose = jac.forward, jac.transpose
    else:
        residual = radial.residual(jac.values, linearize=True)
        norm = 1
        blocks = model.blocks(radial.diagonal())

        def forward(x):
            return radial.forward(model.product(x))

        def transpose(y):
            return model.transpose(radial.transpose(y))

    width = delta.shape[1]
    ix = np.arange(width)
    blocks[:, ix, ix] += diag
    reduced = basis.multiply(basis).T.dot(blocks.reshape(len(blocks), -1)).reshape(-1, width, width)
    lm = damping*reduced[:, ix, ix]
    reduced[:, ix, ix] += lm
    rhs = -basis.T.dot(transpose(residual)/norm+penalty(delta))

    def apply(x):
        dx = basis.dot(x)
        return basis.T.dot(transpose(forward(dx))/norm+penalty(dx))+lm*x

    step, count, relative = voxel._pcg(apply, rhs, reduced, cfg)
    increment = basis.dot(step)
    linear = np.sum(step*rhs)
    # Recover the undamped quadratic term even for an inexact PCG solve.
    signal = forward(increment)
    quadratic = np.dot(signal, signal)/norm+np.sum(increment*penalty(increment))
    return increment, linear, quadratic, count, relative


def _loss(data, values, radial):
    """Mean squared normalized profile distance or integrated radial CDF error."""
    if radial is not None:
        diff = radial.residual(values)
        return np.dot(diff, diff)
    q = profiles.normalize(values, data)[0]
    diff = q-data['measured']
    err = np.bincount(data['group'], weights=diff**2)
    err[np.bincount(data['group'], weights=q*q) < 0.5] = 4.
    return err.mean()


def _step(trial, model, radial, basis, penalty, diag, cfg, context, damping):
    """Backtrack within physical limits and adapt damping using actual/predicted gain."""
    field = trial['field']
    weights = trial['occupancy']
    delta = field-trial['base']
    jac = voxel.VoxelJacobian(model, field, weights)
    dx, linear, quadratic, count, relative = _direction(jac, radial, basis, penalty, diag, delta, damping, cfg)
    loss = _loss(model.data, jac.values, radial)
    before = loss+np.sum(delta*penalty(delta))
    info = dict(cg_iterations=count, cg_relative=relative, nr_controls=basis.shape[1],
                damping=damping, train_before=loss, train_after=loss, fixed_shape=True,
                step_scale=0., applied=False, status='no_descent', objective_before=before,
                strain_change_p95=0., strain_change=0., occupancy_change=0.)
    reject = dict(strain=0, rotation=0, projection=0, dty=0, omega=0, detector=0, objective=0)
    info['rejections'] = reject
    active = trial['quality']['active']
    for attempt in range(context['retries']+1):
        alpha = 0.5**attempt
        current = field+alpha*dx
        if not np.max(abs(current[:, :6])) < context['bound']:
            reject['strain'] += 1
            continue
        if current.shape[1] == 9 and np.linalg.norm(current[:, 6:], axis=1).max() >= np.radians(cfg['max_rotation_deg']):
            reject['rotation'] += 1
            continue
        try:
            coords = context['coordinates'](dict(trial, field=current))
        except ValueError:
            reject['projection'] += 1
            continue
        shift = context['shifts'](coords, trial['coords'])
        if not np.all(shift < context['window']):
            for key, limited in zip(('dty', 'omega', 'detector'), shift >= context['window']):
                if limited:
                    reject[key] += 1
            continue
        values = model.evaluate(current, weights)[0]
        loss = _loss(model.data, values, radial)
        correction = current-trial['base']
        after = loss+np.sum(correction*penalty(correction))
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
        if current.shape[1] == 9:
            info['rotation_change_deg'] = np.degrees(np.linalg.norm(alpha*dx[:, 6:], axis=1).max())
        trial.update(field=current, coords=coords)
        if alpha < 1. or ratio < 0.25 or relative > cfg['cg_tol']:
            damping *= 4.
        elif ratio > 0.75:
            damping /= 2.
        return info, np.clip(damping, 1.e-10, 1.e6)
    return info, min(1.e6, damping*10.)


def fit_level(state, base, spacing, cfg, context, log, joint=False):
    """Fit one nested correction with fixed shape, training pixels and assignments.
    Args:
        state: Last accepted solution for this grain.
        base: Affine field used as the regularization reference.
        spacing: Control lattice pitch in DS pixels.
        cfg: Validated control options.
        context: Projection, backend, bounds and logging shared by all levels.
        log: Grain history, updated in place.
        joint: Also solve for a small sample rotation on this grid.
    Returns:
        trial, reason: Candidate and termination reason. The caller validates
            the candidate on reserved profiles before publishing or subdividing.
    """
    trial = dict(state, base=base)
    if joint:
        zeros = np.zeros((len(base), 3))
        trial.update(field=np.column_stack((state['field'], zeros)), base=np.column_stack((base, zeros)))
    data = state['fixed']
    model = profiles.ProfileModel(data, state['basis'], context['backend'], joint=joint)
    try:
        jac = voxel.VoxelJacobian(model, trial['field'], state['occupancy'])
        quality = voxel.local_information(jac.sensitivity(), state['occupancy'], cfg)
        del jac
        if not quality['active'].any():
            return None, 'no_support'
        trial['quality'] = quality
        edges = control_edges(state['grain'], cfg)
        basis = control_basis(state['grain']['indices_zyx'], quality['active'], edges, spacing)
        penalty, diag = _penalty(edges, quality, cfg, context['bound'], model.width)
        phases = [('joint', cfg['orientation_iterations'])] if joint else [('intensity', cfg['iterations'])]
        if not joint and not log['history'] and cfg['radial_iterations']:
            phases.insert(0, ('radial', cfg['radial_iterations']))
        for phase, limit in phases:
            radial = RadialProfiles(data) if phase == 'radial' else None
            if radial is not None and not radial.count:
                log['radial_status'] = 'no_angular_span'
                continue
            damping = cfg['control_damping']
            flat, failed = 0, 0
            reason = 'iteration_limit'
            for step in range(limit):
                info, damping = _step(trial, model, radial, basis, penalty, diag, cfg, context, damping)
                info.update(stage=phase, iteration=len(log['history'])+1, spacing=spacing,
                            nr_active=int(quality['active'].sum()), level_iteration=step+1)
                if radial is None:
                    info['fixed_train'] = info['train_after']
                log['history'].append(info)
                small = (info['step_scale'] == 1. and info['relative_change'] <= cfg['voxel_relative_tol']
                         and info['strain_change_p95'] <= cfg['voxel_strain_tol']
                         and info['cg_relative'] <= cfg['cg_tol'] and info['damping'] <= 1.)
                flat = flat+1 if small else 0
                failed = 0 if info['applied'] else failed+1
                info['plateau_count'] = flat
                if context['verbose']:
                    context['log_step'](state, info)
                if flat >= cfg['voxel_patience']:
                    reason = 'plateau'
                    break
                if failed >= cfg['voxel_patience']:
                    reason = 'stalled'
                    break
            if phase == 'radial':
                log['radial_status'] = reason
                log['radial_rays'] = radial.count
        return trial, reason
    finally:
        model.close()
