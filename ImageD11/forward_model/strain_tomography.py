"""Weighted directional strain tomography with fixed voxel orientations and shape."""
from __future__ import division

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, lsmr

from ImageD11.forward_model import strain_controls as controls
from ImageD11.forward_model import cuda_voxel_strain as voxel
from ImageD11.forward_model.strain_sinogram import build_strain_sinogram

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def settings(options):
    """Separate the opt-in linear stage from the existing control-grid options."""
    opts = dict(options)
    request = opts.pop('tomography')
    defaults = dict(pixel_sigma=None, maxiter=100, tol=1.e-6, final_intensity=False)
    if not isinstance(request, dict) or set(request).difference(defaults):
        raise ValueError('tomography needs a dict with options from {}'.format(sorted(defaults)))
    defaults.update(request)
    if not isinstance(defaults['maxiter'], (int, np.integer)) or defaults['maxiter'] < 1:
        raise ValueError('Invalid tomography maxiter')
    sigma = defaults['pixel_sigma']
    if sigma is not None and (not np.isfinite(sigma) or sigma <= 0.):
        raise ValueError('pixel_sigma must be positive')
    if not 0. < defaults['tol'] < 1. or not isinstance(defaults['final_intensity'], (bool, np.bool_)):
        raise ValueError('Check tomography tolerance and final_intensity')
    if opts.get('refine_orientation') and not defaults['final_intensity']:
        raise ValueError('Joint refinement requires a final_intensity plateau')
    if opts.get('radial_iterations', 0) != 0:
        raise ValueError('Tomography replaces the radial initializer. Set radial_iterations=0.')
    opts['radial_iterations'] = 0
    opts.setdefault('test_every', 2)
    if opts['test_every'] is None:
        raise ValueError('Supply test_every >= 2 for directional tomography')
    opts.setdefault('control_spacing', (16, 8, 4, 2))
    cfg = controls.settings(opts)
    cfg['tomography'] = defaults
    return cfg


@njit
def _sample(field, ids, terms):
    y = np.zeros(len(ids))
    for j in range(len(ids)):
        for k in range(6):
            y[j] += terms[j, k]*field[ids[j], k]
    return y


@njit
def _scatter(y, ids, terms, size):
    field = np.zeros((size, 6))
    for j in range(len(ids)):
        for k in range(6):
            field[ids[j], k] += terms[j, k]*y[j]
    return field


@njit
def _information(weight, ids, terms, size):
    blocks = np.zeros((size, 6, 6))
    for j in range(len(ids)):
        for k in range(6):
            for l in range(6):
                blocks[ids[j], k, l] += weight[j]*terms[j, k]*terms[j, l]
    return blocks


def build_strain_projector(projection):
    """Build the directional mean operator for valid rays.
    Args:
        projection: Cached ray-to-event matrix, event voxel IDs, sample-frame
            unit directions and number of voxels from build_strain_sinogram.
    Returns:
        operator: Maps flattened voxel strains (xx, yy, zz, xy, xz, yz)
            to strain increments. Its transpose scatters back to voxels.
    """
    matrix, ids, size = projection['matrix'], projection['ids'], projection['size']
    x, y, z = projection['directions'].T
    if (len(ids) != matrix.shape[1] or len(x) != len(ids) or np.any(ids < 0)
            or np.any(ids >= size) or not np.allclose(x*x+y*y+z*z, 1.)):
        raise ValueError('Check voxel IDs and unit directions')
    terms = np.column_stack((x*x, y*y, z*z, 2.*x*y, 2.*x*z, 2.*y*z))

    def forward(field):
        return matrix.dot(_sample(field.reshape(size, 6), ids, terms))

    def transpose(residual):
        return _scatter(matrix.T.dot(residual.ravel()), ids, terms, size).ravel()

    op = LinearOperator((matrix.shape[0], size*6), matvec=forward, rmatvec=transpose, dtype=float)
    op.terms = terms
    return op


def _prior(edges, quality, cfg):
    """Square root of the control-grid anchor and within-grain gradient penalty."""
    active, factor = quality['active'], quality['regularization_factor']
    a, b, weight = edges
    keep = active[a] & active[b] & (weight > 0.)
    a, b = a[keep], b[keep]
    ids = np.flatnonzero(active)
    anchor = np.sqrt(factor[ids]*cfg['anchor']/len(ids))
    edge = np.sqrt(weight[keep]*np.sqrt(factor[a]*factor[b])*cfg['smoothness']/max(1, len(a)))
    rows = len(ids)+np.arange(len(a))
    return csr_matrix((np.r_[anchor, edge, -edge], (np.r_[np.arange(len(ids)), rows, rows],
                       np.r_[ids, a, b])), shape=(len(ids)+len(a), len(active)))


def solve_strain_tomography(projector, basis, prior, precision, measured, delta, options):
    """Solve for an additional correction on one spatial control grid.
    Args:
        projector: Directional mean operator with voxel-wise scattering directions.
        basis, prior: Sparse interpolation and regularization operators.
        precision: Inverse standard errors normalized to unit L2 norm.
        measured: Signed directional strain relative to the affine prediction.
        delta: Accepted voxel correction relative to affine, shape (N, 6).
        options: Validated tomography solver settings.
    Returns:
        increment, report: Voxel correction and scalar LSMR diagnostics.
    """
    m = len(measured)
    n = basis.shape[1]*6

    def forward(x):
        field = basis.dot(x.reshape(-1, 6))
        return np.r_[precision*projector.matvec(field.ravel()), prior.dot(field).ravel()]

    def transpose(y):
        y = y.ravel()
        field = projector.rmatvec(precision*y[:m]).reshape(-1, 6)
        field += prior.T.dot(y[m:].reshape(-1, 6))
        return basis.T.dot(field).ravel()

    rhs = np.r_[precision*(measured-projector.matvec(delta.ravel())), -prior.dot(delta).ravel()]
    operator = LinearOperator((len(rhs), n), matvec=forward, rmatvec=transpose, dtype=float)
    result = lsmr(operator, rhs, atol=options['tol'], btol=options['tol'], maxiter=options['maxiter'])
    signal = forward(result[0])
    report = dict(lsmr_stop=int(result[1]), lsmr_iterations=int(result[2]), condition=result[6],
                  nr_controls=n//6, objective_before=np.dot(rhs, rhs),
                  linear=np.dot(rhs, signal), quadratic=np.dot(signal, signal))
    return basis.dot(result[0].reshape(-1, 6)), report


def validate_strain_tomography(state, dx, report, context):
    """Choose a step on training data alone. Validation sees one candidate."""
    baseline = report['train_before']
    for attempt in range(context['retries']+1):
        alpha = 0.5**attempt
        change = alpha*dx
        field = state['field']+change
        gain = 2.*alpha*report['linear']-alpha**2*report['quadratic']
        if not gain > 0. or not np.max(abs(field)) < context['bound']:
            continue
        try:
            coords = context['coordinates'](dict(state, field=field))
        except ValueError:
            continue
        shift = context['shifts'](coords, state['coords'])
        if np.all(shift < context['window']):
            score = context['scores'](state, state['fixed'], context['backend'], field, state['occupancy'])[0]
            if not score < baseline:
                report['training_rejected'] = True
                continue
            report.update(step_scale=alpha, strain_change=np.max(abs(change)), max_shift=shift,
                          objective_after=report['objective_before']-gain)
            return dict(state, field=field, coords=coords, linear_train_score=score)
    return None


def fit_grain(state, info, cfg, context, validate):
    """Cache one grain's measured rays across levels, then release the projector.
    Args:
        state, info: Current grain and mutable output report.
        cfg, context: Control settings and existing geometry/backend callbacks.
        validate: Apply the same raw training and Friedel gates as control grids.
    Returns:
        None. Only validated candidates update state and info.
    """
    log = info['voxel']
    options = cfg['tomography']
    base = state['field']
    fit, projection = build_strain_sinogram(state['fixed'], base, state['occupancy'], options['pixel_sigma'])
    log['sinogram'] = fit
    valid = fit['valid']
    log.update(nr_rays=len(valid), nr_resolved=int(valid.sum()))
    if not valid.any():
        log.update(status='no_resolved_rays', stop_reason='no_resolved_rays')
        return
    precision = 1./fit['sigma_strain'][valid]
    precision /= np.linalg.norm(precision)
    projector = build_strain_projector(projection)
    matrix = projection['matrix']
    weight = matrix.multiply(matrix).T.dot(precision**2)
    blocks = _information(weight, projection['ids'], projector.terms, len(base))
    quality = voxel.local_information(blocks, state['occupancy'], cfg)
    active = quality['active']
    log['nr_supported'] = int(active.sum())
    if not active.any():
        log.update(status='no_support', stop_reason='no_support')
        return
    edges = controls.control_edges(state['grain'], cfg)
    prior = _prior(edges, quality, cfg)
    indices = state['grain']['indices_zyx']
    levels = cfg['control_spacing']
    extent = np.ptp(indices[:, 1:], axis=0).max()
    for i, spacing in enumerate(levels):
        if i+1 < len(levels) and levels[i+1] >= extent:
            continue
        basis = controls.control_basis(indices, active, edges, spacing)
        dx, step = solve_strain_tomography(projector, basis, prior, precision, fit['strain'][valid],
                                           state['field']-base, options)
        step['train_before'] = log['train_after']
        converged = step['lsmr_stop'] in (0, 1, 2, 4, 5)
        trial = validate_strain_tomography(state, dx, step, context) if converged else None
        reason = 'converged' if trial is not None else 'no_descent'
        if trial is None and step.get('training_rejected'):
            reason = 'training_not_improved'
        if not converged:
            reason = 'iteration_limit' if step['lsmr_stop'] == 7 else 'ill_conditioned'
        step.update(stage='tomography', spacing=spacing, iteration=len(log['history'])+1,
                    stop_reason=reason, accepted=False, fixed_shape=True, occupancy_change=0.)
        validate(state, trial, info, step, context['window'], context['backend'], False)
        log['history'].append(step)
        log['levels'][str(spacing)] = step
        log['stop_reason'] = reason if step['accepted'] else step['status']
        if context['verbose']:
            context['log_step'](state, step)
        if not step['accepted']:
            if log['status'] != 'ok':
                log['status'] = step['status']
            break
        info.update(stage='tomography', stop_reason='tomography_validated')
    if log['status'] != 'ok':
        return
    del projection, matrix, projector
    for joint in (False, True):
        if not options['final_intensity'] or (joint and not cfg['refine_orientation']):
            continue
        spacing = log['selected_spacing']
        if joint and (spacing != levels[-1] or log['stop_reason'] != 'plateau' or not log['intensity']['accepted']):
            break
        trial, reason = controls.fit_level(state, base, spacing, cfg, context, log, joint)
        step = dict(spacing=spacing, stop_reason=reason, accepted=False, iteration=len(log['history']))
        if joint:
            info['orientation'] = step
            step.update(strain_train=log['train_after'], strain_held=log['held_after'])
        else:
            log['intensity'] = step
            log['stop_reason'] = reason
        validate(state, trial, info, step, context['window'], context['backend'], joint)
