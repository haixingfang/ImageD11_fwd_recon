"""Reconstruct grain shapes, then fit strain on fixed voxel orientations and labels."""
from __future__ import division

import logging
import os

import numpy as np
from scipy import ndimage

from ImageD11.forward_model import cuda_forward_strain as strain
from ImageD11.forward_model import cuda_sparse_tomo as tomo
from ImageD11.forward_model import cuda_tomo_refinement as morphology
from ImageD11.forward_model import strain_profiles as profiles
from ImageD11.forward_model import sparse_pixel_merge as merge
from ImageD11.forward_model import cuda_voxel_strain as voxel
from ImageD11.forward_model import strain_controls as controls
from ImageD11.forward_model.tomo_strain_job import run_tomo_strain, read_tomo_strain_result

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def _grain(DS, gid, ids, B0, unit, halo, peaks, geometry, y0, window):
    """Extend the event catalogue into a sample-limited band using nearest grain U."""
    labels = np.asarray(DS['labels'])
    original = labels == gid
    sample = strain._mask_3d(DS['mask'], 'mask')
    if sample.shape != labels.shape or (original & ~sample).any():
        raise ValueError('Check sample mask and indexed voxels for grain {}'.format(gid))
    support = original.copy()
    if halo:
        unindexed = ~np.isfinite(labels) | (labels < 0)
        allowed = sample & (unindexed | np.isin(labels, ids))
        support = ndimage.binary_dilation(original, iterations=halo, mask=allowed)
    nearest = ndimage.distance_transform_edt(~original[0], return_distances=False, return_indices=True)
    yy, xx = nearest[:, support[0]]
    local = np.full(labels.shape[1:], -1, dtype=int)
    local[support[0]] = np.arange(len(xx))
    source = local[yy, xx]
    inside = original[support]
    rotations = np.array(DS['U'], copy=True)
    rotations[support] = rotations[0, yy, xx]
    grain = strain.initialize_grain_strain(dict(U=rotations, voxel_size=DS['voxel_size']),
                                           support, B0, voxel_size_unit=unit)
    xy = grain['positions_mm'][:, :2]
    centre = xy[inside].mean(axis=0)
    radius = np.max(np.linalg.norm(xy[inside] - centre, axis=1))
    basis = np.column_stack((np.ones(len(xy)), (xy-centre)/(radius or 1.)))
    zyx = peaks[:, 1:4].astype(np.int64)
    if (np.any(zyx != peaks[:, 1:4]) or np.any(zyx < 0) or np.any(zyx >= labels.shape)
            or not original[tuple(zyx.T)].all()):
        raise ValueError('Invalid reference voxel indices for grain {}'.format(gid))
    voxel = local[zyx[:, 1], zyx[:, 2]]
    if halo and not inside.all():
        order = np.argsort(voxel)
        a, b = np.searchsorted(voxel[order], np.column_stack((source[~inside], source[~inside]+1))).T
        counts = b-a
        idx = np.arange(counts.sum()) + np.repeat(a-np.cumsum(counts)+counts, counts)
        extra = peaks[order[idx]].copy()
        added = np.repeat(np.flatnonzero(~inside), counts)
        extra[:, 1:4] = grain['indices_zyx'][added]
        peaks = np.vstack((peaks, extra))
        voxel = np.r_[voxel, added]
    events = strain._event_geometry(grain, peaks, geometry, y0)
    geom = profiles.geometry_vector(events)
    packed = np.column_stack((events['ref'], events['rotated'], events['pos'][:, :2],
                              events['side'], events['omega']))
    state = dict(gid=gid, peaks=peaks, ids=voxel.astype(np.int32), events=packed, geom=geom,
                 grain=grain, inside=inside, source=source, basis=basis, centre_mm=centre, radius_mm=radius,
                 occupancy=inside.astype(float), field=np.zeros((len(xy), 6)),
                 history=[], status='pending')
    initial = _coordinates(state)
    if np.any(_shifts(initial[:len(zyx)], peaks[:len(zyx), [8, 9, 18, 19]]) > window):
        raise ValueError('Reference events disagree with B0 or geometry for grain {}'.format(gid))
    state.update(coords=initial, reference_coords=initial, original=state['occupancy'])
    return state


def _coordinates(state):
    return profiles.project(state['events'], state['ids'], profiles.transform(state['field']),
                            state['geom'])[0]


def _shifts(end, start):
    delta = end - start
    delta[:, 1] = (delta[:, 1] + 180.) % 360. - 180.
    return np.array([np.max(abs(delta[:, 0])), np.max(abs(delta[:, 1])),
                     np.max(np.hypot(delta[:, 2], delta[:, 3]))])


def _split(states, stride):
    """Use one Friedel partition across grains and all reassignments."""
    keys = []
    for state in states:
        peaks = state['peaks']
        hkl = peaks[:, 12:15].astype(np.int32)
        if (hkl != peaks[:, 12:15]).any() or (hkl == 0).all(axis=1).any():
            raise ValueError('Expected nonzero integer HKLs')
        hkle, group = np.unique(np.column_stack((hkl, peaks[:, 11] > 0)), axis=0, return_inverse=True)
        state.update(hkle=hkle, group=group.ravel())
        h = hkle[:, :3]
        signs = np.sign(h[np.arange(len(h)), np.argmax(h != 0, axis=1)])
        keys.append(h*signs[:, None])
    pairs, inverse = np.unique(np.vstack(keys), axis=0, return_inverse=True)
    held = (np.arange(len(pairs))+1) % stride == 0
    for state, indices in zip(states, np.split(inverse.ravel(), np.cumsum([len(k) for k in keys])[:-1])):
        state['held'] = held[indices]
    return pairs[held]


def _match(states, sparse, window, unit, assignment, reserved, clean_holdout=False):
    """Return training rows and initially held observations with immutable pixel IDs."""
    dt, dw, radius = window
    offsets = np.cumsum([0]+[len(s['ids']) for s in states])
    columns = {}
    for state in states:
        c = tomo._forward_columns(state['peaks'])
        c.update(zip(('dty', 'omega', 'det_pixel_y', 'det_pixel_z'), state['coords'].T))
        for key, value in c.items():
            columns.setdefault(key, []).append(value)
    columns = dict((k, np.concatenate(v)) for k, v in columns.items())
    held = np.concatenate([s['held'][s['group']] for s in states])
    sigma = states[0].get('match_sigma')
    matches, layout, dty = tomo._prepare_matches(columns, sparse, dt, dw, radius, unit, 200000, sigma)
    rots, starts = layout[2], layout[4]
    dt_um = dty*strain._unit_to_mm(unit)*1000.
    frozen = []
    rows = [[[], []] for s in states]
    conflicts = np.zeros(len(states), dtype=np.int64)
    candidates = np.zeros_like(conflicts)
    for batch in matches:
        pixels, idx, ambiguous = batch[:3]
        if sigma is not None:
            confidence = batch[3]
        if reserved is not None:
            # Never move a measured pixel between training and validation.
            pos = np.searchsorted(reserved, pixels)
            was_held = pos < len(reserved)
            was_held[was_held] = reserved[pos[was_held]] == pixels[was_held]
            keep = was_held == held[idx]
            if sigma is not None:
                confidence = confidence[keep]
            pixels, idx, ambiguous = pixels[keep], idx[keep], ambiguous[keep]
        else:
            frozen.append(pixels[held[idx]])
        owner = np.searchsorted(offsets[1:], idx, side='right')
        training = ~held[idx]
        candidates += np.bincount(owner[training], minlength=len(states))
        conflicts += np.bincount(owner[training & ambiguous], minlength=len(states))
        frame = np.searchsorted(starts, pixels, side='right') - 1
        parts = [dt_um[frame], rots[frame], sparse['cols'][pixels], sparse['rows'][pixels],
                 sparse['intensities'][pixels], idx-offsets[owner]]
        if sigma is not None:
            parts.append(confidence)
        data = np.column_stack(parts)
        if not np.isfinite(data).all() or np.any(data[:, 4] < 0):
            raise ValueError('Check sparse intensities and frame coordinates')
        for i in np.unique(owner):
            mask = owner == i
            if assignment == 'exclusive':
                mask &= ~ambiguous
            for k in range(2):
                use = mask & (held[idx] == k)
                if k and clean_holdout:
                    use &= ~ambiguous
                if use.any():
                    rows[i][k].append(data[use])
    for state, pieces, count, total in zip(states, rows, conflicts, candidates):
        state['ambiguity'] = dict(nr_candidates=int(total), nr_ambiguous=int(count),
                                  nr_excluded=int(count) if assignment == 'exclusive' else 0,
                                  ambiguous_fraction=float(count)/int(total) if total else np.nan)
        state['ambiguous'] = int(count)
        current = np.vstack(pieces[0]) if pieces[0] else np.empty((0, 6))
        state['train'] = current
        state['validation'] = np.vstack(pieces[1]) if pieces[1] else np.empty((0, 6))
    if reserved is None:
        return np.unique(np.concatenate(frozen)) if frozen else np.empty(0, dtype=np.int64)
    return reserved


def _prepare(state, rows, config, window):
    """Sort by reflection, then restrict each observed pixel to a fixed dty range."""
    if not len(rows):
        return None
    group = state['group']
    owners = group[rows[:, 5].astype(np.int64)]
    order = np.argsort(owners)
    labels, starts = np.unique(owners[order], return_index=True)
    coord = state['coords']
    events = np.lexsort((coord[:, 0], group))
    bounds = np.r_[0, np.cumsum(np.bincount(group))]
    indices, limits, samples, counts, keys = [], [], [], [], []
    confidence = []
    level = state.get('merge_level')
    raw_count = 0
    offset = 0
    for label, a, b in zip(labels, starts, np.r_[starts[1:], len(rows)]):
        values = rows[order[a:b], :5]
        if len(values) < 3 or np.ptp(values[:, 4]) == 0.:
            continue
        select = events[bounds[label]:bounds[label+1]]
        raw_count += len(values)
        if level is not None:
            obs, intensity, mass = merge.merge_profile(rows[order[a:b]], state, select, config, level)
            values = np.column_stack((obs, intensity))
            confidence.append(mass)
        dty = coord[select, 0]
        left = np.searchsorted(dty, values[:, 0]-window[0])
        right = np.searchsorted(dty, values[:, 0]+window[0], side='right')
        limits.append(np.column_stack((left, right))+offset)
        samples.append(values)
        if level is None and 'match_sigma' in state:
            confidence.append(rows[order[a:b], 6])
        counts.append(len(values))
        indices.append(select)
        keys.append(state['hkle'][label])
        offset += len(select)
    if not indices:
        return None
    use = np.concatenate(indices)
    sample = np.vstack(samples)
    group = np.repeat(np.arange(len(counts)), counts)
    data = dict(obs=np.ascontiguousarray(sample[:, :-1]), raw=sample[:, -1].copy(), raw_count=raw_count,
                group=group, cuts=np.r_[0, np.cumsum(counts)], hkle=np.asarray(keys),
                limits=np.vstack(limits).astype(np.int32), config=config,
                initial=coord[use], ids=state['ids'][use], events=state['events'][use], geom=state['geom'])
    if confidence:
        weights = np.concatenate(confidence)
        data.update(root=np.sqrt(weights), mass=np.bincount(group, weights=weights))
        data['measured'] = profiles.normalize(data['raw'], data)[0]
    else:
        data['measured'] = strain._normalise(data['raw'], group, np.asarray(counts))
    return data


def _profile_errors(data, values):
    if 'root' in data:
        norm = profiles.normalize(values, data)[0]
    else:
        norm = strain._normalise(values, data['group'], np.diff(data['cuts']))
    error = np.bincount(data['group'], weights=(norm-data['measured'])**2)
    error[np.bincount(data['group'], weights=norm**2) < 0.5] = 4.
    return error


def _distance(data, values):
    return _profile_errors(data, values).mean()


def _normal_equations(moments):
    """Project out each profile's mean and contrast before summing J.T J and J.T r."""
    dim = moments.shape[1]-3
    hessian = np.zeros((dim, dim))
    gradient = np.zeros(dim)
    for gram in moments:
        centred = gram[1:, 1:] - np.outer(gram[1:, 0], gram[0, 1:])/gram[0, 0]
        scale = centred[1, 1]
        if scale <= np.finfo(float).eps*gram[2, 2]:
            continue
        along = centred[2:, 1]/scale
        hessian += centred[2:, 2:]/scale - np.outer(along, along)
        gradient -= (centred[2:, 0] - along*centred[1, 0])/np.sqrt(scale)
    return hessian/len(moments), gradient/len(moments)


def _rays(data):
    """Integrate detector samples and rocking frames in each observed dty/HKL bin."""
    count = len(data['cuts'])-1
    ray, owner, dty = [], [], []
    size = 0
    for i in range(count):
        a, b = data['cuts'][i:i+2]
        positions, inverse = np.unique(data['obs'][a:b, 0], return_inverse=True)
        ray.append(inverse.ravel()+size)
        owner.extend([i]*len(positions))
        dty.append(positions)
        size += len(positions)
    ray = np.concatenate(ray)
    weight = data.get('root', 1.)**2
    return dict(ray=ray, group=np.asarray(owner), dty_um=np.concatenate(dty), weight=weight,
                measured=np.bincount(ray, weights=data['raw']*weight), hkle=data['hkle'])


def _sinogram_loss(rays, values):
    """Use only observed rays. Each reflection has an independent positive scale."""
    weight = rays.get('weight', 1.)
    p = np.bincount(rays['ray'], weights=values*weight)
    m, group = rays['measured'], rays['group']
    a = np.bincount(group, weights=p*p)
    b = np.bincount(group, weights=m*m)
    dot = np.bincount(group, weights=p*m)
    valid = (a > 0) & (b > 0)
    scale = np.ones_like(a)
    scale[valid] = np.sqrt(a[valid])*np.sqrt(b[valid])
    gain = np.zeros_like(a)
    gain[valid] = dot[valid]/a[valid]
    slope = (gain[group]*p-m)/scale[group]
    slope[~valid[group]] = 0.
    return np.mean(1.-dot/scale), weight*slope[rays['ray']]/len(a)


def _shape_step(model, field, occupancy, relaxation):
    rays = model.data.get('rays') or _rays(model.data)
    predicted = model.evaluate(field, occupancy)[0]
    before, residual = _sinogram_loss(rays, predicted)
    grad = model.evaluate(field, occupancy, residual=residual)
    direction = np.clip(occupancy-grad/max(np.max(abs(grad)), 1.e-30), 0., 1.)-occupancy
    for j in range(8):
        candidate = occupancy + relaxation*(0.5**j)*direction
        if np.array_equal(candidate, occupancy):
            break
        values = model.evaluate(field, candidate)[0]
        loss, unused = _sinogram_loss(rays, values)
        if loss < before:
            return candidate, before, loss
    return occupancy, before, before


def _observations(state, config, window):
    """Prepare disjoint training and validation samples for the current geometry."""
    for key, name, reason in (('fixed', 'train', 'insufficient_data'),
                              ('held_data', 'validation', 'no_holdout')):
        data = _prepare(state, state.pop(name), config, window)
        if data is None:
            return reason
        data['rays'] = _rays(data)
        del data['raw']
        state[key] = data
    return 'ok'


def _release(state):
    for key in ('fixed', 'held_data', 'train', 'validation'):
        state.pop(key, None)


def _score(state, data, backend, field, occupancy, shape=False):
    model = profiles.ProfileModel(data, state['basis'], backend)
    try:
        values = model.evaluate(field, occupancy)[0]
        if shape:
            return _sinogram_loss(data['rays'], values)[0]
        return _distance(data, values)
    finally:
        model.close()


def _fit_shape(state, report, context, limit, relaxation, tolerance, relative_tol, patience):
    """Backproject measured translation sinograms at fixed U and zero strain."""
    backend = context['backend']
    data = state['fixed']
    weights = state['original']
    zero = state['field']
    model = profiles.ProfileModel(data, state['basis'], backend)
    flat = 0
    try:
        for iteration in range(1, limit+1):
            candidate, before, after = _shape_step(model, zero, weights, relaxation)
            if iteration == 1:
                report['shape_train_before'] = before
            change = np.max(abs(candidate-weights))
            relative = (before-after)/max(abs(before), np.finfo(float).eps)
            flat = flat+1 if change <= tolerance and relative <= relative_tol else 0
            step = dict(stage='shape', iteration=iteration, sinogram_before=before,
                        sinogram_after=after, occupancy_change=change, relative_change=relative,
                        volume=float(candidate.sum()), applied=change > 0.)
            report['history'].append(step)
            if context['verbose']:
                _log_step(state, step)
            weights = candidate
            if change == 0. or flat >= patience:
                break
    finally:
        model.close()
    held = state['held_data']
    initial = _score(state, held, backend, zero, state['original'], True)
    final = _score(state, held, backend, zero, weights, True)
    status = 'unchanged'
    if after < report['shape_train_before']:
        status = 'ok' if final < initial else 'validation_not_improved'
    report.update(shape_train_after=after, shape_held_before=initial, shape_held_after=final,
                  shape_iteration=iteration, shape_status=status, shape_accepted=status == 'ok')
    if status == 'ok':
        state['occupancy'] = weights


def _freeze_shapes(labels, states):
    """Assign a single owner at occupancy >= 0.5. Exact ties favour the original
    owner, then the lower grain ID. Unprocessed labels are protected.
    """
    labels = np.asarray(labels)
    owners = np.where(np.isfinite(labels), labels, -1).astype(np.int64)
    selected = np.isin(labels, [s['gid'] for s in states])
    allowed = selected | (labels < 0) | ~np.isfinite(labels)
    owners[allowed] = -1
    peak = np.full(labels.shape, np.nan)
    counts = np.zeros(labels.shape, dtype=np.int32)
    for state in sorted(states, key=lambda s: s['gid']):
        idx = tuple(state['grain']['indices_zyx'].T)
        weights = state['occupancy']
        gid = state['gid']
        eligible = allowed[idx] & (weights >= 0.5)
        counts[idx] += eligible
        old = peak[idx]
        win = eligible & (~np.isfinite(old) | (weights > old) | ((weights == old) & (labels[idx] == gid)))
        owners[idx] = np.where(win, gid, owners[idx])
        peak[idx] = np.fmax(old, weights)
    for state in states:
        idx = tuple(state['grain']['indices_zyx'].T)
        state['soft'] = state['occupancy']
        state['inside'] = owners[idx] == state['gid']
        state['occupancy'] = state['inside'].astype(float)
        state['occupancy'].setflags(write=False)
    return owners, peak, counts


def _freeze_events(state):
    """Keep events only for the hard support, preserving global Friedel groups."""
    keep = state['inside'][state['ids']]
    for name in ('ids', 'events', 'coords', 'peaks', 'group'):
        state[name] = state[name][keep]
    state['reference_coords'] = state['coords']
    return bool(len(state['ids']))


def _fit_strain(state, report, cfg, context):
    """Start at zero and retain a finer grid only if both profile scores improve."""
    data, held = state['fixed'], state['held_data']
    backend = context['backend']
    weights = state['occupancy']
    train = _score(state, data, backend, state['field'], weights)
    validation = _score(state, held, backend, state['field'], weights)
    log = report['voxel']
    log.update(train_before=train, held_before=validation, train_after=train, held_after=validation)
    report.update(train_before=train, held_before=validation, train_after=train, held_after=validation,
                  nr_samples=len(data['obs']), nr_reflections=len(data['hkle']),
                  nr_holdout=len(held['hkle']), nr_validation=len(held['obs']))
    extent = np.ptp(state['grain']['indices_zyx'][state['inside'], 1:], axis=0).max()
    levels = cfg['control_spacing']
    for i, spacing in enumerate(levels):
        if i+1 < len(levels) and levels[i+1] >= extent:
            continue
        trial, reason = controls.fit_level(state, spacing, cfg, context, log)
        step = dict(spacing=spacing, stop_reason=reason, accepted=False, iteration=len(log['history']))
        status = reason
        if trial is not None:
            field = trial['field']
            training = _score(state, data, backend, field, weights)
            score = _score(state, held, backend, field, weights)
            step.update(train_after=training, held_after=score)
            status = 'training_not_improved'
            if training < log['train_after']:
                status = 'ok' if score < log['held_after'] else 'validation_not_improved'
            if status == 'ok':
                state.update(field=field, coords=trial['coords'])
                log.update(status='ok', selected_spacing=spacing, best_iteration=step['iteration'],
                           train_after=training, held_after=score)
                report.update(strain_status='ok', strain_accepted=True, status='ok', stage='intensity',
                              train_after=training, held_after=score, best_iteration=step['iteration'],
                              converged=reason in ('plateau', 'converged'))
                report['fitted'] = report.get('fitted', False) | trial['quality']['active']
                step['accepted'] = True
        step['status'] = status
        log['levels'][str(spacing)] = step
        log['stop_reason'] = reason if step['accepted'] else status
        if context['verbose']:
            logging.info('Grain %s intensity grid %s: %s', state['gid'], spacing, step)
        if not step['accepted']:
            if not report['strain_accepted']:
                report.update(status=status, strain_status=status)
                log['status'] = status
            break
    report['stop_reason'] = log['stop_reason']
    _diagnostics(state, report, cfg, backend)


def _diagnostics(state, info, cfg, backend):
    """Measure the published solution at fixed ownership, once after selection."""
    if not info['strain_accepted']:
        return
    field, weights = state['field'], state['occupancy']
    model = profiles.ProfileModel(state['fixed'], state['basis'], backend)
    try:
        jac = voxel.VoxelJacobian(model, field, weights)
        quality = voxel.local_information(jac.sensitivity(), weights, cfg)
        # Report final information separately from which sites participated in the accepted fit.
        info['quality'] = quality
    finally:
        model.close()
    del jac
    held = state['held_data']
    model = profiles.ProfileModel(held, state['basis'], backend)
    try:
        before = _profile_errors(held, model.evaluate(np.zeros_like(field), weights)[0])
        after = _profile_errors(held, model.evaluate(field, weights)[0])
    finally:
        model.close()
    info['validation'] = dict(hkle=held['hkle'], before=before, after=after,
                              improved_fraction=float(np.mean(after < before)),
                              median_gain=float(np.median(before-after)),
                              p95_error=float(np.percentile(after, 95)))


def _log_step(state, info):
    summary = dict((key, value) for key, value in info.items() if key not in ('candidate', 'proposal'))
    logging.info('Grain %s iteration %s: %s', state['gid'], info['iteration'], summary)


def _original_strain(DS, B0, ids):
    """Recover the input sample-frame Biot strain once, before any updates."""
    labels = np.asarray(DS['labels'])
    shape = labels.shape + (3, 3)
    eps = np.full(shape, np.nan)
    if 'eps_sample' in DS:
        if np.shape(DS['eps_sample']) != shape:
            raise ValueError('Expected eps_sample of shape {}'.format(shape))
        eps[:] = DS['eps_sample']
    missing = (labels >= 0) & ~np.isfinite(eps).all(axis=(-2, -1))
    if 'eps_crystal' in DS and missing.any():
        u = DS['U'][missing]
        eps[missing] = np.matmul(np.matmul(u, DS['eps_crystal'][missing]), u.swapaxes(-1, -2))
        missing &= ~np.isfinite(eps).all(axis=(-2, -1))

    # B0 belongs only to the selected phase, including its unselected grains.
    if 'phase_ids' in DS:
        phases = np.asarray(DS['phase_ids'])
        selected = np.unique(phases[np.isin(labels, ids) & (phases >= 0)])
        missing &= np.isin(phases, selected)
    for key in ('UBI', 'UB', 'B'):
        if key not in DS or not missing.any():
            continue
        valid = missing & np.isfinite(DS[key]).all(axis=(-2, -1))
        if key == 'B':
            # U and a bare reference B0 alone contain no measured strain.
            valid &= ~np.isclose(DS['B'], B0, rtol=1.e-7, atol=1.e-12).all(axis=(-2, -1))
            valid &= np.isfinite(DS['U']).all(axis=(-2, -1))
        matrices = np.asarray(DS[key][valid], dtype=float)
        if key == 'B':
            matrices = np.matmul(DS['U'][valid], matrices)
        good = np.linalg.det(matrices) > 0.
        if not good.any():
            continue
        ubi = matrices[good] if key == 'UBI' else np.linalg.inv(matrices[good])
        # Same left stretch as TensorMap.eps_sample, with the supplied reference B0.
        rotation, stretch, _ = np.linalg.svd(np.matmul(ubi.swapaxes(-1, -2), np.asarray(B0).T))
        sites = tuple(np.argwhere(valid)[good].T)
        eps[sites] = np.matmul(rotation * stretch[:, None, :], rotation.swapaxes(-1, -2)) - np.eye(3)
        missing[sites] = False
    return eps


def _shape_map(DS, states, owners, B0):
    """Copy the map, transferring U from the nearest voxel in the winning grain."""
    out = dict(DS)
    labels = np.asarray(DS['labels'])
    changed = owners != np.where(np.isfinite(labels), labels, -1)
    out.update(labels=owners, eps_sample_original=DS['eps_sample'], shape_updated=changed)
    for key in ('B', 'UB', 'UBI'):
        out[key] = np.array(DS[key], dtype=float, copy=True) if key in DS else np.full(labels.shape+(3, 3), np.nan)
    out['eps_sample'] = DS['eps_sample'].copy()
    out['U'] = np.array(DS['U'], dtype=float, copy=True)
    if 'phase_ids' in DS:
        out['phase_ids'] = np.array(DS['phase_ids'], dtype=np.int64, copy=True)
        out['phase_ids'][changed] = -1
    for key in ('B', 'UB', 'UBI', 'U', 'eps_sample'):
        out[key][changed] = np.nan
    for key in ('ipf_x', 'ipf_y', 'ipf_z', 'euler', 'Rod', 'completeness', 'intensity', 'nuniq', 'npks'):
        if key in DS and np.shape(DS[key])[:3] == labels.shape:
            out[key] = DS[key].copy()
            out[key][changed] = 0
    for state in states:
        zyx = state['grain']['indices_zyx']
        added = state['inside'] & ~state['original'].astype(bool)
        if not added.any():
            continue
        target = tuple(zyx[added].T)
        source = tuple(zyx[state['source'][added]].T)
        out['U'][target] = DS['U'][source]
        out['B'][target] = B0
        out['UB'][target] = np.matmul(out['U'][target], B0)
        out['UBI'][target] = np.linalg.inv(out['UB'][target])
        for key in ('ipf_x', 'ipf_y', 'ipf_z', 'euler', 'Rod', 'phase_ids'):
            if key in DS and np.shape(DS[key])[:3] == labels.shape:
                out[key][target] = DS[key][source]
    for key in ('eps_crystal', 'eps_devia', 'eps_hydro', 'sig_sample', 'sig_crystal', 'sig_mises', 'unitcell', 'mt'):
        out.pop(key, None)
    out['strain_updated'] = np.zeros(labels.shape, dtype=bool)
    out['orientation_updated'] = np.zeros(labels.shape, dtype=bool)
    out['rotation_rad'] = np.zeros(labels.shape+(3,), dtype=float)
    out['strain_active'] = np.zeros(labels.shape, dtype=bool)
    for key in ('min_information', 'condition', 'regularization_factor'):
        out['strain_'+key] = np.full(labels.shape, np.nan)
    return out


def _publish(out, state, report):
    """Write only supported sites of an accepted solution on the frozen map."""
    inside = state['inside']
    grain = state['grain']
    mask = tuple(grain['indices_zyx'][inside].T)
    for key, values in report['quality'].items():
        out['strain_'+key][mask] = values[inside]
    active = inside & report['fitted']
    selected = tuple(grain['indices_zyx'][active].T)
    field = state['field']
    ub = np.matmul(profiles.transform(field), grain['UB'])
    out['eps_sample'][selected] = profiles.tensors(field[active])
    out['strain_updated'][selected] = True
    out['UB'][selected] = ub[active]
    out['UBI'][selected] = np.linalg.inv(ub[active])
    out['B'][selected] = np.einsum('nji,njk->nik', grain['U'][active], ub[active])
    report.update(UB=ub, strain=field)


def _save_tmap(filename, result, phase_str, cell, B0, iteration, stage, keep_iterations):
    """Publish a complete TensorMap only after the HDF5 file has closed."""
    import h5py
    import shutil
    import tempfile
    from ImageD11.sinograms.tensor_map import TensorMap

    ds = result['DS']
    labels = ds['labels']
    # Cached cell metrics, strain and stress from an input TensorMap can be stale.
    keys = ('labels', 'mask', 'phase_ids', 'U', 'B', 'UB', 'UBI', 'eps_sample',
            'eps_sample_original', 'strain_updated',
            'orientation_updated', 'rotation_rad', 'strain_active', 'strain_condition',
            'strain_min_information', 'strain_regularization_factor',
            'ipf_x', 'ipf_y', 'ipf_z', 'euler', 'Rod', 'completeness', 'intensity', 'nuniq', 'npks')
    maps = dict((k, ds[k]) for k in keys if k in ds and np.shape(ds[k])[:3] == labels.shape)
    maps['mask'] = strain._mask_3d(ds['mask'], 'mask')
    if 'phase_ids' not in maps:
        maps['phase_ids'] = np.where(labels >= 0, 0, -1).astype(np.int32)
    for key in ('occupancy', 'tomo_labels', 'overlap_count'):
        maps[key] = result[key]
    final = stage == 'final'
    maps['shape_updated'] = ds['shape_updated']

    # DS inputs can lack UB and UBI on unselected or unrefined grains.
    missing = (labels >= 0) & ~np.isfinite(maps['UB']).all(axis=(-1, -2))
    if missing.any():
        maps['UB'] = maps['UB'].copy()
        maps['UB'][missing] = np.matmul(ds['U'][missing], ds['B'][missing])
    missing = (labels >= 0) & ~np.isfinite(maps['UBI']).all(axis=(-1, -2))
    if missing.any():
        ub = maps['UB'][missing]
        valid = np.isfinite(ub).all(axis=(-1, -2)) & (np.linalg.det(ub) != 0.)
        maps['UBI'] = maps['UBI'].copy()
        maps['UBI'][tuple(np.argwhere(missing)[valid].T)] = np.linalg.inv(ub[valid])

    selected = np.isin(labels, list(result['grains']))
    phases = {}
    if cell is not None:
        for pid in np.unique(maps['phase_ids'][selected]):
            if pid >= 0:
                phases[int(pid)] = cell
    unit = ds.get('voxel_size_unit', 'um')
    if isinstance(unit, bytes):
        unit = unit.decode('ascii')
    steps = np.broadcast_to(np.asarray(ds['voxel_size']).ravel(), (3,))*strain._unit_to_mm(unit)*1000.
    tmap = TensorMap(maps=maps, phases=phases, steps=steps)
    directory = os.path.dirname(os.path.abspath(filename))
    with tempfile.NamedTemporaryFile(dir=directory, prefix='.tmap_', suffix='.h5', delete=False) as f:
        temp = f.name
    try:
        tmap.to_h5(temp)
        with h5py.File(temp, 'r+') as h:
            h['TensorMap'].attrs.update(iteration=iteration, stage=stage, validated=final,
                                        phase_str=phase_str, B0=B0)
        replace = getattr(os, 'replace', os.rename)
        if keep_iterations and not final:
            stem, ext = os.path.splitext(filename)
            archive = '{}_iter{:04d}{}'.format(stem, iteration, ext)
            # Publish the numbered file first. Link on the same filesystem to
            # avoid a second full-map copy while this is the latest iteration.
            replace(temp, archive)
            try:
                os.link(archive, temp)
            except (AttributeError, OSError):
                shutil.copyfile(archive, temp)
        replace(temp, filename)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    logging.info('Saved %s TensorMap at iteration %d to %s', stage, iteration, filename)


def _settings(options):
    """Validate both local and staged calls before loading sparse pixels."""
    if not options['voxel_refinement'] or options['subgrain_size'] is not None or options['merge_options'] is not None:
        raise ValueError('Use the two-step raw-pixel workflow. Remove subgrain_size, merge_options and voxel_refinement=False.')
    cfg = dict(options['voxel_options'] or {})
    if cfg.get('refine_orientation') is False:
        cfg.pop('refine_orientation')
    cfg.setdefault('iterations', options['max_inner'])
    cfg.setdefault('anchor', options['gradient_penalty'])
    cfg.setdefault('voxel_strain_tol', options['plateau_strain_tol'])
    cfg.setdefault('voxel_relative_tol', options['relative_tol'])
    cfg.setdefault('voxel_patience', options['patience'])
    if options['max_condition'] is not None:
        cfg.setdefault('local_condition', options['max_condition'])
    return controls.settings(cfg)


def refine_grainmap_strain(dset_file, phase_str, DS, sparse_cuda_dict, y0, sigma, window, max_strain,
                           grain_ids=None, dsmax=None, SF_normalized=None, B0=None,
                           sparse_dty_unit='um', frame_width=None, assignment='nearest',
                           holdout_every=4, max_outer=20, max_inner=8, halo=1, relaxation=0.25,
                           gradient_penalty=0.001, subgrain_size=None, subgrain_penalty=0.01,
                           strain_tol=1.e-6, occupancy_tol=0.01, max_condition=None,
                           backend='cuda', fwd_peaks=None, geometry=None, verbose=1,
                           max_backtracks=8, relative_tol=1.e-4, plateau_strain_tol=5.e-5,
                           patience=2, clean_holdout=False, tmap_file=None, keep_iterations=True,
                           voxel_refinement=True, voxel_options=None, merge_options=None):
    """Refine morphology by tomography, then fit strain at fixed shape and U.

    Args:
        dset_file, phase_str: ImageD11 dataset and single indexed phase.
        DS: Single slice [1, ny, nx] with labels, U, B, voxel_size and sample mask.
        sparse_cuda_dict: Measured sparse frames, including actual rotation angles.
        y0, sparse_dty_unit: Axis translation and motor units ('um' or 'mm').
        sigma: Beam um, rocking deg, fc and sc pixel standard deviations.
        window: dty um, omega deg half-widths and detector radius in pixels.
        max_strain: Positive absolute local tensor component limit, dimensionless.
        grain_ids: Competing labels. Defaults to all indexed labels in this phase.
        dsmax, SF_normalized: Reference CUDA projection options.
        B0: Stress-free reciprocal basis in inverse Angstrom without 2 pi.
        frame_width: Exposure in degrees. The default is abs(ds.ostep).
        assignment: 'nearest', 'exclusive' or 'confidence'. The last ranks in
            dty, omega, fc and sc sigma units and weights the winning assignment
            by its likelihood relative to the nearest competing reflection.
        holdout_every: Reserve every nth Friedel pair globally before any update.
        max_outer, relaxation, occupancy_tol: Shape iterations, step and change tolerance.
        halo: Search band in voxels inside the physical sample mask.
        max_inner, max_backtracks: Intensity steps per grid and step reductions.
        gradient_penalty: Default strain magnitude penalty scaled by max_strain.
        strain_tol: Absolute step threshold for direct strain convergence.
        relative_tol, plateau_strain_tol, patience: Relative improvement and P95
            strain limits for consecutive small updates.
        max_condition: Upper bound for the local strain condition estimate.
        backend: 'cuda' or 'cpu'. The CPU path needs supplied fwd_peaks.
        fwd_peaks, geometry: Zero-strain N x 25 events and detector parameters.
        verbose: Log shape steps, intensity updates and per-grain decisions.
        clean_holdout: Exclude ambiguous validation pixels.
        tmap_file, keep_iterations: Optional TensorMap path and numbered checkpoints.
        voxel_options: Settings for the direct solver. control_spacing defaults to
            (16, 8, 4, 2). Supply sigma_deg and symmetry for angular edge weights.
        voxel_refinement: Must be True. Disabled and merged starts are retired.
        subgrain_size, subgrain_penalty, merge_options: Legacy call slots only.
    Returns:
        dict: DS and tomo_labels share hard ownership at occupancy >= 0.5.
            occupancy stores maximum soft scores. overlap_count counts candidates.
            Per-grain history records shape iterations and voxel.history records
            direct intensity updates. strain_updated identifies published strain.
    """
    sig = strain._positive_vector(sigma, 4, 'sigma')
    window = strain._positive_vector(window, 3, 'window')
    for name, value, minimum in (('max_outer', max_outer, 1), ('max_inner', max_inner, 1),
                                 ('max_backtracks', max_backtracks, 0), ('patience', patience, 1),
                                 ('halo', halo, 0), ('holdout_every', holdout_every, 2),
                                 ('subgrain_size', 2 if subgrain_size is None else subgrain_size, 2)):
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError('{} must be an integer >= {}'.format(name, minimum))
    if not 0 < max_strain < 1./3. or not 0 < relaxation <= 1. or window[1] > 180.:
        raise ValueError('Check max_strain, relaxation and omega window')
    if not np.isfinite([y0, strain_tol, occupancy_tol, relative_tol, plateau_strain_tol,
                        gradient_penalty, subgrain_penalty]).all():
        raise ValueError('Nonfinite geometry or optimization setting')
    if (min(strain_tol, occupancy_tol, subgrain_penalty) <= 0
            or min(relative_tol, plateau_strain_tol, gradient_penalty) < 0):
        raise ValueError('Check stopping thresholds and regularization')
    if max_condition is not None and not max_condition >= 1:
        raise ValueError('max_condition must be >= 1')
    cfg = _settings(dict(voxel_refinement=voxel_refinement, voxel_options=voxel_options,
                         subgrain_size=subgrain_size, merge_options=merge_options, max_inner=max_inner,
                         gradient_penalty=gradient_penalty, plateau_strain_tol=plateau_strain_tol,
                         relative_tol=relative_tol, patience=patience, max_condition=max_condition))
    if assignment not in ('nearest', 'exclusive', 'confidence') or backend not in ('cpu', 'cuda'):
        raise ValueError('Check assignment and backend')
    if backend == 'cpu' and fwd_peaks is None:
        raise ValueError("backend='cpu' needs reference fwd_peaks")
    if 'mask' not in DS:
        raise ValueError("Supply the physical sample mask in DS['mask'] for shape refinement")
    ids = sorted(morphology.get_grain_properties(DS, grain_ids=grain_ids))
    unit = DS.get('voxel_size_unit', 'um')
    if isinstance(unit, bytes):
        unit = unit.decode('ascii')
    y0_um = y0*strain._unit_to_mm(sparse_dty_unit)*1000.
    cell = None
    if B0 is None or geometry is None or frame_width is None:
        from ImageD11.sinograms import dataset
        ds = dataset.load(dset_file)
        if B0 is None or tmap_file is not None:
            cell = ds.get_phases_from_disk().unitcells[phase_str]
        if B0 is None:
            B0 = cell.B
        if geometry is None:
            from ImageD11 import parameters
            from ImageD11.forward_model import pars_conversion
            geometry = pars_conversion.convert_ImageD11pars2p(parameters.read_par_file(ds.parfile))
        if frame_width is None:
            frame_width = abs(ds.ostep)
    if tmap_file is not None:
        tmap_file = os.path.abspath(tmap_file)
        if dset_file is not None and tmap_file == os.path.abspath(dset_file):
            raise ValueError('TensorMap and input dataset paths must differ')
        if not os.path.isdir(os.path.dirname(tmap_file)):
            raise IOError('Missing TensorMap output directory for {}'.format(tmap_file))
        if cell is not None and not np.allclose(cell.B, B0):
            from ImageD11 import indexing, unitcell
            params = indexing.ubitocellpars(np.linalg.inv(B0))
            cell = unitcell.unitcell(params, cell.symmetry, name=phase_str)
    if not 0 <= frame_width <= 180:
        raise ValueError('frame_width must be in [0, 180] degrees')
    config = np.r_[sig, window[1:], float(frame_width)]
    DS = dict(DS, eps_sample=_original_strain(DS, B0, ids))
    if fwd_peaks is None:
        reference = dict(DS, B=np.array(DS['B'], dtype=float, copy=True))
        reference['B'][np.isin(DS['labels'], ids)] = B0
        fwd_peaks = tomo.fwd_peaks_for_grain_ids(
            dset_file, phase_str, ids, DS=reference, dsmax=dsmax, SF_normalized=SF_normalized,
            y0=y0_um/(1000.*strain._unit_to_mm(unit)), is_um_by_default=unit == 'um', verbose=verbose)[0]
    peaks = np.asarray(fwd_peaks)
    if peaks.ndim != 2 or peaks.shape[1] != 25:
        raise ValueError('Supply an N x 25 zero-strain forward table')
    states, results = [], {}
    projected = np.intersect1d(ids, np.unique(peaks[:, 0]))
    for gid in ids:
        rows = peaks[peaks[:, 0] == gid]
        if not len(rows):
            results[gid] = dict(status='no_events', strain_status='no_events', shape_status='no_events',
                                strain_accepted=False, shape_accepted=False, history=[], converged=False,
                                stop_reason='no_events')
            continue
        states.append(_grain(DS, gid, projected, B0, unit, halo, rows, geometry, y0_um, window))
    for state in states:
        if assignment == 'confidence':
            state['match_sigma'] = sig
        results[state['gid']] = dict(status='pending', shape_status='pending', strain_status='pending',
                                     strain_accepted=False, shape_accepted=False, history=[], converged=False,
                                     indices_zyx=state['grain']['indices_zyx'], U=state['grain']['U'],
                                     voxel=dict(method='intensity', history=[], levels={}, status='pending'))
    pairs = _split(states, holdout_every) if states else np.empty((0, 3), dtype=int)
    context = dict(window=window, bound=max_strain, backend=backend, retries=max_backtracks,
                   verbose=verbose, coordinates=_coordinates, shifts=_shifts, log_step=_log_step,
                   strain_tol=strain_tol)
    if verbose:
        logging.info('Step 1: reconstructing grain shapes with fixed U and zero strain')
    if states:
        reserved = _match(states, sparse_cuda_dict, window, sparse_dty_unit, assignment, None, clean_holdout)
    for state in states:
        report = results[state['gid']]
        report['initial_ambiguity'] = state['ambiguity']
        status = _observations(state, config, window)
        if status == 'ok':
            _fit_shape(state, report, context, max_outer, relaxation, occupancy_tol, relative_tol, patience)
        else:
            report['shape_status'] = status
        _release(state)

    owners, maximum, counts = _freeze_shapes(DS['labels'], states)
    out = _shape_map(DS, states, owners, B0)
    history = []
    result = dict(DS=out, grains=results, occupancy=maximum, overlap_count=counts,
                  history=history, tomo_labels=owners, held_hkls=pairs)

    def checkpoint(stage):
        history.append(dict(iteration=len(history)+1, stage=stage, overlap=int((counts > 1).sum()),
                            volume=int((owners >= 0).sum()), nr_updated=int(out['strain_updated'].sum())))
        if tmap_file is not None:
            _save_tmap(tmap_file, result, phase_str, cell, B0, len(history), stage, keep_iterations)

    active = []
    for state in states:
        report = results[state['gid']]
        report.update(occupancy=state['occupancy'], soft_occupancy=state['soft'],
                      volume=int(state['inside'].sum()), shape_changed=not np.array_equal(state['inside'], state['original']))
        if _freeze_events(state):
            active.append(state)
        else:
            report.update(status='no_support', strain_status='no_support', stop_reason='no_support')
            report['voxel'].update(status='no_support', stop_reason='no_support')
    checkpoint('shape')
    if verbose:
        logging.info('Step 2: direct intensity refinement on %s frozen grains, %s reassigned voxels',
                     len(active), out['shape_updated'].sum())
    if active:
        _match(active, sparse_cuda_dict, window, sparse_dty_unit, assignment, reserved, clean_holdout)
    for state in active:
        report = results[state['gid']]
        status = _observations(state, config, window)
        if status == 'ok':
            _fit_strain(state, report, cfg, context)
            if report['strain_accepted']:
                _publish(out, state, report)
        else:
            report.update(status=status, strain_status=status, stop_reason=status)
            report['voxel'].update(status=status, stop_reason=status)
        _release(state)
        if verbose:
            logging.info('Grain %s: %d voxels, shape %s, strain %s, stop %s', state['gid'],
                         report['volume'], report['shape_status'], report['strain_status'], report['stop_reason'])
        if tmap_file is not None and state is not active[-1]:
            checkpoint('intensity')
    checkpoint('final')
    return result
