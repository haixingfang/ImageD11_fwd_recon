"""Alternate sparse diffraction tomography and in-plane strain-field refinement."""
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
from ImageD11.forward_model import strain_tomography as tomography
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
                 grain=grain, inside=inside, basis=basis, centre_mm=centre, radius_mm=radius,
                 occupancy=inside.astype(float), field=np.zeros((len(xy), 6)),
                 coefficients=np.zeros((3, 6)), history=[], status='pending')
    initial = _coordinates(state)
    if np.any(_shifts(initial[:len(zyx)], peaks[:len(zyx), [8, 9, 18, 19]]) > window):
        raise ValueError('Reference events disagree with B0 or geometry for grain {}'.format(gid))
    state['coords'] = initial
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
        if 'test_every' in state:
            test = held & (np.cumsum(held) % state['test_every'] == 0)
            state['test_groups'] = test[indices]
    return pairs[held]


def _match(states, sparse, window, unit, assignment, reserved, clean_holdout=False, reopen=True):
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
    adaptive = 'reopen_fraction' in states[0]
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
            # A validation pixel cannot later train a different reflection or grain.
            pos = np.searchsorted(reserved, pixels)
            keep = (pos == len(reserved))
            keep[~keep] = reserved[pos[~keep]] != pixels[~keep]
            keep &= ~held[idx]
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
        if adaptive:
            parts.append(pixels)
        data = np.column_stack(parts)
        if not np.isfinite(data).all() or np.any(data[:, 4] < 0):
            raise ValueError('Check sparse intensities and frame coordinates')
        for i in np.unique(owner):
            mask = owner == i
            if assignment == 'exclusive':
                mask &= ~ambiguous
            for k in range(2 if reserved is None else 1):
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
        if reopen and (state.get('stable') or state.get('voxel_ready')):
            if adaptive:
                fraction = voxel.ownership_change(state, current)
                state['ownership_change'] = fraction
                if fraction <= state['reopen_fraction']:
                    continue
                state.update(voxel_ready=False, last_reopened=len(state['history']))
            elif np.array_equal(current, state['train']):
                continue
            state.update(stable=False, plateau=0, stop_reason=None)
        state['train'] = current
        if reserved is None:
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
    initial = _distance(model.data, predicted)
    for j in range(8):
        candidate = occupancy + relaxation*(0.5**j)*direction
        if np.array_equal(candidate, occupancy):
            break
        values = model.evaluate(field, candidate)[0]
        loss, unused = _sinogram_loss(rays, values)
        if loss < before and _distance(model.data, values) <= initial:
            return candidate, before, loss
    return occupancy, before, before


def _solve(model, base, weights, coeff, penalty, bound, iterations, tolerance, condition_limit):
    """Damped Gauss-Newton step in dimensionless strain, with local bounds."""
    basis = model.basis
    c = coeff.copy()
    field = base + np.dot(basis, c)
    damping = 1.e-3
    info = dict(iterations=0, steps=0, status='iteration_limit')
    for iteration in range(iterations):
        values, moments = model.evaluate(field, weights, derivative=True)
        error = _distance(model.data, values)
        h, g = _normal_equations(moments)
        eig = np.linalg.eigvalsh(h)
        rank = int(np.sum(eig > max(0., eig[-1])*np.finfo(float).eps*len(eig)))
        condition = np.sqrt(eig[-1]/eig[0]) if rank == len(eig) else np.inf
        info.update(rank=rank, condition=condition, iterations=iteration+1)
        if iteration == 0:
            info.update(train_before=error, train_after=error)
        if rank < len(eig) or (condition_limit is not None and condition > condition_limit):
            info['status'] = 'poor_conditioning'
            break
        h += penalty
        g += np.dot(penalty, c.ravel())
        objective = error + np.dot(c.ravel(), np.dot(penalty, c.ravel()))
        diagonal = np.maximum(np.diag(h), np.max(np.diag(h))*1.e-10)
        for trial in range(8):
            step = -np.linalg.solve(h + np.diag(damping*diagonal), g).reshape(c.shape)
            change = np.dot(basis, step)
            if trial == 0 and np.max(abs(change)) < tolerance and damping <= 1.:
                info['status'] = 'converged'
                break
            candidate = field + change
            if np.max(abs(candidate)) < bound:
                try:
                    proposed = model.evaluate(candidate, weights)[0]
                except ValueError:
                    damping *= 10.
                    continue
                after = _distance(model.data, proposed)
                new = c + step
                score = after + np.dot(new.ravel(), np.dot(penalty, new.ravel()))
                if score < objective and after <= error:
                    field, c = candidate, new
                    damping = max(1.e-10, damping/3.)
                    info.update(steps=info['steps']+1, train_after=after)
                    break
            damping *= 10.
        else:
            info['status'] = 'no_descent'
        if info['status'] != 'iteration_limit':
            break
    return field, c, info


def _subgrains(state, size, strength, bound):
    """Group neighbouring voxels into coarse tiles and penalize adjacent offsets."""
    yx = state['grain']['indices_zyx'][:, 1:]
    supported = state['occupancy'] >= 0.5
    if not supported.any():
        return None
    # A wider search halo must not move the subdivision of the recovered grain.
    cells = (yx-yx[supported].min(axis=0))//size
    unused, labels = np.unique(cells, axis=0, return_inverse=True)
    labels = labels.ravel()
    valid = np.bincount(labels, weights=supported) >= 2
    if valid.sum() < 2:
        return None
    # Attach partial edge tiles to the nearest supported tile.
    grid = np.full(yx.max(axis=0)-yx.min(axis=0)+1, -1, dtype=int)
    index = tuple((yx-yx.min(axis=0)).T)
    grid[index] = np.where(valid[labels], labels, -1)
    nearest = ndimage.distance_transform_edt(grid < 0, return_distances=False, return_indices=True)
    labels = np.unique(grid[tuple(nearest)][index], return_inverse=True)[1].ravel()
    grid[index] = labels
    edges = []
    for a, b in ((grid[1:], grid[:-1]), (grid[:, 1:], grid[:, :-1])):
        touch = (a >= 0) & (b >= 0) & (a != b)
        edges.append(np.sort(np.column_stack((a[touch], b[touch])), axis=1))
    edges = np.unique(np.vstack(edges), axis=0)
    n = int(labels.max()+1)
    # The reduced solve is dense. Check the host workspace before constructing
    # basis and per-reflection normal matrices for a proposed subdivision.
    try:
        import psutil
    except ImportError:
        psutil = None
    required = 8*((len(state['hkle'])+10)*(6*n+3)**2 + len(labels)*n)
    if psutil is not None and required > 0.8*psutil.virtual_memory().available:
        raise MemoryError('Subgrain work arrays need {:.2f} GiB. Increase subgrain_size.'.format(
            required/1024.**3))
    identity = np.eye(n)
    diff = identity[edges[:, 0]]-identity[edges[:, 1]]
    penalty = identity/n + np.dot(diff.T, diff)/max(1, len(edges))
    return identity[labels], np.kron(penalty, np.eye(6))*(strength/bound**2), labels


def _snapshot(state, field, weights, coeff, region=None):
    # Updates replace arrays, so history can share them without retaining event tables.
    candidate = dict(strain=field, occupancy=weights, coefficients=coeff)
    if region is not None:
        candidate.update(coefficients=state['coefficients'], offsets=coeff, subgrain_ids=region)
    return candidate


def _bounded_step(state, model, info, weights, field, coeff, penalty, window, retries, region):
    """Keep a local step within the current matching window before rematching."""
    initial = state['field']
    start = state['coefficients'] if region is None else np.zeros_like(coeff)
    alpha = 1.
    info['candidate'] = _snapshot(state, field, weights, coeff, region)
    for trial in range(retries+1):
        current = field if not trial else initial + alpha*(field-initial)
        c = coeff if not trial else start + alpha*(coeff-start)
        try:
            coords = _coordinates(dict(state, field=current))
            shift = _shifts(coords, state['coords'])
        except ValueError:
            shift = np.full(3, np.inf)
        if not trial:
            info.update(proposed_max_shift=shift, proposed_train_after=info['train_after'],
                        limiting_axes=[name for name, value, limit in zip(('dty', 'omega', 'detector'), shift, window)
                                       if value >= limit])
        info['backtracks'] = trial
        if not np.isfinite(shift).all():
            reason = 'invalid_projection'
        elif np.any(shift >= window):
            reason = 'outside_window'
        else:
            if trial:
                error = _distance(model.data, model.evaluate(current, weights)[0])
                decrease = info['train_before']-error
                cost = np.dot(c.ravel(), np.dot(penalty, c.ravel()))
                old_cost = np.dot(start.ravel(), np.dot(penalty, start.ravel()))
                if not (decrease >= 0. and decrease > cost-old_cost):
                    reason = 'no_descent'
                    alpha *= 0.5
                    continue
                info['proposal'] = info['candidate']
                info['candidate'] = _snapshot(state, current, weights, c, region)
                info['train_after'] = error
            info.update(step_scale=alpha, max_shift=shift, applied=True,
                        strain_change=float(np.max(abs(current-initial))))
            state.update(occupancy=weights, field=current, coords=coords)
            if region is None:
                state['coefficients'] = c
            else:
                state.update(offsets=c, subgrain_ids=region)
            return
        alpha *= min(0.5, 0.9/np.max(shift/window)) if np.isfinite(shift).all() else 0.5
    info.update(status=reason, step_scale=0., applied=False)


def _iteration(state, config, window, backend, bound, penalty, iterations, tolerance,
               condition_limit, relaxation, max_backtracks, subgrain_size=None):
    use_fixed = not state['history'] and 'merge_level' not in state
    data = state['fixed'] if use_fixed else _prepare(state, state['train'], config, window)
    region = None
    if data is None:
        return dict(status='insufficient_data', stage='affine' if subgrain_size is None else 'subgrain',
                    **state['ambiguity'])
    old = state['occupancy']
    info = dict(nr_samples=len(data['obs']), nr_reflections=len(data['cuts'])-1,
                **state['ambiguity'])
    if 'merge_level' in state:
        info.update(merge_scale=state['merge_level'][2], nr_raw_samples=data['raw_count'],
                    compression=data['raw_count']/len(data['obs']))
        if data['raw_count'] == len(data['obs']):
            return dict(status='no_compression')
    if subgrain_size is None:
        basis = state['basis']
        coeff = state['coefficients']
        base = np.zeros_like(state['field'])
        regularizer = np.diag(np.repeat([0., penalty, penalty], 6))/bound**2
        info['stage'] = 'affine'
    else:
        groups = _subgrains(state, subgrain_size, penalty, bound)
        if groups is None:
            return dict(status='insufficient_subgrains', stage='subgrain')
        basis, regularizer, region = groups
        coeff = np.zeros((basis.shape[1], 6))
        base = state['field']
        info['stage'] = 'subgrain'
    model = profiles.ProfileModel(data, basis, backend)
    try:
        occupancy = old
        if subgrain_size is None:
            occupancy, before, after = _shape_step(model, state['field'], old, relaxation)
            info.update(sinogram_before=before, sinogram_after=after)
        field, candidate, solver = _solve(model, base, occupancy, coeff, regularizer, bound,
                                          iterations, tolerance, condition_limit)
        info.update(solver)
        info.update(volume=float(occupancy.sum()), nr_changed=int(np.count_nonzero(
            (occupancy >= 0.5) != (old >= 0.5))), occupancy_change=float(np.max(abs(occupancy-old))))
        if (solver['status'] == 'poor_conditioning'
                or (subgrain_size is not None and solver['status'] != 'converged')
                or (not solver['steps'] and np.array_equal(old, occupancy) and solver['status'] != 'converged')):
            info['candidate'] = _snapshot(state, field, occupancy, candidate, region)
            return info
        # A terminal regional correction has no subsequent rematching pass.
        retries = max_backtracks if region is None else 0
        _bounded_step(state, model, info, occupancy, field, candidate, regularizer, window, retries, region)
    finally:
        model.close()
    return info


def _merged_start(state, level, args):
    """Check a compressed step on the original training pixels before handoff."""
    trial = dict(state, merge_level=level)
    info = _iteration(trial, **args)
    if not info.get('applied'):
        return None, info['status']
    score = _scores(state, state['fixed'], args['backend'], trial['field'], trial['occupancy'])[0]
    if not np.isfinite(score) or score >= state['previous']:
        return None, 'raw_training_not_improved'
    info.update(fixed_train=score, relative_change=(state['previous']-score)/max(state['previous'], np.finfo(float).eps))
    for key in ('field', 'coefficients', 'coords', 'occupancy'):
        state[key] = trial[key]
    state.update(previous=score, last_reopened=len(state['history'])+1)
    return info, None


def _scores(state, data, backend, field, weights):
    """Score the original samples with immutable reflection assignments and windows."""
    model = profiles.ProfileModel(data, state['basis'], backend)
    try:
        values = model.evaluate(field, weights)[0]
        return _distance(data, values), _sinogram_loss(data['rays'], values)[0]
    finally:
        model.close()


def _baseline(state, config, window, backend):
    state.update(reference_coords=state['coords'], original=state['occupancy'],
                 zero=state['field'], initial_ambiguity=state['ambiguity'])
    if 'test_groups' in state:
        rows = state['validation']
        test = state['test_groups'][state['group'][rows[:, 5].astype(int)]]
        state['test_data'] = _prepare(state, rows[test], config, window)
        state['validation'] = rows[~test]
        if state['test_data'] is not None:
            del state['test_data']['raw']
    if not len(state['train']) and not len(state['validation']):
        state['status'] = 'no_matches'
        return
    for key, rows, reason in (('fixed', 'train', 'insufficient_data'),
                              ('held_data', 'validation', 'no_holdout')):
        data = _prepare(state, state[rows], config, window)
        if data is None:
            state['status'] = reason
            return
        data['rays'] = _rays(data)
        if key != 'fixed' or not state.get('radial_start'):
            del data['raw']
        state[key] = data
    train, held = state['fixed'], state['held_data']
    before, shape = _scores(state, train, backend, state['zero'], state['original'])
    validation, shape_held = _scores(state, held, backend, state['zero'], state['original'])
    state.update(train_before=before, held_before=validation, previous=before,
                 shape_train_before=shape, shape_held_before=shape_held, plateau=0,
                 nr_samples=len(train['obs']), nr_reflections=len(train['hkle']),
                 nr_holdout=len(held['hkle']), nr_validation=len(held['obs']))


def _track(state, info, backend, strain_tol, occupancy_tol, relative_tol, plateau_strain_tol, patience):
    """Rank candidates and test stability without consulting held-out intensities."""
    candidate = info.get('candidate')
    if candidate is not None:
        w = candidate['occupancy']
        if info['occupancy_change'] or 'shape_score' not in state:
            if np.array_equal(w, state['original']):
                state['shape_score'] = state['shape_train_before']
            else:
                state['shape_score'] = _scores(state, state['fixed'], backend, state['zero'], w)[1]
        info['fixed_shape_train'] = state['shape_score']
        if 'best_shape' not in state or state['shape_score'] < state['best_shape_score']:
            state.update(best_shape_score=state['shape_score'], best_shape=info)
    if not info.get('applied'):
        state['status'] = info['status']
        return
    score = _scores(state, state['fixed'], backend, state['field'], state['occupancy'])[0]
    change = abs(score-state['previous'])/max(abs(state['previous']), np.finfo(float).eps)
    info.update(fixed_train=score, relative_change=change)
    if not np.isfinite(score):
        state['status'] = 'nonfinite_score'
        return
    state['previous'] = score
    if score < state.get('best_score', np.inf):
        state.update(best=info, best_score=score)
    small = info['step_scale'] == 1. and info['occupancy_change'] < occupancy_tol
    flat = (small and change <= relative_tol and info['strain_change'] <= plateau_strain_tol
            and info['status'] in ('converged', 'iteration_limit'))
    state['plateau'] = state['plateau']+1 if flat else 0
    if small and info['status'] == 'converged' and info['strain_change'] < strain_tol:
        state.update(stable=True, stop_reason='converged')
    elif state['plateau'] >= patience:
        state.update(stable=True, stop_reason='plateau')


def _restore_best(state):
    best = state.get('best')
    if best is not None:
        candidate = best['candidate']
        if state['field'] is candidate['strain']:
            return
        state.update(field=candidate['strain'], occupancy=candidate['occupancy'],
                     coefficients=candidate['coefficients'])
        state['coords'] = _coordinates(state)


def _shape_decision(state, step, backend):
    """Validate occupancy alone against zero strain on the original rays."""
    w = step['candidate']['occupancy']
    train = step['fixed_shape_train']
    if np.array_equal(w, state['original']):
        held = state['shape_held_before']
        status = 'unchanged'
    else:
        held = _scores(state, state['held_data'], backend, state['zero'], w)[1]
        if not train < state['shape_train_before']:
            status = 'training_not_improved'
        elif not held < state['shape_held_before']:
            status = 'validation_worse'
        else:
            status = 'ok'
    return dict(shape_train_after=train, shape_held_after=held, shape_status=status,
                shape_accepted=status == 'ok', shape_iteration=step['iteration'])


def _assess(state, weights, window, backend):
    """Check the exact shape/strain combination that would be published."""
    if weights is state['occupancy'] and 'offsets' not in state:
        train = state['best_score']
    else:
        train = _scores(state, state['fixed'], backend, state['field'], weights)[0]
    held = _scores(state, state['held_data'], backend, state['field'], weights)[0]
    # A good shape alone must not mask a degradation due to strain.
    base_train, base_held = state['train_before'], state['held_before']
    if not np.array_equal(weights, state['original']):
        base_train = _scores(state, state['fixed'], backend, state['zero'], weights)[0]
        base_held = _scores(state, state['held_data'], backend, state['zero'], weights)[0]
    shift = _shifts(state['coords'], state['reference_coords'])
    status = 'ok'
    if not np.isfinite([train, held, base_train, base_held]).all() or train >= min(base_train, state['train_before']):
        status = 'training_not_improved'
    elif held > min(base_held, state['held_before']):
        status = 'validation_worse'
    return dict(train_after=train, held_after=held, max_shift=shift, status=status,
                strain_train_reference=base_train, strain_held_reference=base_held,
                outside_initial_window=bool(np.any(shift >= window)))


def _report(state, window, backend):
    stable = state.get('stable', False)
    status = state['status']
    if status == 'pending' and not stable:
        status = 'iteration_limit'
    info = dict(status=status, history=state['history'], converged=stable,
                stop_reason=state.get('stop_reason') or status, shape_status='not_evaluated',
                shape_accepted=False, indices_zyx=state['grain']['indices_zyx'],
                U=state['grain']['U'], centre_mm=state['centre_mm'], radius_mm=state['radius_mm'],
                initial_ambiguity=state['initial_ambiguity'])
    for key in ('nr_samples', 'nr_reflections', 'nr_holdout', 'nr_validation', 'train_before',
                'held_before', 'shape_train_before', 'shape_held_before'):
        if key in state:
            info[key] = state[key]
    best = state.get('best')
    # Select just one morphology before validation. If the field never settled,
    # use the best independent training sinogram instead of the joint solution.
    shape = best if stable else state.get('best_shape')
    if shape is not None:
        info.update(_shape_decision(state, shape, backend))
        info['candidate'] = shape['candidate']
    if best is not None:
        info.update(best_iteration=best['iteration'], candidate=best['candidate'], stage='affine',
                    best_fixed_train=state['best_score'])
        weights = best['candidate']['occupancy']
        if stable and not info['shape_accepted']:
            weights = state['original']
        affine = state.get('affine', state)
        base = _assess(affine, weights, window, backend)
        info.update(base)
        if 'offsets' in state:
            regional = _assess(state, weights, window, backend)
            info.update(affine_score=base, subgrain_score=regional)
            if (regional['status'] == 'ok' and regional['held_after'] <= base['held_after']
                    and regional['train_after'] < base['train_after']):
                info.update(regional)
                info.update(stage='subgrain', candidate=state['history'][-1]['candidate'])
            else:
                state.clear()
                state.update(affine)
        if not stable:
            info['status'] = status
    info.update(strain_status=info['status'], strain_accepted=info['status'] == 'ok')
    if info['shape_accepted']:
        state['occupancy'] = shape['candidate']['occupancy']
    else:
        state['occupancy'] = state['original']
    return info


def _voxel_step(state, data, cfg, bound, window, backend, relaxation, index, retries):
    """Take one joint Gauss-Newton step with fixed reflection ownership."""
    field, old = state['field'], state['occupancy']
    delta = field-state['voxel_base']
    joint = field.shape[1] == 9
    tile_width = 1 if joint else voxel.scale_at(index, cfg)
    model = profiles.ProfileModel(data, state['basis'], backend, joint=joint)
    try:
        weights = old
        fixed = joint or tile_width > 1 or index <= cfg['fixed_iterations']
        if not fixed:
            weights, unused, unused_after = _shape_step(model, field, old, relaxation)
        jac = voxel.VoxelJacobian(model, field, weights)
        step, penalty, info = voxel.direction(jac, delta, weights, state['edges'], cfg, bound,
                                             state['grain']['indices_zyx'], tile_width)
        active = info.pop('active')
        before = _distance(data, jac.values)
        cost = np.sum(delta*penalty(delta))
        info.update(fixed_shape=fixed, train_before=before, train_after=before, step_scale=0.,
                    strain_change=0., strain_change_p95=0., occupancy_change=float(np.max(abs(weights-old))),
                    applied=weights is not old, status='shape_only' if weights is not old else 'no_descent')
        if not info['nr_active']:
            info.update(status='no_support', applied=False)
            return info
        for trial in range(retries+1):
            scale = 0.5**trial
            current = field+scale*step
            if not np.max(abs(current[:, :6])) < bound:
                continue
            if joint and np.max(np.linalg.norm(current[:, 6:], axis=1)) >= np.radians(cfg['max_rotation_deg']):
                continue
            try:
                coords = _coordinates(dict(state, field=current))
            except ValueError:
                continue
            shift = _shifts(coords, state['coords'])
            if not np.all(shift < window):
                continue
            correction = current-state['voxel_base']
            after = _distance(data, model.evaluate(current, weights)[0])
            if after <= before and after+np.sum(correction*penalty(correction)) < before+cost:
                change = np.max(abs(current[:, :6]-field[:, :6]), axis=1)
                if joint:
                    info['rotation_change_deg'] = float(np.degrees(np.linalg.norm(scale*step[:, 6:], axis=1).max()))
                info.update(applied=True, step_scale=scale, max_shift=shift, train_after=after,
                            strain_change=float(change.max()), strain_change_p95=float(np.percentile(change[active], 95)),
                            status='updated')
                state.update(field=current, coords=coords)
                break
        state['occupancy'] = weights
        return info
    finally:
        model.close()


def _voxel_pass(states, cfg, config, window, backend, bound, relaxation, retries,
                sparse, unit, assignment, reserved, verbose, checkpoint):
    """Keep all competitors in the match. Select a trial using training pixels alone."""
    work = []
    for state in states:
        # Rebuild current ownership from the chosen affine fields.
        del state['train']
        trial = dict(state)
        work.append(trial)
        log = dict(status='not_ready', history=[])
        state['voxel'] = log
        if state['status'] != 'pending':
            log['status'] = state['status']
        elif not state.get('voxel_ready'):
            if not state['initial_ambiguity']['ambiguous_fraction'] <= cfg['max_ambiguity']:
                log['status'] = 'ambiguous'
            elif state.get('stable'):
                log['status'] = 'affine_not_improved'
        else:
            trial.update(voxel_base=state['field'], edges=voxel.build_voxel_neighbors(state['grain'], cfg))
            log.update(status='running', affine_iteration=state['best']['iteration'])
    completed = 0
    for index in range(1, cfg['iterations']+1):
        if not any(s['voxel']['status'] == 'running' for s in states):
            break
        for trial in work:
            trial.pop('train', None)
        _match(work, sparse, window, unit, assignment, reserved, reopen=False)
        for state, trial in zip(states, work):
            log = state['voxel']
            if log['status'] != 'running':
                continue
            data = _prepare(trial, trial.pop('train'), config, window)
            if data is None:
                log['status'] = 'insufficient_data'
                continue
            if not trial['ambiguity']['ambiguous_fraction'] <= cfg['max_ambiguity']:
                log['status'] = 'ambiguous'
                continue
            step = _voxel_step(trial, data, cfg, bound, window, backend, relaxation, index, retries)
            del data
            step.update(iteration=index, stage='voxel', **trial['ambiguity'])
            log['history'].append(step)
            if step['applied']:
                score = _scores(trial, trial['fixed'], backend, trial['field'], trial['occupancy'])[0]
                step['fixed_train'] = score
                if np.isfinite(score) and score < log.get('best_fixed_train', np.inf):
                    log.update(best_fixed_train=score, best_iteration=index)
                    state['voxel_candidate'] = _snapshot(trial, trial['field'], trial['occupancy'],
                                                        trial['coefficients'])
            elif step['status'] == 'no_support' or not step['fixed_shape']:
                log['status'] = step['status']
            voxel.track_plateau(log, cfg)
            if verbose:
                _log_step(trial, step)
        completed = index
        if checkpoint is not None:
            checkpoint(work, index)
    return completed


def _validate_control(state, trial, info, level, window, backend, joint):
    """Keep the previous solution intact until both raw profile scores improve."""
    log = info['voxel']
    if trial is None:
        level['status'] = level['stop_reason']
        return
    weights = state['occupancy']
    if 'linear_train_score' in trial:
        trial['best_score'] = trial.pop('linear_train_score')
    else:
        trial['best_score'] = _scores(trial, trial['fixed'], backend, trial['field'], weights)[0]
    score = _assess(trial, weights, window, backend)
    level.update(score)
    if score['status'] != 'ok':
        return
    if score['train_after'] >= log['train_after']:
        level['status'] = 'training_not_improved'
        return
    if score['held_after'] >= log['held_after']:
        level['status'] = 'validation_not_improved'
        return
    candidate = _snapshot(state, trial['field'][:, :6], weights, state['coefficients'])
    if joint:
        info['strain_only'] = state['field']
        candidate['rotation_rad'] = trial['field'][:, 6:]
    state.update(field=trial['field'], coords=trial['coords'], best_score=trial['best_score'])
    level['accepted'] = True
    stage = 'joint' if joint else 'control'
    info.update(stage=stage, strain_status='ok', strain_accepted=True, candidate=candidate,
                stop_reason=stage+'_validated', **score)
    log.update(status='ok', selected_spacing=level['spacing'], best_iteration=level['iteration'],
               train_after=score['train_after'], held_after=score['held_after'])


def _control_pass(states, results, cfg, window, backend, bound, retries, verbose, checkpoint):
    """Freeze the published shape. Accept levels per grain on fixed raw Friedel profiles."""
    context = dict(window=window, bound=bound, backend=backend, retries=retries, verbose=verbose,
                   coordinates=_coordinates, shifts=_shifts, log_step=_log_step, scores=_scores)
    pending = {}
    for state in states:
        gid = state['gid']
        info = results[gid] = _report(state, window, backend)
        log = info['voxel'] = dict(method='control', history=[], levels={}, status='not_ready',
                                   stop_reason='not_ready', best_iteration=None)
        if 'tomography' in cfg:
            log['method'] = 'tomography'
        if cfg['refine_orientation']:
            info['orientation'] = dict(status='strain_not_stable')
        state.pop('train', None)
        if not state.get('voxel_ready'):
            if 'fixed' in state:
                state['fixed'].pop('raw', None)
            continue
        weights = state['occupancy']
        train, held = [_scores(state, state[key], backend, state['field'], weights)[0]
                       for key in ('fixed', 'held_data')]
        log.update(affine_train=train, affine_held=held, train_after=train, held_after=held)
        if cfg.get('test_every') is not None:
            state['test_affine'] = state['field']
        if 'tomography' in cfg:
            tomography.fit_grain(state, info, cfg, context, _validate_control)
            state['fixed'].pop('raw', None)
            continue
        pending[gid] = state['field']
    if 'tomography' in cfg:
        if checkpoint is not None:
            checkpoint(states, 1)
        return 1
    completed = 0
    levels = [(spacing, False) for spacing in cfg['control_spacing']]
    if cfg['refine_orientation']:
        levels.append((cfg['control_spacing'][-1], True))
    for index, (spacing, joint) in enumerate(levels):
        if not pending:
            break
        attempted = False
        for state in states:
            gid = state['gid']
            if gid not in pending:
                continue
            info = results[gid]
            log = info['voxel']
            if index+1 < len(cfg['control_spacing']):
                extent = np.ptp(state['grain']['indices_zyx'][:, 1:], axis=0).max()
                if cfg['control_spacing'][index+1] >= extent:
                    continue
            attempted = True
            trial, reason = controls.fit_level(state, pending[gid], spacing, cfg, context, log, joint)
            state['fixed'].pop('raw', None)
            level = dict(spacing=spacing, stop_reason=reason, accepted=False, iteration=len(log['history']))
            if joint:
                info['orientation'] = level
                level.update(strain_train=log['train_after'], strain_held=log['held_after'])
            else:
                log['levels'][str(spacing)] = level
                log['stop_reason'] = reason
            _validate_control(state, trial, info, level, window, backend, joint)
            if not level['accepted'] or reason != 'plateau':
                del pending[gid]
            if log['status'] != 'ok':
                log['status'] = level['status']
            if verbose:
                logging.info('Grain %s spacing %s joint %s decision %s', gid, spacing, joint, level)
        if attempted:
            completed += 1
        if attempted and checkpoint is not None:
            checkpoint(states, completed)
    return completed


def _joint_pass(states, cfg, window, backend, bound, retries, verbose, checkpoint):
    """Only a full-resolution strain plateau can unlock local rotations.

    Freeze occupancy and the original training pixels. Select the joint trial
    before testing any candidate on the reserved Friedel pairs.
    """
    work = []
    for state in states:
        trial = dict(state)
        work.append(trial)
        log = dict(status='strain_not_stable', history=[])
        state['orientation'] = log
        if 'voxel_candidate' not in state:
            continue
        best = state['voxel_candidate']
        trial.update(field=best['strain'], occupancy=best['occupancy'])
        if state['voxel']['status'] != 'plateau':
            continue
        zeros = np.zeros((len(best['strain']), 3))
        trial.update(field=np.column_stack((best['strain'], zeros)), occupancy=best['occupancy'],
                     voxel_base=np.column_stack((state['field'], zeros)),
                     edges=voxel.build_voxel_neighbors(state['grain'], cfg))
        trial['coords'] = _coordinates(trial)
        log.update(status='running', best_fixed_train=state['voxel']['best_fixed_train'])
    completed = 0
    for index in range(1, cfg['orientation_iterations']+1):
        if not any(s['orientation']['status'] == 'running' for s in states):
            break
        for state, trial in zip(states, work):
            log = state['orientation']
            if log['status'] != 'running':
                continue
            step = _voxel_step(trial, state['fixed'], cfg, bound, window, backend, 0., index, retries)
            step.update(iteration=index, stage='joint', fixed_train=step['train_after'])
            log['history'].append(step)
            if not step['applied']:
                log['status'] = step['status']
            elif step['fixed_train'] < log['best_fixed_train']:
                state['joint_candidate'] = trial['field']
                log.update(best_fixed_train=step['fixed_train'], best_iteration=index)
            if verbose:
                _log_step(trial, step)
        completed = index
        if checkpoint is not None:
            checkpoint(work, index)
    return completed


def _validate_joint(state, info, window, backend):
    """Require both training and held-out improvement over validated strain alone."""
    log = info['orientation'] = state['orientation']
    log['stop_reason'] = 'iteration_limit' if log['status'] == 'running' else log['status']
    candidate = state.pop('joint_candidate', None)
    if candidate is None:
        if log['status'] == 'running':
            log['status'] = 'no_descent'
        return
    if info.get('stage') != 'voxel':
        log['status'] = 'strain_not_validated'
        return
    weights = state['occupancy']
    trial = dict(state, field=candidate)
    trial['coords'] = _coordinates(trial)
    trial['best_score'] = _scores(trial, state['fixed'], backend, candidate, weights)[0]
    score = _assess(trial, weights, window, backend)
    log.update(strain_train=info['train_after'], strain_held=info['held_after'], **score)
    if score['status'] != 'ok':
        return
    if not score['train_after'] < info['train_after']:
        log['status'] = 'strain_train_better'
    elif not score['held_after'] < info['held_after']:
        log['status'] = 'strain_validation_better'
    else:
        info['strain_only'] = state['field']
        state.update(field=candidate, coords=trial['coords'])
        info.update(score)
        info.update(stage='joint', stop_reason='joint_validated',
                    candidate=dict(info['candidate'], strain=candidate[:, :6], rotation_rad=candidate[:, 6:]))


def _validate_voxel(state, info, window, backend):
    """Compare voxel and affine strain at identical occupancy, with fallback intact."""
    log = state['voxel']
    # Validation sets status independently of the reason the iterations ended.
    log['stop_reason'] = 'iteration_limit' if log['status'] == 'running' else log['status']
    log.update(affine_status=info['strain_status'], affine_stop=info['stop_reason'],
               ownership_change=state.get('ownership_change', 0.))
    info['voxel'] = log
    if 'voxel_candidate' not in state:
        if log['status'] == 'running':
            log['status'] = 'no_descent'
        return
    candidate = state.pop('voxel_candidate')
    weights = candidate['occupancy']
    shape = None
    if not np.array_equal(weights, state['occupancy']):
        score = _scores(state, state['fixed'], backend, state['zero'], weights)[1]
        decision = _shape_decision(state, dict(candidate=candidate, fixed_shape_train=score,
                                                iteration=log['best_iteration']), backend)
        if (decision['shape_accepted'] and (not info['shape_accepted'] or
                (score < info['shape_train_after'] and decision['shape_held_after'] <= info['shape_held_after']))):
            shape = decision
        else:
            weights = state['occupancy']
    trial = dict(state, field=candidate['strain'], occupancy=weights)
    trial['coords'] = _coordinates(trial)
    trial['best_score'] = _scores(trial, state['fixed'], backend, trial['field'], weights)[0]
    score = _assess(trial, weights, window, backend)
    base = [_scores(state, state[key], backend, state['field'], weights)[0] for key in ('fixed', 'held_data')]
    log.update(affine_train=base[0], affine_held=base[1], **score)
    if score['status'] != 'ok':
        return
    if info['strain_accepted']:
        base = np.minimum(base, [info['train_after'], info['held_after']])
    if not score['train_after'] < base[0]:
        log['status'] = 'affine_train_better'
    elif not score['held_after'] <= base[1]:
        log['status'] = 'affine_validation_better'
    else:
        if shape is not None:
            info.update(shape)
        state.update(field=trial['field'], coords=trial['coords'], occupancy=weights)
        info.update(score)
        info.update(stage='voxel', strain_status='ok', strain_accepted=True,
                    candidate=dict(candidate, occupancy=weights), stop_reason='voxel_validated')


def _test_scores(state, info, backend):
    """Score reserved test reflections once, after all selection decisions."""
    data = state.pop('test_data')
    if data is None or 'test_affine' not in state:
        info['test'] = dict(status='no_test_data' if data is None else 'not_ready')
        return
    fields = dict(zero=state['zero'], affine=state.pop('test_affine'))
    if info['strain_accepted']:
        fields['final'] = state['field']
    report = dict(status='ok', hkle=data['hkle'], nr_pixels=len(data['obs']))
    for key, field in fields.items():
        model = profiles.ProfileModel(data, state['basis'], backend, joint=field.shape[1] == 9)
        try:
            values = model.evaluate(field, state['occupancy'])[0]
            report[key] = _profile_errors(data, values)
        finally:
            model.close()
    info['test'] = report


def _diagnostics(state, info, cfg, backend):
    """Measure the published solution at fixed ownership, once after selection."""
    if not info['strain_accepted']:
        return
    field, weights = state['field'], state['occupancy']
    model = profiles.ProfileModel(state['fixed'], state['basis'], backend, joint=field.shape[1] == 9)
    try:
        jac = voxel.VoxelJacobian(model, field, weights)
        quality = voxel.local_information(jac.sensitivity(), weights, cfg)
        info['quality'] = quality
    finally:
        model.close()
    del jac
    held = state['held_data']
    model = profiles.ProfileModel(held, state['basis'], backend)
    try:
        before = _profile_errors(held, model.evaluate(state['zero'], weights)[0])
        after = _profile_errors(held, model.evaluate(field, weights)[0])
        if 'strain_only' in info:
            strain_only = _profile_errors(held, model.evaluate(info['strain_only'], weights)[0])
    finally:
        model.close()
    info['validation'] = dict(hkle=held['hkle'], before=before, after=after,
                              improved_fraction=float(np.mean(after < before)),
                              median_gain=float(np.median(before-after)),
                              p95_error=float(np.percentile(after, 95)))
    if 'strain_only' in info:
        info['validation'].update(strain_only=strain_only,
                                  joint_improved_fraction=float(np.mean(after < strain_only)))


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


def _output(DS, states, results, pairs, provisional=False):
    shape = np.shape(DS['labels'])
    out = dict(DS)
    for key in ('B', 'UB', 'UBI'):
        out[key] = np.array(DS[key], dtype=float, copy=True) if key in DS else np.full(shape+(3, 3), np.nan)
    out['eps_sample_original'] = DS['eps_sample']
    out['eps_sample'] = DS['eps_sample'].copy()
    out['strain_updated'] = np.zeros(shape, dtype=bool)
    out['orientation_updated'] = np.zeros(shape, dtype=bool)
    out['rotation_rad'] = np.zeros(shape+(3,), dtype=float)
    out['strain_active'] = np.zeros(shape, dtype=bool)
    for key in ('min_information', 'condition', 'regularization_factor'):
        out['strain_'+key] = np.full(shape, np.nan)
    counts = np.zeros(shape, dtype=np.int32)
    labels = np.full(shape, -1, dtype=np.int64)
    maximum = np.full(shape, np.nan, dtype=np.float32)
    for state in states:
        gid = state['gid']
        report = results[gid]
        use_shape = report['include_shape'] if provisional else report['shape_accepted']
        use_strain = report['include_strain'] if provisional else report['strain_accepted']
        if not (use_shape or use_strain):
            continue
        grain = state['grain']
        w = state['occupancy']
        report.update(occupancy=w, volume=float(w.sum()))
        selected = tuple(grain['indices_zyx'].T)
        counts[selected] += w >= 0.5
        labels[tuple(grain['indices_zyx'][w >= 0.5].T)] = gid
        maximum[selected] = np.fmax(maximum[selected], w)
        if not use_strain:
            continue
        inside = state['inside']
        field = state['field']
        ub = np.matmul(profiles.transform(field), grain['UB'])
        eps = profiles.tensors(field)
        mask = tuple(grain['indices_zyx'][inside].T)
        rotation = grain['U']
        if field.shape[1] == 9:
            phi = field[:, 6:]
            rotation = np.matmul(profiles.rotation_matrices(phi), rotation)
            if out['U'] is DS['U']:
                out['U'] = np.array(DS['U'], dtype=float, copy=True)
                for key in ('ipf_x', 'ipf_y', 'ipf_z', 'euler', 'Rod', 'eps_crystal'):
                    out.pop(key, None)
            out['U'][mask] = rotation[inside]
            out['rotation_rad'][mask] = phi[inside]
            out['orientation_updated'][mask] = np.any(phi[inside] != 0., axis=1)
            report.update(U=rotation, rotation_rad=phi)
        for key, values in report.get('quality', {}).items():
            out['strain_'+key][mask] = values[inside]
        out['eps_sample'][mask] = eps[inside]
        out['strain_updated'][mask] = True
        out['UB'][mask] = ub[inside]
        out['UBI'][mask] = np.linalg.inv(ub[inside])
        out['B'][mask] = np.einsum('nji,njk->nik', rotation[inside], ub[inside])
        report.update(UB=ub, strain=field[:, :6], coefficients=state['coefficients'],
                      subgrain_ids=state.get('subgrain_ids'), offsets=state.get('offsets'))
    labels[counts != 1] = -1
    return dict(DS=out, grains=results, occupancy=maximum, overlap_count=counts, history=[],
                tomo_labels=labels, held_hkls=pairs)


def _iteration_map(DS, states):
    """Use the latest applied fields, without ranking trials or opening the holdout."""
    reports = {}
    for state in states:
        applied = any(h.get('applied') for h in state['history'])
        reports[state['gid']] = dict(include_shape=applied, include_strain=applied)
    return _output(DS, states, reports, None, provisional=True)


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
    flag = 'shape_accepted' if final else 'include_shape'
    ids = [gid for gid, report in result['grains'].items() if report[flag]]
    maps['shape_updated'] = np.isin(labels, ids)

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


def refine_grainmap_strain(dset_file, phase_str, DS, sparse_cuda_dict, y0, sigma, window, max_strain,
                           grain_ids=None, dsmax=None, SF_normalized=None, B0=None,
                           sparse_dty_unit='um', frame_width=None, assignment='nearest',
                           holdout_every=4, max_outer=20, max_inner=8, halo=1, relaxation=0.25,
                           gradient_penalty=0.001, subgrain_size=None, subgrain_penalty=0.01,
                           strain_tol=1.e-6, occupancy_tol=0.01, max_condition=None,
                           backend='cuda', fwd_peaks=None, geometry=None, verbose=1,
                           max_backtracks=8, relative_tol=1.e-4, plateau_strain_tol=5.e-5,
                           patience=2, clean_holdout=False, tmap_file=None, keep_iterations=True,
                           voxel_refinement=False, voxel_options=None, merge_options=None):
    """Alternate measured-ray backprojection and regularized strain refinement.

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
        max_outer, max_inner: Alternations and Gauss-Newton steps per strain fit.
        halo: Maximum growth in DS pixels. Added sites inherit nearest grain U.
        relaxation: Maximum occupancy change per backprojection, in (0, 1].
        gradient_penalty: Squared coefficient penalty scaled by max_strain.
        subgrain_size: Optional square tile width in DS pixels, at least two.
        subgrain_penalty: Positive offset and neighbour penalty scaled by max_strain.
        strain_tol, occupancy_tol: Absolute stopping thresholds on field changes.
        max_condition: Optional bound on unregularized Jacobian condition.
        backend: 'cuda' (PyCUDA) or 'cpu' (requires supplied reference events).
        fwd_peaks: Optional zero-strain N x 25 event table for the original DS.
        geometry: Converted detector parameters. Supply with B0, fwd_peaks and
            frame_width for offline use.
        verbose: Log step diagnostics when positive.
        max_backtracks: Maximum reductions of an oversized affine update.
        relative_tol, plateau_strain_tol: Maximum absolute relative change of
            fixed training error and maximum local strain change on a plateau.
        patience: Consecutive full steps satisfying both plateau thresholds
            and occupancy_tol. A reduced step always requires rematching.
        clean_holdout: Exclude ambiguous validation pixels even for nearest
            assignment. All initially held pixel IDs remain reserved.
        tmap_file: Optional TensorMap path updated after each complete outer
            iteration, after the optional subgrain pass and after validation.
            Interim maps are provisional. Only the final map uses accepted fits.
        keep_iterations: Also retain numbered intermediate maps beside tmap_file.
        voxel_refinement: Enable joint six-component voxel corrections after
            affine fitting. Mutually exclusive with the optional subgrain pass.
        merge_options: None keeps raw pixels throughout. A dict enables approximate
            bin integration during the first affine rounds. Defaults are radial
            bins, scales=(2., 1.), iterations=(3, 2). Scale multiplies propagated
            profile sigmas, or explicit fractional tol_radial and tol_transverse
            (Cartesian method='gxyz' uses tol_g in inverse Angstrom). Reserve
            raw rounds in max_outer. Only raw rounds qualify for convergence,
            final selection and voxel handoff. Held observations are never binned.
        voxel_options: Optional dict. After transition=10 affine rounds allow
            handoff. Set control_spacing=(16, 8, 4, 2) for the alternative
            bilinear control grids. Freeze validated shape and pixel assignment,
            initialize with radial_iterations=3 angular distribution steps
            (zero disables), then run up to iterations intensity steps per
            spacing with control_damping=0.01. Only a plateau with improved
            training and validation scores unlocks a finer level. Optional
            control_boundary_deg splits disconnected orientation domains
            using sigma_deg and symmetry. Checkpoints follow each level.
            Set tomography={} for directional tomography after the affine
            fit. This replaces the radial initializer and nonlinear grid
            levels with a CPU LSMR solve at each pitch, using the requested
            backend for affine fitting and raw profile validation. Every
            test_every=2 held Friedel pairs reserve one for final testing.
            Optional pixel_sigma is a noise floor in measured intensity units.
            Set final_intensity=True for a final nonlinear strain pass on the
            finest accepted grid. See strain_tomography.settings for options.
            Without control_spacing or tomography, the original voxel algorithm uses
            strain stability alone to trigger handoff. Fully converged grains
            can qualify earlier. Run iterations=10 voxel steps, freezing shape
            for fixed_iterations=4. anchor=0.001 and smoothness=0.01 penalize
            corrections and neighbour differences scaled by max_strain.
            scales=(4, 2, 1) ties increments within connected tiles for
            coarse_iterations=2 per coarse level. iterations includes these
            steps. adaptive=True scales penalties up to max_regularization=4
            at weakly constrained sites. Use scales=(1,), adaptive=False for
            uniform single-resolution fitting. refine_orientation=False by
            default. If enabled, only after a full-resolution strain plateau,
            fit six strains and three sample-frame rotation components with
            frozen occupancy for orientation_iterations=4 more steps. Limit
            the total rotation to max_rotation_deg=0.05. rotation_anchor and
            rotation_smoothness are scaled by the squared angular bound.
            Supply sigma_deg and symmetry (proper crystal rotations) together
            for angular edge weights. After the fixed-shape phase, voxel_patience=2
            consecutive full updates must meet voxel_strain_tol=1.e-5 (P95
            across active voxels of the largest component change per voxel),
            voxel_relative_tol=1.e-4 (fixed training error change) and
            voxel_occupancy_tol=0.005 (maximum absolute occupancy change)
            to stop on a plateau. See voxel['stop_reason'] before interpreting
            voxel['status'], which includes the validation decision.
    Returns:
        dict: DS updates strain matrices on original labels for accepted grains.
            eps_sample_original stores the input sample-frame strain, recovered
            from crystal strain or lattice matrices where available. eps_sample
            replaces it only at strain_updated sites. Missing strain stays NaN.
            Labels are shared. Joint updates replace U on a copy, record
            rotation_rad and invalidate cached orientation colours and angles.
            Final voxel reports include local sensitivity estimates and per-HKL
            validation errors at the published occupancy. Each report has independent
            shape_accepted and strain_accepted flags. status refers to strain.
            candidate and history contain diagnostic trials, including rejected
            estimates. best_iteration indexes affine history. With voxel
            refinement enabled, voxel['history'] contains scalar diagnostics
            and voxel['best_iteration'] indexes the separate voxel stage.
            Both stages rank trials using fixed training profiles. The
            converged flag describes the affine fit. Coefficients remain
            affine even when stage='voxel'. Use strain for the final field.
            Shape-only acceptance updates occupancy and tomo_labels, leaving
            DS unchanged. For accepted strains, grains[gid] carries the continuous
            shape, indices, U and UB including the halo. Coefficient rows are
            centre, X and Y per radius in xx, yy, zz, xy, xz, yz order.
            tomo_labels reports only unique support at 0.5. NaN occupancy means
            unevaluated. Neither input files nor original map arrays are changed.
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
    if voxel_refinement and subgrain_size is not None:
        raise ValueError('Select either voxel or subgrain refinement')
    if voxel_options is not None and not voxel_refinement:
        raise ValueError('Set voxel_refinement=True to use voxel_options')
    linear = voxel_options is not None and 'tomography' in voxel_options
    control = linear or (voxel_options is not None and 'control_spacing' in voxel_options)
    cfg = None
    if control:
        cfg = tomography.settings(voxel_options) if linear else controls.settings(voxel_options)
    if voxel_refinement and not control:
        cfg = voxel.settings(voxel_options)
    schedule = merge.affine_schedule(merge_options, max_outer)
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
    for gid in ids:
        rows = peaks[peaks[:, 0] == gid]
        if not len(rows):
            results[gid] = dict(status='no_events', strain_status='no_events', shape_status='no_events',
                                strain_accepted=False, shape_accepted=False, history=[], converged=False,
                                stop_reason='no_events')
            continue
        states.append(_grain(DS, gid, ids, B0, unit, halo, rows, geometry, y0_um, window))
    if not states:
        result = _output(DS, states, results, np.empty((0, 3), dtype=int))
        if tmap_file is not None:
            _save_tmap(tmap_file, result, phase_str, cell, B0, 0, 'final', keep_iterations)
        return result
    for state in states:
        if assignment == 'confidence':
            state['match_sigma'] = sig
        if voxel_refinement:
            state['reopen_fraction'] = cfg['reopen_fraction']
            if control:
                state['radial_start'] = linear or cfg['radial_iterations'] > 0
                if cfg.get('test_every') is not None:
                    state['test_every'] = cfg['test_every']
    pairs = _split(states, holdout_every)
    if verbose:
        logging.info('Matching window (um, deg, pixel) %s, assignment %s, clean holdout %s',
                     window, assignment, clean_holdout)
    reserved = _match(states, sparse_cuda_dict, window, sparse_dty_unit, assignment, None, clean_holdout)
    for state in states:
        _baseline(state, config, window, backend)
        del state['validation']
    history = []
    affine_args = dict(config=config, window=window, backend=backend, bound=max_strain,
                       penalty=gradient_penalty, iterations=max_inner, tolerance=strain_tol,
                       condition_limit=max_condition, relaxation=relaxation, max_backtracks=max_backtracks)
    for iteration in range(max_outer):
        if not any(s['status'] == 'pending' and not s.get('stable') and not s.get('voxel_ready') for s in states):
            break
        if iteration:
            _match(states, sparse_cuda_dict, window, sparse_dty_unit, assignment, reserved)
        for state in states:
            if state['status'] != 'pending' or state.get('stable') or state.get('voxel_ready'):
                continue
            info, reason = None, None
            if iteration < len(schedule) and not state.get('merge_stopped'):
                info, reason = _merged_start(state, schedule[iteration], affine_args)
            if info is None:
                info = _iteration(state, **affine_args)
                if reason is not None:
                    state['merge_stopped'] = True
                    info['merge_stop'] = reason
            info['iteration'] = iteration+1
            state['history'].append(info)
            if 'merge_scale' not in info:
                _track(state, info, backend, strain_tol, occupancy_tol, relative_tol, plateau_strain_tol, patience)
            if voxel_refinement:
                state['voxel_ready'] = voxel.ready(state, cfg, plateau_strain_tol, patience)
                info['voxel_ready'] = state['voxel_ready']
            if verbose:
                _log_step(state, info)
        support = np.zeros(np.shape(DS['labels']), dtype=np.int32)
        for state in states:
            support[state['grain']['mask']] += state['occupancy'] >= 0.5
        history.append(dict(iteration=iteration+1, overlap=int((support > 1).sum()),
                            volume=sum(float(s['occupancy'].sum()) for s in states)))
        if tmap_file is not None:
            _save_tmap(tmap_file, _iteration_map(DS, states), phase_str, cell, B0,
                       iteration+1, 'affine', keep_iterations)
    completed = len(history)
    for state in states:
        _restore_best(state)
    if subgrain_size is not None and any(s.get('stable') for s in states):
        # Restore the ownership appropriate to the selected affine fields.
        _match(states, sparse_cuda_dict, window, sparse_dty_unit, assignment, reserved, reopen=False)
        for state in states:
            if state.get('stable'):
                state['affine'] = dict(state)
                info = _iteration(state, config, window, backend, max_strain, subgrain_penalty,
                                  max_inner, strain_tol, max_condition, relaxation, 0, subgrain_size)
                info['iteration'] = len(history)+1
                state['history'].append(info)
                if verbose:
                    _log_step(state, info)
        completed += 1
        if tmap_file is not None:
            _save_tmap(tmap_file, _iteration_map(DS, states), phase_str, cell, B0,
                       completed, 'subgrain', keep_iterations)
    if voxel_refinement:
        def checkpoint(work, index):
            _save_tmap(tmap_file, _iteration_map(DS, work), phase_str, cell, B0,
                       completed+index, checkpoint_stage, keep_iterations)
        checkpoint_stage = 'control' if control else 'voxel'
        if linear:
            checkpoint_stage = 'tomography'

    if control:
        completed += _control_pass(states, results, cfg, window, backend, max_strain, max_backtracks,
                                   verbose, checkpoint if tmap_file is not None else None)
    elif voxel_refinement:
        completed += _voxel_pass(states, cfg, config, window, backend, max_strain, relaxation, max_backtracks,
                                 sparse_cuda_dict, sparse_dty_unit, assignment, reserved, verbose,
                                 checkpoint if tmap_file is not None else None)
        if cfg['refine_orientation']:
            def joint_checkpoint(work, index):
                _save_tmap(tmap_file, _iteration_map(DS, work), phase_str, cell, B0,
                           completed+index, 'joint', keep_iterations)

            completed += _joint_pass(states, cfg, window, backend, max_strain, max_backtracks, verbose,
                                     joint_checkpoint if tmap_file is not None else None)
    for state in states:
        gid = state['gid']
        info = results[gid] if control else _report(state, window, backend)
        if voxel_refinement:
            if not control:
                _validate_voxel(state, info, window, backend)
            if not control and cfg['refine_orientation']:
                _validate_joint(state, info, window, backend)
            _diagnostics(state, info, cfg, backend)
            if 'test_data' in state:
                _test_scores(state, info, backend)
            if verbose:
                log = info['voxel']
                logging.info('Grain %s voxel %s, stop %s, step %s, held error affine %s voxel %s', gid,
                             log['status'], log['stop_reason'], log.get('best_iteration'),
                             log.get('affine_held'), log.get('held_after'))
                logging.info('Grain %s selected %s, orientation %s, held profiles improved %s',
                             gid, info.get('stage') if info['strain_accepted'] else 'original',
                             info.get('orientation', {}).get('status', 'disabled'),
                             info.get('validation', {}).get('improved_fraction'))
        results[gid] = info
        if verbose:
            logging.info('Grain %s shape %s, strain %s, stop %s, best iteration %s',
                         gid, info['shape_status'], info['strain_status'], info['stop_reason'],
                         info.get('best_iteration'))
    result = _output(DS, states, results, pairs)
    result['history'] = history
    if tmap_file is not None:
        _save_tmap(tmap_file, result, phase_str, cell, B0, completed, 'final', keep_iterations)
    return result
