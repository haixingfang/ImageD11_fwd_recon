"""Alternate sparse diffraction tomography and in-plane strain-field refinement."""
from __future__ import division

import logging

import numpy as np
from scipy import ndimage

from ImageD11.forward_model import cuda_forward_strain as strain
from ImageD11.forward_model import cuda_sparse_tomo as tomo
from ImageD11.forward_model import cuda_tomo_refinement as morphology
from ImageD11.forward_model import strain_profiles as profiles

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
    return profiles.project(state['events'], state['ids'], profiles.inverse_stretch(state['field']),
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


def _match(states, sparse, window, unit, assignment, reserved):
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
    matches, layout, dty = tomo._prepare_matches(columns, sparse, dt, dw, radius, unit, 200000)
    rots, starts = layout[2], layout[4]
    dt_um = dty*strain._unit_to_mm(unit)*1000.
    frozen = []
    rows = [[[], []] for s in states]
    conflicts = np.zeros(len(states), dtype=np.int64)
    for pixels, idx, ambiguous in matches:
        if reserved is not None:
            # A validation pixel cannot later train a different reflection or grain.
            pos = np.searchsorted(reserved, pixels)
            keep = (pos == len(reserved))
            keep[~keep] = reserved[pos[~keep]] != pixels[~keep]
            keep &= ~held[idx]
            pixels, idx, ambiguous = pixels[keep], idx[keep], ambiguous[keep]
        else:
            frozen.append(pixels[held[idx]])
        owner = np.searchsorted(offsets[1:], idx, side='right')
        conflicts += np.bincount(owner[ambiguous], minlength=len(states))
        frame = np.searchsorted(starts, pixels, side='right') - 1
        data = np.column_stack((dt_um[frame], rots[frame], sparse['cols'][pixels],
                                sparse['rows'][pixels], sparse['intensities'][pixels], idx-offsets[owner]))
        if not np.isfinite(data).all() or np.any(data[:, 4] < 0):
            raise ValueError('Check sparse intensities and frame coordinates')
        for i in np.unique(owner):
            mask = owner == i
            if assignment == 'exclusive':
                mask &= ~ambiguous
            for k in range(2 if reserved is None else 1):
                use = mask & (held[idx] == k)
                if use.any():
                    rows[i][k].append(data[use])
    for state, pieces, count in zip(states, rows, conflicts):
        state['ambiguous'] = int(count)
        current = np.vstack(pieces[0]) if pieces[0] else np.empty((0, 6))
        if state.get('stable') and not np.array_equal(current, state['train']):
            state['stable'] = False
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
    offset = 0
    for label, a, b in zip(labels, starts, np.r_[starts[1:], len(rows)]):
        values = rows[order[a:b], :5]
        if len(values) < 3 or np.ptp(values[:, 4]) == 0.:
            continue
        select = events[bounds[label]:bounds[label+1]]
        dty = coord[select, 0]
        left = np.searchsorted(dty, values[:, 0]-window[0])
        right = np.searchsorted(dty, values[:, 0]+window[0], side='right')
        limits.append(np.column_stack((left, right))+offset)
        samples.append(values)
        counts.append(len(values))
        indices.append(select)
        keys.append(state['hkle'][label])
        offset += len(select)
    if not indices:
        return None
    use = np.concatenate(indices)
    sample = np.vstack(samples)
    group = np.repeat(np.arange(len(counts)), counts)
    measured = strain._normalise(sample[:, 4], group, np.asarray(counts))
    return dict(obs=np.ascontiguousarray(sample[:, :4]), measured=measured, raw=sample[:, 4],
                group=group, cuts=np.r_[0, np.cumsum(counts)], hkle=np.asarray(keys),
                limits=np.vstack(limits).astype(np.int32), config=config,
                initial=coord[use], ids=state['ids'][use], events=state['events'][use], geom=state['geom'])


def _distance(data, values):
    norm = strain._normalise(values, data['group'], np.diff(data['cuts']))
    error = np.bincount(data['group'], weights=(norm-data['measured'])**2)
    error[np.bincount(data['group'], weights=norm**2) < 0.5] = 4.
    return error.mean()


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
    return dict(ray=ray, group=np.asarray(owner), dty_um=np.concatenate(dty),
                measured=np.bincount(ray, weights=data['raw']), hkle=data['hkle'])


def _sinogram_loss(rays, values):
    """Use only observed rays. Each reflection has an independent positive scale."""
    p = np.bincount(rays['ray'], weights=values)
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
    return np.mean(1.-dot/scale), slope[rays['ray']]/len(a)


def _shape_step(model, field, occupancy, relaxation):
    rays = _rays(model.data)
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


def _score(state, rows, config, window, backend):
    data = _prepare(state, rows, config, window)
    if data is None:
        return None
    model = profiles.ProfileModel(data, state['basis'], backend)
    try:
        values = model.evaluate(state['field'], state['occupancy'])[0]
        return _distance(data, values), len(data['obs']), len(data['cuts'])-1
    finally:
        model.close()


def _iteration(state, config, window, backend, bound, penalty, iterations, tolerance,
               condition_limit, relaxation, subgrain_size=None):
    data = _prepare(state, state['train'], config, window)
    if data is None:
        return dict(status='insufficient_data')
    old = state['occupancy']
    info = dict(nr_samples=len(data['obs']), nr_reflections=len(data['cuts'])-1,
                nr_ambiguous=state['ambiguous'])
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
    finally:
        model.close()
    info.update(solver)
    if solver['status'] == 'poor_conditioning' or (subgrain_size is not None and solver['status'] != 'converged'):
        return info
    if not solver['steps'] and np.array_equal(old, occupancy) and solver['status'] != 'converged':
        return info
    try:
        coords = profiles.project(state['events'], state['ids'], profiles.inverse_stretch(field),
                                  state['geom'])[0]
    except ValueError:
        info['status'] = 'invalid_projection'
        return info
    shift = _shifts(coords, state['coords'])
    info.update(max_shift=shift, volume=float(occupancy.sum()), nr_changed=int(np.count_nonzero(
        (occupancy >= 0.5) != (old >= 0.5))), occupancy_change=float(np.max(abs(occupancy-old))),
        strain_change=float(np.max(abs(field-state['field']))))
    if np.any(shift >= window):
        info['status'] = 'outside_window'
        return info
    state.update(occupancy=occupancy, field=field, coords=coords)
    if subgrain_size is None:
        state['coefficients'] = candidate
    else:
        state.update(offsets=candidate, subgrain_ids=region)
    info['applied'] = True
    return info

def _baseline(state, config, window, backend):
    state.update(reference_coords=state['coords'], reference_train=state['train'])
    if not len(state['train']) and not len(state['validation']):
        state['status'] = 'no_matches'
        return
    train = _score(state, state['train'], config, window, backend)
    if train is None:
        state['status'] = 'insufficient_data'
        return
    held = _score(state, state['validation'], config, window, backend)
    if held is None:
        state['status'] = 'no_holdout'
        return
    state.update(train_before=train[0], held_before=held[0], nr_samples=train[1],
                 nr_reflections=train[2], nr_holdout=held[2], nr_validation=held[1])


def _assess(state, config, window, backend):
    # Reuse original sample owners and windows even after rematching the training frames.
    fixed = dict(state, coords=state['reference_coords'])
    train = _score(fixed, state['reference_train'], config, window, backend)[0]
    held = _score(fixed, state['validation'], config, window, backend)[0]
    shift = _shifts(state['coords'], state['reference_coords'])
    status = 'ok'
    if not np.isfinite([train, held]).all() or train >= state['train_before']:
        status = 'training_not_improved'
    elif held > state['held_before']:
        status = 'validation_worse'
    elif np.any(shift >= window):
        status = 'outside_window'
    return dict(train_after=train, held_after=held, max_shift=shift, status=status)


def _output(DS, states, results, pairs):
    shape = np.shape(DS['labels'])
    out = dict(DS)
    for key in ('B', 'UB', 'UBI', 'eps_sample'):
        out[key] = np.array(DS[key], dtype=float, copy=True) if key in DS else np.full(shape+(3, 3), np.nan)
    counts = np.zeros(shape, dtype=np.int32)
    labels = np.full(shape, -1, dtype=np.int64)
    maximum = np.full(shape, np.nan, dtype=np.float32)
    for state in states:
        gid = state['gid']
        report = results[gid]
        if report['status'] != 'ok':
            continue
        grain = state['grain']
        inside = state['inside']
        w = state['occupancy']
        field = state['field']
        ub = np.matmul(profiles.inverse_stretch(field), grain['UB'])
        eps = profiles.tensors(field)
        mask = DS['labels'] == gid
        out['eps_sample'][mask] = eps[inside]
        out['UB'][mask] = ub[inside]
        out['UBI'][mask] = np.linalg.inv(ub[inside])
        out['B'][mask] = np.einsum('nji,njk->nik', grain['U'][inside], ub[inside])
        selected = grain['mask']
        counts[selected] += w >= 0.5
        labels[tuple(grain['indices_zyx'][w >= 0.5].T)] = gid
        maximum[selected] = np.fmax(maximum[selected], w)
        report.update(indices_zyx=grain['indices_zyx'], U=grain['U'], UB=ub, occupancy=w,
                      strain=field, coefficients=state['coefficients'], centre_mm=state['centre_mm'],
                      radius_mm=state['radius_mm'], volume=float(w.sum()), subgrain_ids=state.get('subgrain_ids'),
                      offsets=state.get('offsets'))
    labels[counts != 1] = -1
    return dict(DS=out, grains=results, occupancy=maximum, overlap_count=counts, history=[],
                tomo_labels=labels, held_hkls=pairs)


def refine_grainmap_strain(dset_file, phase_str, DS, sparse_cuda_dict, y0, sigma, window, max_strain,
                           grain_ids=None, dsmax=None, SF_normalized=None, B0=None,
                           sparse_dty_unit='um', frame_width=None, assignment='nearest',
                           holdout_every=4, max_outer=20, max_inner=8, halo=1, relaxation=0.25,
                           gradient_penalty=0.001, subgrain_size=None, subgrain_penalty=0.01,
                           strain_tol=1.e-6, occupancy_tol=0.01, max_condition=None,
                           backend='cuda', fwd_peaks=None, geometry=None, verbose=1):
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
        assignment: 'nearest' or 'exclusive' for ambiguous measured pixels.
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
    Returns:
        dict: DS updates strain matrices on original labels for accepted grains.
            Original U and labels are shared. grains[gid] carries the continuous
            shape, indices, U and UB including the halo. Coefficient rows are
            centre, X and Y per radius in xx, yy, zz, xy, xz, yz order.
            tomo_labels reports only unique support at 0.5. NaN occupancy means
            unevaluated. Neither input files nor original map arrays are changed.
    """
    sig = strain._positive_vector(sigma, 4, 'sigma')
    window = strain._positive_vector(window, 3, 'window')
    for name, value, minimum in (('max_outer', max_outer, 1), ('max_inner', max_inner, 1),
                                 ('halo', halo, 0), ('holdout_every', holdout_every, 2),
                                 ('subgrain_size', 2 if subgrain_size is None else subgrain_size, 2)):
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError('{} must be an integer >= {}'.format(name, minimum))
    if not 0 < max_strain < 1./3. or not 0 < relaxation <= 1. or window[1] > 180.:
        raise ValueError('Check max_strain, relaxation and omega window')
    if not np.isfinite([y0, strain_tol, occupancy_tol, gradient_penalty, subgrain_penalty]).all():
        raise ValueError('Nonfinite geometry or optimization setting')
    if min(strain_tol, occupancy_tol, subgrain_penalty) <= 0 or gradient_penalty < 0:
        raise ValueError('Check stopping thresholds and regularization')
    if max_condition is not None and not max_condition >= 1:
        raise ValueError('max_condition must be >= 1')
    if assignment not in ('nearest', 'exclusive') or backend not in ('cpu', 'cuda'):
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
    if B0 is None or geometry is None or frame_width is None:
        from ImageD11.sinograms import dataset
        ds = dataset.load(dset_file)
        if B0 is None:
            B0 = ds.get_phases_from_disk().unitcells[phase_str].B
        if geometry is None:
            from ImageD11 import parameters
            from ImageD11.forward_model import pars_conversion
            geometry = pars_conversion.convert_ImageD11pars2p(parameters.read_par_file(ds.parfile))
        if frame_width is None:
            frame_width = abs(ds.ostep)
    if not 0 <= frame_width <= 180:
        raise ValueError('frame_width must be in [0, 180] degrees')
    config = np.r_[sig, window[1:], float(frame_width)]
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
            results[gid] = dict(status='no_events')
            continue
        states.append(_grain(DS, gid, ids, B0, unit, halo, rows, geometry, y0_um, window))
    if not states:
        return _output(DS, states, results, np.empty((0, 3), dtype=int))
    pairs = _split(states, holdout_every)
    reserved = _match(states, sparse_cuda_dict, window, sparse_dty_unit, assignment, None)
    for state in states:
        _baseline(state, config, window, backend)
    history = []
    for iteration in range(max_outer):
        if not any(s['status'] == 'pending' and not s.get('stable') for s in states):
            break
        if iteration:
            _match(states, sparse_cuda_dict, window, sparse_dty_unit, assignment, reserved)
        for state in states:
            if state['status'] != 'pending' or state.get('stable'):
                continue
            info = _iteration(state, config, window, backend, max_strain,
                              gradient_penalty, max_inner, strain_tol, max_condition, relaxation)
            state['history'].append(info)
            if verbose:
                logging.info('Grain %s iteration %s: %s', state['gid'], iteration+1, info)
            if not info.get('applied'):
                state['status'] = info['status']
            elif (info['status'] == 'converged' and info['strain_change'] < strain_tol
                  and info['occupancy_change'] < occupancy_tol):
                state['stable'] = True
        support = np.zeros(np.shape(DS['labels']), dtype=np.int32)
        for state in states:
            support[state['grain']['mask']] += state['occupancy'] >= 0.5
        history.append(dict(iteration=iteration+1, overlap=int((support > 1).sum()),
                            volume=sum(float(s['occupancy'].sum()) for s in states)))
    if subgrain_size is not None and any(s.get('stable') for s in states):
        # Keep the final affine ownership for the nested subgrain comparison.
        for state in states:
            if state.get('stable'):
                state['affine'] = dict(state)
                info = _iteration(state, config, window, backend, max_strain, subgrain_penalty,
                                  max_inner, strain_tol, max_condition, relaxation, subgrain_size)
                state['history'].append(info)
                if verbose:
                    logging.info('Grain %s subgrain: %s', state['gid'], info)
    for state in states:
        gid = state['gid']
        info = dict(status=state['status'], history=state['history'], converged=state.get('stable', False))
        for key in ('nr_samples', 'nr_reflections', 'nr_holdout', 'nr_validation', 'train_before', 'held_before'):
            if key in state:
                info[key] = state[key]
        if state['status'] == 'pending':
            info.update(_assess(state, config, window, backend))
            if 'offsets' in state:
                affine = state['affine']
                base = _assess(affine, config, window, backend)
                info['affine_score'] = base
                if (info['status'] != 'ok' or info['held_after'] > base['held_after']
                        or info['train_after'] >= base['train_after']):
                    state.clear()
                    state.update(affine)
                    info.update(base)
            info['stage'] = 'subgrain' if 'offsets' in state else 'affine'
            if not info['converged']:
                info['status'] = 'iteration_limit'
        results[gid] = info
        if verbose:
            logging.info('Grain %s: %s', gid, info['status'])
    result = _output(DS, states, results, pairs)
    result['history'] = history
    return result
