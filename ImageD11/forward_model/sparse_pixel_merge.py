"""Reciprocal-space bins for sparse scanning diffraction observations."""
from __future__ import division

import numpy as np

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


def _widths(method, tol_g, tol_radial, tol_transverse):
    if method == 'gxyz':
        if tol_g is None or tol_radial is not None or tol_transverse is not None:
            raise ValueError('Supply tol_g only for Cartesian merging.')
        widths = np.broadcast_to(np.asarray(tol_g, dtype=float), (3,))
    elif method == 'radial':
        if tol_radial is None or tol_transverse is None or tol_g is not None:
            raise ValueError('Supply tol_radial and tol_transverse for radial merging.')
        widths = np.r_[float(tol_radial), np.broadcast_to(tol_transverse, (2,))].astype(float)
    else:
        raise ValueError("method must be 'gxyz' or 'radial'.")
    if not np.isfinite(widths).all() or np.any(widths <= 0.):
        raise ValueError('Bin widths must be finite and positive.')
    return widths


def _basis(reference):
    """Rows project delta g onto fractional radial and transverse coordinates."""
    g = np.asarray(reference, dtype=float)
    if g.shape != (3,) or not np.isfinite(g).all() or not np.linalg.norm(g):
        raise ValueError('Expected one finite nonzero reference vector per reflection.')
    radial = g/np.linalg.norm(g)
    transverse = np.cross(radial, np.eye(3)[np.argmin(abs(radial))])
    transverse /= np.linalg.norm(transverse)
    return np.vstack((radial, transverse, np.cross(radial, transverse)))/np.linalg.norm(g)


def _bins(coords, widths, keys):
    """Return original row indices sorted by bin and CSR offsets."""
    scaled = np.floor(coords/widths + 0.5)
    if not np.isfinite(scaled).all() or np.any(abs(scaled) >= 2.**63):
        raise ValueError('Invalid reciprocal coordinates or bin width too small.')
    columns = list(keys) + list(scaled.astype(np.int64).T)
    order = np.lexsort(tuple(columns[::-1]))
    changed = np.zeros(max(0, len(order)-1), dtype=bool)
    for column in columns:
        sorted_values = column[order]
        changed |= sorted_values[1:] != sorted_values[:-1]
    if not len(order):
        return order, np.array([0], dtype=np.int64)
    return order, np.r_[0, np.flatnonzero(changed)+1, len(order)]


def _column(data, names, n):
    for key in names:
        if key in data:
            values = np.asarray(data[key])
            if values.shape != (n,) or not np.isfinite(values).all():
                raise ValueError('Expected one finite {} per pixel.'.format(key))
            return values
    raise ValueError('Missing per-pixel {}.'.format(names[0]))


def merge_sparse_pixels(sparse_cuda_dict, method='gxyz', tol_g=None, g_reference=None,
                        tol_radial=None, tol_transverse=None, merge_dty=False, return_indices=True):
    """Bin pixels without changing the original sparse dictionary.
    Args:
        sparse_cuda_dict: Per-pixel gxyz (N, 3), intensities, dty_positions,
            rot_angles, cols and rows. Use compute_gxyz_gpu with keep_derived=True.
            The dty output retains input units (mm for compute_gxyz_gpu).
            Optional grain_id, h, k, l, branch, phase_id, scan_id and partition
            columns are exact grouping keys. Supply these for assigned data.
        method: 'gxyz' for Cartesian bins or 'radial' for one reflection.
        tol_g: Cartesian bin widths, scalar or three values in inverse Angstrom.
        g_reference: One fixed sample-frame G vector for radial binning.
        tol_radial: Fractional radial bin width relative to |g_reference|.
        tol_transverse: One or two fractional transverse widths.
        merge_dty: Must be False. Translation rays remain separate.
        return_indices: Keep original indices and CSR offsets for each bin.
    Returns:
        Dictionary of summed, mean and maximum intensity, pixel count, weighted
        centroids, G covariance and optional reversible membership. Bins have
        fixed edges, so close points on opposite sides can remain separate.
    """
    if merge_dty:
        raise ValueError('Merging across dty would mix distinct projection rays.')
    data = sparse_cuda_dict
    widths = _widths(method, tol_g, tol_radial, tol_transverse)
    if 'gxyz' in data:
        g = np.asarray(data['gxyz'], dtype=float)
    elif all(key in data for key in ('gx', 'gy', 'gz')):
        g = np.column_stack([data[key] for key in ('gx', 'gy', 'gz')]).astype(float)
    else:
        raise ValueError('Supply gxyz or compute_gxyz_gpu(..., keep_derived=True).')
    if g.ndim != 2 or g.shape[1] != 3:
        raise ValueError('Expected gxyz with shape (N, 3).')
    n = len(g)
    intensity = _column(data, ('intensities', 'intensity'), n).astype(float)
    if np.any(intensity < 0.):
        raise ValueError('Expected non-negative intensities.')
    dty = _column(data, ('dty_positions', 'dty'), n)
    omega = _column(data, ('rot_angles', 'omega'), n).astype(float)
    fc = _column(data, ('cols', 'dety', 'det_pixel_y'), n)
    sc = _column(data, ('rows', 'detz', 'det_pixel_z'), n)
    names = ('grain_id', 'h', 'k', 'l', 'branch', 'phase_id', 'scan_id', 'partition')
    labels = dict((key, _column(data, (key,), n)) for key in names if key in data)
    if method == 'radial':
        axes = _basis(g_reference)
        coords = np.dot(g-g_reference, axes.T)
    else:
        coords = g
    order, offsets = _bins(coords, widths, [dty]+[labels[k] for k in names if k in labels])
    starts = offsets[:-1]
    count = np.diff(offsets)
    first = order[starts]

    def total(values):
        return np.add.reduceat(values[order], starts)

    sums = total(intensity)
    weights = np.where(np.repeat(sums == 0., count), 1., intensity[order])
    weights /= np.repeat(np.where(sums == 0., count, sums), count)

    def average(values):
        return np.add.reduceat(values[order]*weights, starts)

    centre = np.column_stack([average(v) for v in g.T])
    delta = g[order] - np.repeat(centre, count, axis=0)
    covariance = np.empty((len(count), 3, 3))
    for i in range(3):
        for j in range(i, 3):
            value = np.add.reduceat(weights*delta[:, i]*delta[:, j], starts)
            covariance[:, i, j] = covariance[:, j, i] = value
    angle = np.radians(omega)
    mean_omega = np.degrees(np.arctan2(average(np.sin(angle)), average(np.cos(angle))))
    result = dict(dty=dty[first], omega=mean_omega, dety=average(fc), detz=average(sc),
                  gxyz=centre, cov_g=covariance, nr_pixels=count, sum_intensity=sums,
                  mean_intensity=sums/count, max_intensity=np.maximum.reduceat(intensity[order], starts))
    result.update(zip(('gx', 'gy', 'gz'), centre.T))
    for key in labels:
        result[key] = labels[key][first]
    if 'confidence' in data:
        result['confidence'] = total(_column(data, ('confidence',), n))/count
    if return_indices:
        result.update(pixel_indices=order, pixel_offsets=offsets)
    return result


def get_merged_pixel_members(merged, index):
    """Return original sparse row indices for one merged observation."""
    offsets = merged['pixel_offsets']
    if not 0 <= index < len(offsets)-1:
        raise IndexError('Merged pixel index outside table.')
    return merged['pixel_indices'][offsets[index]:offsets[index+1]]


def affine_schedule(options, max_outer):
    """Build optional coarse-to-fine bin widths, reserving raw affine iterations."""
    if options is None:
        return []
    defaults = dict(method='radial', scales=(2., 1.), iterations=(3, 2),
                    tol_g=None, tol_radial=None, tol_transverse=None)
    if not isinstance(options, dict) or set(options).difference(defaults):
        raise ValueError('Expected a dictionary of supported merge_options.')
    defaults.update(options)
    method = defaults['method']
    if method not in ('radial', 'gxyz'):
        raise ValueError('Unknown reciprocal-space merging method.')
    scales = np.asarray(defaults['scales'], dtype=float)
    counts = np.asarray(defaults['iterations'])
    if (scales.ndim != 1 or not len(scales) or not np.isfinite(scales).all()
            or np.any(scales <= 0.) or np.any(np.diff(scales) >= 0.)
            or counts.shape != scales.shape or counts.dtype.kind not in 'iu' or np.any(counts < 1)):
        raise ValueError('Use decreasing positive scales and one positive iteration count per scale.')
    if sum(int(c) for c in counts) >= max_outer:
        raise ValueError('Reserve at least one unmerged affine iteration in max_outer.')
    widths = None
    tolerances = [defaults[k] for k in ('tol_g', 'tol_radial', 'tol_transverse')]
    if any(v is not None for v in tolerances):
        widths = _widths(method, *tolerances)
    return [(method, widths, scale) for scale in np.repeat(scales, counts.astype(np.intp))]


def _sample_g(obs, events, geom):
    """Invert the strain projector at each assigned event's nominal beam crossing."""
    angle = np.radians(obs[:, 1])
    c, s = np.cos(angle), np.sin(angle)
    rx, ry, rz, x, y = events[:, 3:8].T
    origin = np.column_stack((rx*c-ry*s, rx*s+ry*c-x*s-y*c, rz))
    axes = geom[9:18].reshape(3, 3)
    offsets = (obs[:, 2:4]-geom[22:24])/geom[24:26]
    ray = geom[19:22] + np.dot(offsets, axes[:, 1:].T) - origin
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    ray[:, 0] -= 1.
    gx, gy, gz = ray.T
    return np.dot(np.column_stack((c*gx+s*gy, c*gy-s*gx, gz)), geom[:9].reshape(3, 3))/geom[18]


def _profile_widths(obs, event, geom, axes, sigma):
    """Propagate rocking and detector sigmas through the local inverse projection."""
    probe = np.tile(obs[:4], (6, 1))
    probe[:3, 1:] += np.diag(sigma)
    probe[3:, 1:] -= np.diag(sigma)
    g = _sample_g(probe, np.tile(event, (6, 1)), geom)
    return np.linalg.norm(np.dot((g[:3]-g[3:])*0.5, axes.T), axis=0)


def merge_profile(rows, state, select, config, level):
    """Compress one training HKL/branch, preserving each translation ray.
    Args:
        rows: Matched dty, omega, fc, sc, intensity, event ID and optional confidence.
        state: Current grain including event geometry and ownership.
        select: Predicted event indices for this reflection.
        config: Profile sigmas, window and frame width.
        level: Method, optional base widths and scale for this affine iteration.
    Returns:
        Observations with effective widths and amplitude, mean intensities and
        masses. Multiplying a mean by its mass gives the weighted bin integral.
    """
    method, widths, scale = level
    geom = state['geom']
    index = select[len(select)//2]
    reference = state['events'][index]
    axes = _basis(reference[:3]) if method == 'radial' else np.eye(3)
    sigma = config[1:4]
    if widths is None:
        widths = _profile_widths(state['coords'][index], reference, geom, axes, sigma)
    if not np.isfinite(widths).all() or np.any(widths <= 0.):
        raise ValueError('Degenerate reciprocal-space width. Supply explicit tolerances.')
    coords = np.empty((len(rows), 3))
    for start in range(0, len(rows), 65536):
        part = slice(start, start+65536)
        events = state['events'][rows[part, 5].astype(np.int64)]
        g = _sample_g(rows[part], events, geom)
        coords[part] = np.dot(g-reference[:3], axes.T)
    order, offsets = _bins(coords, widths*scale, [rows[:, 0]])
    starts = offsets[:-1]
    weight = rows[:, 6] if 'match_sigma' in state else np.ones(len(rows))

    def original():
        observations = np.empty((len(rows), 8))
        observations[:, :4] = rows[:, :4]
        observations[:, 4:] = np.r_[sigma, 1.]
        return observations, rows[:, 4], weight

    if len(starts) < 3 or len(starts) == len(rows):
        return original()
    mass = np.add.reduceat(weight[order], starts)
    if np.any(mass <= 0.):
        return original()
    counts = np.diff(offsets)
    fractions = weight[order]/np.repeat(mass, counts)
    mean = np.add.reduceat(rows[order, 4]*fractions, starts)
    if np.ptp(mean) == 0.:
        return original()
    # The quadrature centre depends on sampling and confidence, never intensity.
    positions = rows[order, 1:4].copy()
    anchor = positions[0, 0]
    positions[:, 0] = anchor + (positions[:, 0]-anchor+180.) % 360. - 180.
    centre = np.add.reduceat(positions*fractions[:, None], starts, axis=0)
    delta = positions-np.repeat(centre, counts, axis=0)
    variance = np.add.reduceat(delta**2*fractions[:, None], starts, axis=0)
    # Keep broad bins at full resolution without undoing an entire reflection.
    broad = np.any(variance > sigma**2, axis=1)
    effective = np.sqrt(sigma**2+variance)
    amplitude = np.prod(sigma/effective, axis=1)
    if config[6] > 0.:
        # The normalized rocking Gaussian is already integrated over the frame.
        amplitude *= effective[:, 0]/sigma[0]
    obs = np.column_stack((rows[order[starts], 0], centre, effective, amplitude))
    if np.any(broad):
        ids = order[np.repeat(broad, counts)]
        extra = np.empty((len(ids), 8))
        extra[:, :4] = rows[ids, :4]
        extra[:, 4:] = np.r_[sigma, 1.]
        obs = np.vstack((obs[~broad], extra))
        mean = np.r_[mean[~broad], rows[ids, 4]]
        mass = np.r_[mass[~broad], weight[ids]]
    return obs, mean, mass
