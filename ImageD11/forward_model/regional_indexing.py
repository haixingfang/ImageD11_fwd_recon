"""Choose and score adaptive regional voxel masks for sparse-pixel indexing."""

__author__ = "Haixing Fang"
__email__ = "haixingfang868@gmail.com"

import logging
from numbers import Integral

import numpy as np
from scipy.ndimage import binary_dilation


DEFAULT_REGIONAL_TILE_SIZE = 16


def _tile_size(value):
    """Return the tile width in voxels or None for the fixed mask."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 4:
        raise ValueError('regional_tile_size must be an integer of at least four voxels or None.')
    return int(value)


def score_adaptive_region(DS, region_mask, seed_yx, orientation_batches, score, tile_size,
                          min_completeness, verbose=0):
    """Score successive disjoint groups of voxels within the fixed search region.
    Args:
        DS: Grain map before this seed, or None.
        region_mask: Boolean search domain, shape (1, ny, nx).
        seed_yx: Seed indices in the slice, in (y, x) order.
        orientation_batches: Original sequence of candidate U arrays.
        score: Called with Us, DS and voxel_mask, returning DS and regional scores.
        tile_size: Tile width in voxels.
        min_completeness: Minimum candidate completeness that triggers expansion.
        verbose: Logging level.
    Returns:
        DS: Grain map updated in fully scored tiles, with the original batch-major label ordering.
    """
    region_mask = np.asarray(region_mask, dtype=bool)
    if region_mask.ndim != 3 or region_mask.shape[0] != 1:
        raise ValueError('Adaptive regional indexing requires one (y, x) slice.')
    tile_size = _tile_size(tile_size)
    region = region_mask[0]
    yy, xx = np.nonzero(region)
    if not yy.size:
        return DS
    y, x = seed_yx
    iy = (np.arange(region.shape[0]) - y + tile_size//2)//tile_size
    ix = (np.arange(region.shape[1]) - x + tile_size//2)//tile_size
    nr_tx = ix[-1] - ix[0] + 1
    tiles = (iy[:, None] - iy[0])*nr_tx + (ix[None, :] - ix[0])
    nr_tiles = (iy[-1] - iy[0] + 1)*nr_tx

    core = (np.abs(iy[:, None]) <= 1) & (np.abs(ix[None, :]) <= 1)
    pending = region & core
    outside = ~pending[yy, xx]
    y_out, x_out = yy[outside], xx[outside]
    stride = max(1, tile_size//4)
    probes = ((y_out - y) % stride == 0) & ((x_out - x) % stride == 0)
    pending[y_out[probes], x_out[probes]] = True
    # Include a probe in each occupied tile, even if a narrow mask misses the grid.
    _, representatives = np.unique(tiles[yy, xx], return_index=True)
    pending[yy[representatives], xx[representatives]] = True

    # The scorer writes in place. Save only the original values at scout voxels
    # so tiles left partly scored can keep their pre-seed state.
    probe_y, probe_x = np.where(pending & ~core)
    voxel_keys = ('labels', 'completeness', 'intensity', 'nuniq', 'U', 'B')
    previous = {}
    if DS is not None:
        previous = {key: DS[key][0, probe_y, probe_x] for key in voxel_keys if key in DS}

    visited = np.zeros_like(region)
    support = np.zeros_like(region)
    accepted = np.zeros((len(orientation_batches),) + region.shape, dtype=bool)
    label_start = -1 if DS is None else int(np.max(DS['labels']))
    near = np.ones((3, 3), dtype=bool)
    wave = 0
    while np.any(pending):
        wave += 1
        if verbose >= 0:
            logging.info('Adaptive regional wave {}: scoring {} voxels.'.format(wave, np.count_nonzero(pending)))
        visited |= pending
        for k, Us in enumerate(orientation_batches):
            DS, rows = score(Us, DS=DS, voxel_mask=pending[np.newaxis, ...])
            if rows is None:
                raise RuntimeError('Regional scoring returned no voxel results.')
            valid = (rows[:, 5] > 0) & (rows[:, 6] > 0)
            iy_rows = rows[valid, 1].astype(int)
            ix_rows = rows[valid, 0].astype(int)
            accepted[k, iy_rows, ix_rows] = rows[valid, 8] == 1
            good = rows[valid, 6]/rows[valid, 5] >= min_completeness
            support[iy_rows[good], ix_rows[good]] = True

        remaining = region & ~visited
        if not np.any(remaining):
            break
        if not np.any(support):
            pending = remaining
            if verbose >= 0:
                logging.info('No adaptive support found. Scoring the rest of the fixed region.')
            continue
        frontier = binary_dilation(support, structure=near) & remaining
        active_tiles = np.zeros(nr_tiles, dtype=bool)
        active_tiles[tiles[support | frontier]] = True
        pending = remaining & active_tiles[tiles]
        if wave >= 4 and np.any(pending):
            pending = remaining
            if verbose >= 0:
                logging.info('Adaptive frontier stayed active. Finishing the fixed region in one wave.')

    partial_tiles = np.zeros(nr_tiles, dtype=bool)
    partial_tiles[tiles[remaining]] = True
    discard = partial_tiles[tiles[probe_y, probe_x]]
    if np.any(discard):
        drop_y, drop_x = probe_y[discard], probe_x[discard]
        nr_discarded = np.count_nonzero(np.any(accepted[:, drop_y, drop_x], axis=0))
        for key in voxel_keys:
            if key in previous:
                DS[key][0, drop_y, drop_x] = previous[key][discard]
            elif key in DS:
                DS[key][0, drop_y, drop_x] = -1 if key == 'labels' else np.nan
        accepted[:, drop_y, drop_x] = False
        if verbose >= 0 and nr_discarded:
            logging.info('Discarded {} probe-only voxel updates in partially scored tiles.'.format(nr_discarded))

    # Labels are subsequently used to order merging. Replay only the accepted
    # label assignments, in orientation-batch and then (y, x) order.
    labels = DS['labels'][0]
    for changes in accepted:
        n_changed = np.count_nonzero(changes)
        labels[changes] = label_start + 1 + np.arange(n_changed)
        label_start += n_changed
    if verbose >= 0:
        logging.info('Adaptive regional indexing: {} / {} reference voxels scored in {} waves.'.format(
            np.count_nonzero(visited), yy.size, wave))
    return DS
