# -*- coding: utf-8 -*-
# Author: Haixing Fang
# Email: haixingfang868@gmail.com
"""CPU tests for strain initialization and sparse selection, without CUDA."""
from __future__ import division

import copy
import unittest
import numpy as np
from ImageD11.forward_model import cuda_forward_strain as strain


def make_grain():
    """Create an off-center voxel in a full 1 by 5 by 5 map, in mm."""
    mask = np.zeros((1, 5, 5), dtype=bool)
    mask[0, 2, 3] = True
    ds = dict(U=np.tile(np.eye(3), (1, 5, 5, 1, 1)), mask=np.ones(mask.shape, dtype=bool),
              voxel_size=np.ones(3), labels=np.zeros(mask.shape, dtype=int),
              phase_ids=np.zeros(mask.shape, dtype=int))
    return ds, mask, strain.initialize_grain_strain(ds, mask, np.eye(3), voxel_size_unit='mm')


def make_sparse(legacy=False):
    """Create a three-translation, three-angle scan including empty frames."""
    counts = np.array([2, 0, 1, 3, 2, 1, 0, 2, 1], dtype=np.int64)
    starts = np.cumsum(counts) - counts
    offsets = starts[::3]
    relative = starts - np.repeat(offsets, 3)
    if legacy:
        relative = relative + counts
    n = int(counts.sum())
    return dict(rows=np.arange(n, dtype=np.uint16), cols=np.arange(n, dtype=np.uint16) + 10,
                intensities=np.arange(n, dtype=np.float32) + 0.25, nnzs=counts,
                nnzs_sum=relative, dty_indices=offsets, dtys=np.array([-1., 0., 1.]),
                rots=np.tile([0., 90., 180.], 3), nr_rot_per_dty=3,
                rot_start_each_dty=np.zeros(3))


class TestInitialization(unittest.TestCase):
    def test_zero_and_spatial_coordinates(self):
        ds, mask, grain = make_grain()
        np.testing.assert_array_equal(grain['strain'], np.zeros(6))
        np.testing.assert_allclose(grain['positions_mm'], [[1., 0., 0.]])
        np.testing.assert_array_equal(grain['indices_zyx'], [[0, 2, 3]])
        np.testing.assert_allclose(grain['UB'][0], np.eye(3))
        np.testing.assert_allclose(grain['bounding_box_mm'], [[0.5, -0.5, -0.5], [1.5, 0.5, 0.5]])

    def test_micrometre_units_and_offset(self):
        ds, mask, expected = make_grain()
        ds['voxel_size'] *= 1000
        actual = strain.initialize_grain_strain(ds, mask, np.eye(3), position_offset_mm=[2, 3, 4])
        np.testing.assert_allclose(actual['positions_mm'], expected['positions_mm'] + [2, 3, 4])

    def test_2d_and_anisotropic_sizes(self):
        ds, mask, unused = make_grain()
        for key in ('U', 'mask', 'labels', 'phase_ids'):
            ds[key] = ds[key][0]
        ds['voxel_size'] = [2, 3, 4]
        grain = strain.initialize_grain_strain(ds, mask[0], np.eye(3), voxel_size_unit='mm')
        np.testing.assert_allclose(grain['positions_mm'], [[4, 0, 0]])
        self.assertEqual(grain['mask'].shape, (1, 5, 5))

    def test_shear_convention_and_reciprocal_deformation(self):
        ds, mask, unused = make_grain()
        ds['U'][0, 2, 3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        values = np.array([0.001, -0.002, 0.003, 0.0004, 0.0005, 0.0006])
        b0 = np.diag([0.2, 0.3, 0.4])
        grain = strain.initialize_grain_strain(ds, mask, b0, values, voxel_size_unit='mm')
        self.assertAlmostEqual(grain['E_sample'][0, 1], values[3])
        f = np.dot(grain['stretch'], grain['U'][0])
        np.testing.assert_allclose(grain['UB'][0], np.dot(np.linalg.inv(f).T, b0))

    def test_initialization_does_not_mutate_or_alias_inputs(self):
        ds, mask, unused = make_grain()
        original = copy.deepcopy(ds)
        b0 = np.eye(3)
        values = np.zeros(6)
        grain = strain.initialize_grain_strain(ds, mask, b0, values, voxel_size_unit='mm')
        grain['U'][:] = 0
        grain['B0'][:] = 0
        grain['mask'][:] = False
        grain['strain'][:] = 1
        for key in ds:
            np.testing.assert_array_equal(ds[key], original[key])
        np.testing.assert_array_equal(b0, np.eye(3))
        np.testing.assert_array_equal(values, np.zeros(6))
        self.assertTrue(mask.any())

    def test_bad_strain_and_reference(self):
        ds, mask, unused = make_grain()
        for values in ([0]*5, [np.nan]*6, [-1, 0, 0, 0, 0, 0], [0, 0, 0, 2, 0, 0]):
            with self.assertRaises(ValueError):
                strain.strain_to_stretch(values)
        for b0 in (np.zeros((3, 3)), -np.eye(3), np.ones(3)):
            with self.assertRaises(ValueError):
                strain.initialize_grain_strain(ds, mask, b0)

    def test_bad_mask_rotation_and_labels(self):
        ds, mask, unused = make_grain()
        with self.assertRaises(ValueError):
            strain.initialize_grain_strain(ds, mask*2, np.eye(3))
        with self.assertRaises(ValueError):
            strain.initialize_grain_strain(ds, mask*0, np.eye(3))
        ds['U'][mask] = np.nan
        with self.assertRaises(ValueError):
            strain.initialize_grain_strain(ds, mask, np.eye(3))
        ds['U'][mask] = np.eye(3)
        mask[0, 2, 2] = True
        ds['labels'][0, 2, 2] = 1
        with self.assertRaises(ValueError):
            strain.initialize_grain_strain(ds, mask, np.eye(3))

    def test_scalar_voxel_size_and_phase_validation(self):
        ds, mask, expected = make_grain()
        ds['voxel_size'] = 1.0
        grain = strain.initialize_grain_strain(ds, mask, np.eye(3), voxel_size_unit='mm')
        np.testing.assert_allclose(grain['positions_mm'], expected['positions_mm'])
        mask[0, 2, 2] = True
        ds['phase_ids'][0, 2, 2] = 1
        with self.assertRaises(ValueError):
            strain.initialize_grain_strain(ds, mask, np.eye(3))


class TestSparseSelection(unittest.TestCase):
    def setUp(self):
        self.ds, self.mask, self.grain = make_grain()
        self.sparse = make_sparse()

    def extract(self, sparse=None, **kwargs):
        """Run selection with explicit mm geometry and point-angle exposures."""
        return strain.extract_grain_sparse_pixels(self.sparse if sparse is None else sparse,
            self.grain, beam_width=0.1, omega_half_width=0, dty_unit='mm', verbose=0, **kwargs)

    def test_frame_selection_and_offset_integrity(self):
        subset, info = self.extract(return_pixel_indices=True)
        expected_mask = np.array([False, True, False, True, False, True, False, False, False])
        np.testing.assert_array_equal(info['frame_mask'], expected_mask)
        np.testing.assert_array_equal(subset['nnzs'], [0, 0, 0, 3, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(info['source_pixel_indices'], [3, 4, 5, 8])
        np.testing.assert_array_equal(subset['dty_indices'], [0, 0, 4])
        np.testing.assert_array_equal(subset['nnzs_sum'], [0, 0, 0, 0, 3, 3, 0, 0, 0])
        np.testing.assert_array_equal(subset['intensities'], self.sparse['intensities'][[3, 4, 5, 8]])
        self.assertFalse(info['excluded_pixels_are_zeros'])
        strain._sparse_layout(subset)

    def test_legacy_offsets_are_normalized(self):
        expected, unused = self.extract()
        actual, info = self.extract(make_sparse(legacy=True))
        np.testing.assert_array_equal(actual['nnzs_sum'], expected['nnzs_sum'])
        self.assertEqual(info['input_offset_convention'], 'end')

    def test_unit_equivalence(self):
        expected, info = self.extract()
        sparse = copy.deepcopy(self.sparse)
        sparse['dtys'] *= 1000
        actual, actual_info = strain.extract_grain_sparse_pixels(sparse, self.grain, 100, 0, verbose=0)
        np.testing.assert_array_equal(actual_info['frame_mask'], info['frame_mask'])
        np.testing.assert_array_equal(actual['rows'], expected['rows'])

    def test_roi_union_has_no_duplicate_pixels(self):
        rois = [[3, 3, 5, 10, 20], [3, 4, 6, 10, 20]]
        subset, info = self.extract(detector_rois=rois, return_pixel_indices=True)
        np.testing.assert_array_equal(subset['rows'], [3, 4, 5])
        np.testing.assert_array_equal(info['source_pixel_indices'], [3, 4, 5])
        self.assertEqual(subset['intensities'].dtype, np.float32)

    def test_empty_roi_and_no_intersection(self):
        for kwargs in (dict(detector_rois=np.empty((0, 5))), dict(y0=100)):
            subset, info = self.extract(**kwargs)
            self.assertEqual(len(subset['rows']), 0)
            self.assertEqual(len(subset['nnzs']), len(self.sparse['nnzs']))
            strain._sparse_layout(subset)

    def test_empty_input_and_column_offsets(self):
        sparse = copy.deepcopy(self.sparse)
        for key in ('rows', 'cols', 'intensities'):
            sparse[key] = sparse[key][:0]
        for key in ('nnzs', 'nnzs_sum', 'dty_indices'):
            sparse[key][:] = 0
        sparse['dty_indices'] = sparse['dty_indices'][:, None]
        subset, info = self.extract(sparse, return_pixel_indices=True)
        self.assertEqual(subset['rows'].size, 0)
        self.assertEqual(info['source_pixel_indices'].size, 0)
        self.assertEqual(subset['dty_indices'].shape, (3,))
        strain._sparse_layout(subset)

    def test_actual_frame_dty_overrides_mean_dty(self):
        sparse = copy.deepcopy(self.sparse)
        sparse['dty_positions'] = np.repeat(sparse['dtys'], 3)
        sparse['dty_positions'][3] = 100
        subset, info = self.extract(sparse)
        self.assertFalse(info['frame_mask'][3])
        self.assertEqual(len(subset['dty_positions']), 9)

    def test_pixel_fields_and_dty_drift(self):
        sparse = copy.deepcopy(self.sparse)
        frame_ids = np.repeat(np.arange(9), sparse['nnzs'])
        sparse['dty_positions'] = np.repeat(sparse['dtys'], 3)[frame_ids]
        sparse['gxyz'] = np.arange(len(sparse['rows'])*3).reshape(-1, 3)
        sparse['ds'] = np.arange(len(sparse['rows']), dtype=float)
        sparse['rot_angles'] = sparse['rots'][frame_ids]
        sparse['custom_pixel'] = np.arange(len(sparse['rows']))
        sparse['dty_positions'][3:6] = [100, 0, 100]
        subset, info = self.extract(sparse, pixel_keys=['custom_pixel'], return_pixel_indices=True)
        for key in ('gxyz', 'ds', 'rot_angles', 'dty_positions', 'custom_pixel'):
            np.testing.assert_array_equal(subset[key], sparse[key][info['source_pixel_indices']])
        self.assertTrue(info['frame_mask'][3])

    def test_ambiguous_dty_positions_requires_explicit_kind(self):
        sparse = make_sparse()
        sparse['nnzs'] = np.ones(9, dtype=np.int64)
        sparse['nnzs_sum'] = np.tile(np.arange(3), 3)
        sparse['dty_indices'] = np.arange(0, 9, 3)
        for key in ('rows', 'cols', 'intensities'):
            sparse[key] = sparse[key][:9]
        sparse['dty_positions'] = np.repeat(sparse['dtys'], 3)
        with self.assertRaises(ValueError):
            self.extract(sparse)
        subset, unused = self.extract(sparse, dty_positions_kind='frame')
        self.assertEqual(len(subset['dty_positions']), 9)

    def test_invalid_layout_roi_and_unknown_pixel_field(self):
        for key, value in [('nnzs', np.ones(9)), ('nnzs_sum', np.ones(9, dtype=int)*99),
                           ('rots', np.zeros(8)), ('dty_indices', np.array([0, 0, 0]))]:
            sparse = copy.deepcopy(self.sparse)
            sparse[key] = value
            with self.assertRaises(ValueError):
                self.extract(sparse)
        for rois in ([[1.5, 0, 1, 0, 1]], [[9, 0, 1, 0, 1]], [[3, 1, 0, 0, 1]]):
            with self.assertRaises(ValueError):
                self.extract(detector_rois=rois)
        self.sparse['unknown'] = self.sparse['rows'].copy()
        with self.assertRaises(ValueError):
            self.extract()

    def test_inputs_and_scan_metadata_are_independent(self):
        original = copy.deepcopy(self.sparse)
        subset, unused = self.extract()
        for key in self.sparse:
            np.testing.assert_array_equal(self.sparse[key], original[key])
        subset['dtys'][:] = 999
        subset['rows'][:] = 999
        np.testing.assert_array_equal(self.sparse['dtys'], original['dtys'])
        np.testing.assert_array_equal(self.sparse['rows'], original['rows'])

    def test_repeated_scans_and_wrapped_angles_keep_order(self):
        self.sparse['dtys'][:] = 0
        self.sparse['rots'][3:6] += 360
        subset, info = self.extract()
        np.testing.assert_array_equal(info['frame_mask'], np.tile([True, False, True], 3))
        np.testing.assert_array_equal(subset['rots'], self.sparse['rots'])

    def test_angular_margin_conservatively_covers_exposure(self):
        rng = np.random.RandomState(42)
        sparse = self.sparse
        sparse['rots'] = rng.uniform(-400, 400, 9)
        sparse['dtys'] = np.array([-1., 0., 1.])
        subset, info = strain.extract_grain_sparse_pixels(sparse, self.grain, 0.2, 30,
                                                         dty_unit='mm', verbose=0)
        points = rng.uniform(self.grain['bounding_box_mm'][0], self.grain['bounding_box_mm'][1], (500, 3))
        for frame in range(9):
            omega = np.radians(sparse['rots'][frame] + np.linspace(-30, 30, 121))
            predicted = -points[:, 0, None]*np.sin(omega) - points[:, 1, None]*np.cos(omega)
            illuminated = np.any(np.abs(predicted - sparse['dtys'][frame//3]) <= 0.1)
            if illuminated:
                self.assertTrue(info['frame_mask'][frame])


if __name__ == '__main__':
    unittest.main()
