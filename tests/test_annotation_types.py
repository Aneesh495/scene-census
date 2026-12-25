"""Exact integer annotation fields survive canonical raster evidence."""
import copy
import unittest

import numpy as np

from scene_census.geometry import document, runs, segment, validate
from scene_census.io import CensusError


class AnnotationTypesTest(unittest.TestCase):
    def test_mask_encoder_rejects_nonbinary_pixels_before_geometry(self):
        for mask in (np.array([[0, 1, 2]]), np.array([[256, 1]], dtype=np.uint16),
                     np.array([[1., np.nan]]), np.array([[1., .5]]), np.array([1, 0])):
            for encode in (runs, lambda value: segment(value, 1, 1)):
                with self.subTest(mask=mask, encode=encode), self.assertRaisesRegex(
                        CensusError, "two-dimensional binary mask"):
                    encode(mask)

    def test_binary_integer_and_bool_round_trip(self):
        for dtype in (bool, np.uint8, np.float64):
            mask = np.array([[0, 1], [1, 0]], dtype=dtype)
            entry = segment(mask, 1, 1)
            self.assertEqual(entry["area"], 2)
            np.testing.assert_array_equal(validate(document(2, 2, [entry])), mask)

    def test_rejects_equal_but_noninteger_geometry(self):
        original = document(2, 2, [segment(np.array([[True, False], [False, False]]), 1, 1)])
        np.testing.assert_array_equal(validate(original), [[1, 0], [0, 0]])
        for field, bad in (("area", True), ("area", 1.0),
                           ("box", [False, 0, 1, 1]), ("box", [0, 0, 1., 1])):
            with self.subTest(field=field, bad=bad):
                forged = copy.deepcopy(original)
                forged["segments"][0][field] = bad
                with self.assertRaisesRegex(CensusError, "Mask, box, area"):
                    validate(forged)
        for version in (True, 1.0):
            with self.subTest(version=version):
                with self.assertRaisesRegex(CensusError, "Unsupported annotation version"):
                    validate({**original, "version": version})
