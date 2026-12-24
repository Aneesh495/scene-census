"""Exact integer annotation fields survive canonical raster evidence."""
import copy
import unittest

import numpy as np

from scene_census.geometry import document, segment, validate
from scene_census.io import CensusError


class AnnotationTypesTest(unittest.TestCase):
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
