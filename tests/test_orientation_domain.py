import unittest
import numpy as np
from scene_census.geometry import raw_mask, upright_point_to_raw
from scene_census.io import CensusError


class OrientationDomainTests(unittest.TestCase):
    def test_invalid_orientation_never_silently_transposes_or_returns_identity(self):
        mask = np.zeros((2, 3), dtype=np.uint8)
        for invalid in (0, -1, 9, True, 1.5, "2", None):
            for operation in (lambda: raw_mask(mask, invalid),
                              lambda: upright_point_to_raw(0, 0, 3, 2, invalid)):
                with self.subTest(invalid=invalid), self.assertRaises(CensusError):
                    operation()

    def test_full_rectangle_maps_to_original_bounds_for_all_orientations(self):
        for orientation in range(1, 9):
            width, height = (3, 2) if orientation <= 4 else (2, 3)
            points = [upright_point_to_raw(x, y, 3, 2, orientation)
                      for x in (0, width) for y in (0, height)]
            self.assertEqual(set(points), {(0, 0), (0, 2), (3, 0), (3, 2)})
            self.assertEqual(raw_mask(np.zeros((height, width), dtype=np.uint8), orientation).shape, (2, 3))
