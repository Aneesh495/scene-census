"""Annotation dimensions must agree with supported original raster geometry."""
import unittest
from scene_census.geometry import document, validate
from scene_census.io import CensusError, MAX_SIDE

class AnnotationDimensionTests(unittest.TestCase):
    def test_long_thin_annotation_cannot_exceed_decoder_side_limit(self):
        for width,height in ((MAX_SIDE+1,1),(1,MAX_SIDE+1)):
            with self.subTest(width=width,height=height):
                with self.assertRaisesRegex(CensusError,"Invalid annotation dimensions"):
                    validate(document(width,height,[]))
    def test_boundary_raster_is_accepted(self):
        self.assertEqual(validate(document(MAX_SIDE,1,[])).shape,(1,MAX_SIDE))
        self.assertEqual(validate(document(1,MAX_SIDE,[])).shape,(MAX_SIDE,1))
