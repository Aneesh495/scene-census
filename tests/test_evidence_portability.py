from pathlib import Path
import tempfile
import unittest

from scene_census.dataset import harbor
from scene_census.evidence import freeze_rasters, load_rasters, scores_equal
from scene_census.io import CensusError, atomic_write, digest, png_bytes


class EvidencePortabilityTests(unittest.TestCase):
    def test_archived_encoding_is_preserved_and_pixels_are_rebuilt(self):
        expected = harbor(0, "test")
        different = harbor(1, "test")
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            one = freeze_rasters(root, [expected])
            self.assertEqual(load_rasters(root, [expected]), one)
            alternate = root / "inputs" / (digest(expected.id.encode()) + ".png")
            from io import BytesIO
            output = BytesIO()
            expected.image.save(output, format="PNG", compress_level=0)
            encoded = output.getvalue()
            self.assertNotEqual(encoded, one[expected.id])
            atomic_write(alternate, encoded)
            self.assertEqual(load_rasters(root, [expected]), {expected.id: encoded})
            atomic_write(alternate, png_bytes(different.image))
            with self.assertRaisesRegex(CensusError, "source pixels"):
                load_rasters(root, [expected])

    def test_metric_tolerance_preserves_exact_counts(self):
        self.assertTrue(scores_equal({"ap": [.5], "count": 4}, {"ap": [.5 + 1e-15], "count": 4}))
        self.assertFalse(scores_equal({"count": 4}, {"count": 5}))
        self.assertFalse(scores_equal({"ap": .5}, {"ap": .51}))
        self.assertFalse(scores_equal({"count": 4}, {"count": 4.0}))


if __name__ == "__main__":
    unittest.main()
