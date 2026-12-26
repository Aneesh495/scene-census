import unittest
import numpy as np
from scene_census.metrics import ap, report


class MetricOptionTests(unittest.TestCase):
    def test_invalid_bootstrap_never_silently_disables_interval(self):
        for n in (-1, 0.5, True, None, float("nan")):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                report([], bootstrap=n)
        self.assertIsNone(report([], bootstrap=0)["pq_site_ci95"])
        self.assertIsNone(report([], bootstrap=np.int64(3))["pq_site_ci95"])

    def test_invalid_stratum_distinct_from_unobserved_class(self):
        with self.assertRaisesRegex(ValueError, "size stratum"):
            ap([], 1, "typo")
        self.assertEqual(ap([], 1, "small"), {"ap": None, "ap50": None, "support": 0})
