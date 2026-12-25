import unittest
import numpy as np
from scene_census.geometry import document, segment
from scene_census.metrics import report


class ReportIterationTests(unittest.TestCase):
    def rows(self):
        target = np.array([[1, 0], [0, 0]], dtype=bool)
        truth = document(2, 2, [segment(target, 1, 1)])
        empty = document(2, 2, [])
        return [{"id": "a", "site": "one", "truth": truth, "prediction": truth},
                {"id": "b", "site": "two", "truth": truth, "prediction": empty},
                {"id": "c", "site": "three", "truth": truth, "prediction": empty}]

    def test_report_reuses_one_shot_iterable_for_all_box_ap_passes(self):
        rows = self.rows()
        ordinary = report(rows, bootstrap=0)
        stream = report(iter(rows), bootstrap=0)
        self.assertEqual(ordinary, stream)
        self.assertEqual(stream["box_ap"]["1"]["all"]["support"], 3)

    def test_site_bootstrap_is_input_order_independent(self):
        rows = self.rows()
        self.assertEqual(report(rows, bootstrap=11)["pq_site_ci95"],
                         report(rows[::-1], bootstrap=11)["pq_site_ci95"])
