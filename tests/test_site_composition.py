import unittest
import numpy as np
from scene_census.geometry import document, segment
from scene_census.metrics import report, site_composition

class SiteCompositionTests(unittest.TestCase):
    def test_equal_site_and_pooled_panoptic_quality_are_distinct(self):
        mask=np.zeros((8,8),bool);mask[:2,:2]=True
        truth=document(8,8,[segment(mask,1,1)])
        good=document(8,8,[segment(mask,1,1,.9)])
        missed=document(8,8,[])
        rows=[dict(id=f"large-{i}",site="large",truth=truth,prediction=good) for i in range(9)]
        rows.append(dict(id="small",site="small",truth=truth,prediction=missed))
        out=report(rows,bootstrap=0)["site_composition"]["1"]
        # PQ denominator is 9 + .5, not the number of images.
        self.assertAlmostEqual(out["pooled_pq"],9/9.5)
        self.assertEqual(out["site_equal_pq"],.5)
        self.assertEqual(out["supported_sites"],2)
        self.assertEqual(out["sites"]["large"]["denominator"],9)
        self.assertEqual(out["sites"]["small"]["denominator"],.5)

    def test_unsupported_site_class_is_not_score_zero(self):
        out=site_composition({"empty":{1:[0.,0,0,0,0,0]}})["1"]
        self.assertIsNone(out["site_equal_pq"])
        self.assertIsNone(out["pooled_pq"])
        self.assertEqual(out["supported_sites"],0)
