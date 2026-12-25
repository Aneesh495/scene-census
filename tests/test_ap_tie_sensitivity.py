import unittest
import numpy as np

from scene_census.geometry import document, segment
from scene_census.metrics import ap, ap_tie_sensitivity, report


def rows(tied=True):
    mask=np.zeros((8,8),bool)
    mask[:2,:2]=True
    false=np.zeros((8,8),bool)
    false[5:7,5:7]=True
    return [
        dict(id="a",site="one",truth=document(8,8,[]),
             prediction=document(8,8,[segment(false,1,1,.7 if tied else .3)])),
        dict(id="b",site="two",truth=document(8,8,[segment(mask,1,1)]),
             prediction=document(8,8,[segment(mask,1,1,.7)])),
    ]


class APTieSensitivityTests(unittest.TestCase):
    def test_canonical_and_reversed_tied_orders(self):
        data=rows()
        before=ap(data,1)
        result=ap_tie_sensitivity(data,1)
        self.assertEqual(before["ap"],.5)
        self.assertEqual(result["canonical"]["ap"],.5)
        self.assertEqual(result["reversed_ties"]["ap"],1.)
        self.assertEqual(result["candidate_ties"],2)
        self.assertEqual(result["observed_ap_span"],.5)
        self.assertEqual(ap(data,1),before)
        self.assertIn("box_ap_tie_sensitivity",report(data,bootstrap=0,include_tie_sensitivity=True))
        self.assertNotIn("box_ap_tie_sensitivity",report(data,bootstrap=0))

    def test_distinct_scores_and_no_supported_class(self):
        result=ap_tie_sensitivity(rows(False),1)
        self.assertEqual(result["observed_ap_span"],0.)
        self.assertEqual(result["candidate_ties"],0)
        unsupported=ap_tie_sensitivity(rows(),2)
        self.assertIsNone(unsupported["observed_ap_span"])


    def test_empty_or_unsupported_sites_are_unknown_not_quantile_errors(self):
        empty=report([],bootstrap=0)
        self.assertEqual(empty["images"],0)
        self.assertEqual(empty["sites"],0)
        self.assertIsNone(empty["pq"])
        self.assertIsNone(empty["pq_site_ci95"])
        blank=document(8,8,[])
        unsupported=report([dict(id="a",site="one",truth=blank,prediction=blank),
                            dict(id="b",site="two",truth=blank,prediction=blank)],bootstrap=20)
        self.assertEqual(unsupported["images"],2)
        self.assertEqual(unsupported["sites"],2)
        self.assertIsNone(unsupported["pq"])
        self.assertIsNone(unsupported["pq_site_ci95"])

    def test_direct_ap_rejects_duplicate_evaluation_identity(self):
        data=rows()
        with self.assertRaisesRegex(ValueError,"Duplicate evaluation identity"):
            ap([data[0],data[0]],1)
        with self.assertRaisesRegex(ValueError,"Duplicate evaluation identity"):
            ap_tie_sensitivity([data[0],data[0]],1)
