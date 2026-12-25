import unittest
import numpy as np
from scene_census.geometry import document, segment
from scene_census.metrics import report


class SiteExclusionTests(unittest.TestCase):
    def test_class_support_loss_is_distinguished_from_quality_change(self):
        mask=np.zeros((8,8),bool); mask[:2,:2]=True
        boat=document(8,8,[segment(mask,1,1)])
        good=document(8,8,[segment(mask,1,1,.9)])
        rare=document(8,8,[segment(mask,3,1)])
        empty=document(8,8,[])
        rows=[dict(id=f'large-{i}',site='large',truth=boat,prediction=good) for i in range(9)]
        rows.append(dict(id='rare',site='rare',truth=rare,prediction=empty))
        r=report(rows,bootstrap=0)['site_exclusion']
        self.assertEqual(r['full_supported_classes'],[1,3])
        self.assertAlmostEqual(r['full_pq'],.5)
        by_site={x['omitted_site']:x for x in r['leave_one_out']}
        self.assertEqual(by_site['rare']['lost_classes'],[3])
        self.assertAlmostEqual(by_site['rare']['remaining_pq'],1)
        self.assertAlmostEqual(by_site['rare']['shared_class_pq_delta'],0)
        self.assertEqual(by_site['large']['lost_classes'],[1])
        self.assertAlmostEqual(by_site['large']['remaining_pq'],0)
        self.assertAlmostEqual(by_site['large']['shared_class_pq_delta'],0)
        self.assertEqual(report(rows[:1],bootstrap=0)['site_exclusion']['leave_one_out'],[])

    def test_common_support_delta_uses_exact_remaining_denominators(self):
        mask=np.zeros((8,8),bool); mask[:2,:2]=True
        truth=document(8,8,[segment(mask,1,1)])
        good=document(8,8,[segment(mask,1,1,.9)])
        empty=document(8,8,[])
        rows=[dict(id=f'a{i}',site='a',truth=truth,prediction=good) for i in range(9)]
        rows.append(dict(id='b',site='b',truth=truth,prediction=empty))
        r=report(rows,bootstrap=0)['site_exclusion']
        self.assertAlmostEqual(r['full_pq'],9/9.5)
        a,b=r['leave_one_out']
        self.assertEqual(a['lost_classes'],[])
        self.assertAlmostEqual(a['shared_class_pq_delta'],-9/9.5)
        self.assertAlmostEqual(b['shared_class_pq_delta'],1-9/9.5)
