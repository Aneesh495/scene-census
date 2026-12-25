import itertools
import unittest
import numpy as np
from scene_census.geometry import document, segment
from scene_census.metrics import paired_site_count_audit


class PairedSiteSwapTests(unittest.TestCase):
    def test_site_replication_and_reversed_systems(self):
        truth=document(2,2,[segment(np.array([[1,0],[0,0]],dtype=bool),1,1)])
        empty=document(2,2,[])
        rows=[dict(id=f"{site}-{i}",site=str(site),truth=truth,first=empty,second=truth)
              for site in range(6) for i in range(3)]
        out=paired_site_count_audit(rows,1)
        self.assertEqual((out["images"],out["sites"],out["net_absolute_error"]),(18,6,18))
        self.assertEqual((out["extreme"],out["assignments"]),(2,64))
        reversed_rows=[dict(row,first=row["second"],second=row["first"]) for row in reversed(rows)]
        self.assertEqual(paired_site_count_audit(reversed_rows,1)["tail_fraction"],out["tail_fraction"])
        with self.assertRaises(ValueError):
            paired_site_count_audit(rows+[rows[0]],1)

    def test_unequal_sites_zero_effect_and_oracle(self):
        truth=document(2,2,[segment(np.array([[1,0],[0,0]],dtype=bool),1,1)])
        empty=document(2,2,[])
        rows=[]
        for site,weight in enumerate([-3,0,2,1]):
            for i in range(max(1,abs(weight))):
                a,b=(empty,truth) if weight>0 else (truth,empty) if weight<0 else (truth,truth)
                rows.append(dict(id=f"{site}-{i}",site=str(site),truth=truth,first=a,second=b))
        out=paired_site_count_audit(rows,1)
        weights=[r["delta"] for r in out["site_differences"]]
        direct=sum(abs(sum(s*w for s,w in zip(signs,weights,strict=True)))>=abs(sum(weights))
                   for signs in itertools.product((-1,1),repeat=len(weights)))
        self.assertEqual(out["extreme"],direct)
        self.assertEqual(out["assignments"],16)
