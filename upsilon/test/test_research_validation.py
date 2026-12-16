"""Small regression tests; do not require the separate LINEAR data archives.

Run: python -m unittest upsilon.test.test_research_validation
"""

import unittest

from upsilon.test import evaluate_doubling as ev
from upsilon.test.compare_classification import _superclass


class GroupSplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for lctype in (1, 2, 4, 5, 6):
            for i in range(20):
                oid = '%s-%s' % (lctype, i)
                self.rows.append({'oid': oid, 'lctype': lctype,
                                  'scenario': 'atP', 'should_double': False})
                if lctype in (4, 5):
                    self.rows.append({'oid': oid, 'lctype': lctype,
                                      'scenario': 'atHalf', 'should_double': True})

    def test_scenarios_of_same_star_never_leak(self):
        train, test = ev.split_rows_by_star(self.rows, seed=42)
        ids_tr = {row['oid'] for row in train}
        ids_te = {row['oid'] for row in test}
        self.assertFalse(ids_tr & ids_te)
        self.assertEqual(len(ids_tr | ids_te), 100)
        self.assertEqual(len(train) + len(test), len(self.rows))
        for lctype in (1, 2, 4, 5, 6):
            self.assertEqual(sum(r['lctype'] == lctype and r['scenario'] == 'atP'
                                 for r in test), 6)
            if lctype in (4, 5):
                self.assertEqual(sum(r['lctype'] == lctype and r['scenario'] == 'atHalf'
                                     for r in test), 6)

    def test_split_is_deterministic(self):
        a, b = ev.split_rows_by_star(self.rows, seed=0)
        c, d = ev.split_rows_by_star(self.rows, seed=0)
        self.assertEqual([r['oid'] for r in a], [r['oid'] for r in c])
        self.assertEqual([r['oid'] for r in b], [r['oid'] for r in d])

    def test_inconsistent_star_class_is_rejected(self):
        bad = [dict(self.rows[0]), dict(self.rows[0], lctype=5)]
        with self.assertRaises(ValueError):
            ev.split_rows_by_star(bad, seed=0)

    def test_superclass_mapping(self):
        self.assertEqual(_superclass('EB_EC'), 'EB')
        self.assertEqual(_superclass('RRL_ab'), 'RRL')
        self.assertEqual(_superclass('DSCT'), 'DSCT')
        self.assertEqual(_superclass('CEPH_F'), 'OTHER')


if __name__ == '__main__':
    unittest.main()
