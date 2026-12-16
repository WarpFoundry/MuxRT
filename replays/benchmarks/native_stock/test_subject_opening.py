import unittest
from copy import deepcopy
from unittest.mock import patch

from subject_opening import LIMITS, audit, schedule_digest, workload


class OpeningTests(unittest.TestCase):
    def test_original_groups_and_boundary_lengths(self):
        cases = [([i]*n, 1) for i, n in enumerate([128]*4+[2, 12, 129, 256]+[257]*12)]
        labels, groups = workload(cases)
        self.assertEqual(labels.count("mixed"), 1)
        self.assertEqual(groups[0], cases[4:8])
        self.assertEqual(labels[-1], "4x257")
        self.assertEqual([(len(ids), n) for ids, n in groups[-1]], [(257, 8)]*4)

    @patch("subject_opening.identity", return_value={})
    @patch("builtins.print")
    def test_audit_rejects_drift(self, log, identity):
        groups = [[([1, 2], 2)]*4]
        report = dict(engine="muxrt", schedule=schedule_digest(groups), sessions=4,
                      context=1024, bf16_reduction="full", layout="projection-cache-36",
                      bf16_post_norm="striped", bf16_opening_limit=256, resolved_opening_limit=256,
                      limits=LIMITS, trials=[[[dict(ns=[5, 9], tokens=[6, 7]) for _ in range(4)]]
                                             for _ in LIMITS])
        audit(None, report, ["mixed"], groups)
        with self.assertRaises(ValueError):
            audit(None, dict(report, resolved_opening_limit=128), ["mixed"], groups)
        for change in (dict(tokens=[6, 8]), dict(ns=[5, 5]), dict(ns=[5]), dict(tokens=[6, 7.0])):
            modified = deepcopy(report)
            modified["trials"][1][0][0].update(change)
            with self.assertRaises(ValueError):
                audit(None, modified, ["mixed"], groups)
