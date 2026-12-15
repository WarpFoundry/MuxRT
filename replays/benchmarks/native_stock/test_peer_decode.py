"""Validate both arrival roles and shared decode trace checks."""
import unittest
from unittest.mock import patch

from check_peer_decode import paired_lengths, verify_pair


class PeerReplay(unittest.TestCase):
    def test_roles(self):
        cases = [[([i]*i, 64)] for i in range(1, 17)]
        with patch("staggered_panel.serial_panel", return_value=cases+cases[::-1]):
            pairs = paired_lengths("test")
        self.assertEqual([a for a, _ in pairs], [t[0] for t in cases])
        self.assertEqual([b for _, b in pairs], [t[0] for t in cases[::-1]])

    def trial(self):
        rows = []
        for j in (0, 1):
            trace = []
            for i in range(64):
                start = (i+25*j)*10000
                width = 2 if 26 <= i+25*j < 64 else 1
                trace.append(["decode" if i else "prefill", 1, width, start, start+9000, None, 8+i])
            rows.append(dict(id=j+1, accepted=j*250000, tokens=[0]*64, trace=trace))
        return rows, [([1]*8, 64)]*2

    def test_overlap(self):
        trial, pair = self.trial()
        self.assertEqual(verify_pair(trial, pair, 0, 256), (0, 38))
        trial[1]["trace"][1][3] += 1
        with self.assertRaisesRegex(ValueError, "unmatched dispatch"):
            verify_pair(trial, pair, 0, 256)

    def test_arrival_and_truncation(self):
        rows, pair = self.trial()
        rows[1]["accepted"] = 110000
        with self.assertRaisesRegex(ValueError, "arrival"):
            verify_pair(rows, pair, 0, 256)
        rows, pair = self.trial()
        rows[1]["tokens"].pop()
        with self.assertRaisesRegex(ValueError, "invalid sequence"):
            verify_pair(rows, pair, 0, 256)
