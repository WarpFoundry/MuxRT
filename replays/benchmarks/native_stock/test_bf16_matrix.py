import unittest
from unittest.mock import patch

from bf16_matrix import panel
from check_bf16_stability import consistent
from check_bf16_matrix import cells, stability


class ShapeMatrixTest(unittest.TestCase):
    def setUp(self):
        passages = [(None, None, n, [i]*n, []) for i in range(6) for n in (64, 256, 512, 768)]
        with patch("bf16_matrix.passages", return_value=passages):
            self.cases = panel(None)
        self.rows = [[dict(tokens=[ids[0]]*64, ns=list(range(1, 65))) for ids, _ in case]
                     for case in self.cases]

    def test_each_shape_keeps_its_own_clock_and_outputs(self):
        result = cells(self.cases, self.rows)
        self.assertEqual(len(result), 16)
        for (width, length), (rates, costs, tokens, overlap) in result.items():
            self.assertEqual(rates, [width*length*1e9, width*1e9, width*1e9])
            self.assertEqual(len(costs), 3)
            self.assertEqual(len(tokens), width*3)
            self.assertEqual(overlap, 0)
            self.assertEqual([row[0] for row in tokens], [i % 6 for i in range(width*3)])

    def test_stability_counts_unique_inputs(self):
        self.assertEqual(stability(self.cases, self.rows), (24, 24, 24))
        self.rows[0][0]["tokens"][-1] = 99
        self.assertEqual(stability(self.cases, self.rows), (24, 23, 24))
        self.rows[0][0]["tokens"][0] = 99
        self.assertEqual(stability(self.cases, self.rows), (23, 23, 24))

    def test_consensus_must_be_observed_and_repeatable(self):
        cases = [[([1], 2)], [([1], 2), ([2], 2)]]
        old = [[dict(tokens=[7, 8])], [dict(tokens=[7, 9]), dict(tokens=[3, 4])]]
        new = [[dict(tokens=[7, 9])], old[1]]
        self.assertEqual(consistent(cases, old, new), (2, 1))
        with self.assertRaisesRegex(ValueError, "different continuations"):
            consistent(cases, old, old)
        with self.assertRaisesRegex(ValueError, "outside"):
            consistent(cases, old, [new[0], [new[1][0], dict(tokens=[1, 2])]])

    def test_truncated_and_misgrouped_streams_fail(self):
        with self.assertRaises(ValueError):
            cells(self.cases, self.rows[:-1])
        self.rows[8].pop()
        with self.assertRaises(ValueError):
            cells(self.cases, self.rows)
