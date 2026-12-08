"""Verify the emitted tokens and the exact KV path for speculative tree traversal."""
from pathlib import Path
import sys
import unittest

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.speculation import branch_layout, greedy_tree_commit


class SpeculativeTree(unittest.TestCase):
    def setUp(self):
        self.parents = branch_layout(3, (2, 1))
        self.children = [[] for _ in self.parents]
        for node, parent in enumerate(self.parents[1:], 1):
            self.children[parent].append(node)
        self.tokens = [50, 10, 11, 12, 20, 21, 30]

    def traverse(self, predictions, limit=12, stops=()):
        return greedy_tree_commit(self.tokens, predictions, self.children, limit, stops)

    def test_follows_alternate_chain_and_emits_target_bonus(self):
        self.assertEqual(self.parents, (-1, 0, 1, 2, 0, 4, 1))
        out = self.traverse([20, 0, 0, 0, 21, 88, 0])
        self.assertEqual(out, ([20, 21, 88], [0, 4, 5]))

    def test_duplicate_child_token_keeps_the_first_proposed_path(self):
        self.tokens[4] = self.tokens[1]
        self.assertEqual(self.traverse([10, 11, 99, 0, 21, 0, 0]), ([10, 11, 99], [0, 1, 2]))

    def test_rejection_after_primary_and_stop_after_fork(self):
        choices = [10, 30, 0, 0, 0, 0, 90]
        self.assertEqual(self.traverse(choices), ([10, 30, 90], [0, 1, 6]))
        self.assertEqual(self.traverse(choices, stops=(30,)), ([10, 30], [0, 1]))
        self.assertEqual(self.traverse(choices, stops=(10,)), ([10], [0]))
        self.assertEqual(self.traverse(choices, limit=1), ([10], [0]))
        self.assertEqual(self.traverse(choices, limit=0), ([], []))
        with self.assertRaises(ValueError):
            self.traverse(choices, limit=-1)

    def test_device_rows_follow_each_committed_path_and_own_next_round_features(self):
        try:
            import torch
        except ImportError:
            self.skipTest("device row selection needs the optional torch worker")
        from plugins.llm.decoding.tree_rows import TreeRows

        tree = TreeRows(self.parents, "cpu")
        self.assertEqual(tree.children, self.children)
        data = torch.arange(2 * len(self.parents) * 3).reshape(2, len(self.parents), 3)
        for node in range(len(self.parents)):
            path = [node]
            while path[-1]:
                path.append(self.parents[path[-1]])
            path.reverse()
            tap = data.clone()
            expected = torch.cat((tap[:, path], tap[:, path]), dim=-1)
            self.assertTrue(torch.equal(tree.select(tap, node), tap[:, path]))
            features = tree.features([tap, tap], node)
            tap.zero_()  # Another graph replay reuses its borrowed outputs.
            self.assertTrue(torch.equal(features, expected))

    def test_depth_budget(self):
        self.assertEqual(branch_layout(3, (0, 2)), (-1, 0, 1, 2, 1, 4))
        for lengths in ((), (0, 0), (1, -1), (1, 1, 2), (0, 0, 0, 1)):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                branch_layout(3, lengths)


if __name__ == "__main__":
    unittest.main()
