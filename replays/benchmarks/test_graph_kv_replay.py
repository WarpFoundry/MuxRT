import json
from pathlib import Path
import unittest
from unittest.mock import patch

from .graph_kv_replay import compare, query
from .graph_release import stream


class PrefixReplayTest(unittest.TestCase):
    def test_resume_only_after_acknowledged_prefix(self):
        from unittest.mock import Mock
        proc = Mock()
        scores = [[i, 10-i] for i in range(8)]
        op = dict(position=2, top_scores=scores)
        final = dict(ok=dict(token_ids=[0]), trace=[dict(phase="prefill", resources=dict(operators=[op]))])
        replies = [(dict(partial=dict(accepted_tokens=n)), 0) for n in (1, 2)] + [(final, 0)]
        with patch("replays.benchmarks.graph_kv_replay.receive", side_effect=replies):
            with self.assertRaisesRegex(ValueError, "wrong prompt boundary"):
                query(proc, [5, 6, 7], 1, None, split_last=True)
            self.assertEqual(proc.stdin.write.call_count, 1)
            self.assertEqual(query(proc, [5, 6, 7], 1, None, split_last=True), [scores])
        _, start, end = [json.loads(call.args[0]) for call in proc.stdin.write.call_args_list]
        self.assertEqual(start["input"]["token_ids"], [5, 6])
        self.assertTrue(start["input"]["more_prompt"])
        self.assertEqual(end, dict(sequence=0, end=True, data=dict(token_ids=[7])))

    def test_force_history_after_divergence(self):
        prompts = []

        def run(prompt, count, width):
            if count == 3:
                return [[[1, 2]], [[2, 1]], [[3, 4]]]
            prompts.append((prompt, width))
            return [[[[1, 2], [9, 1], [3, 3]][len(prompt)-2]]]

        result = compare(run, [4, 5], [1, 2, 3], 8)
        self.assertEqual(prompts, [(p, w) for w in (None, 2)
                                   for p in ([4, 5], [4, 5, 1], [4, 5, 1, 2])])
        for variant in result.values():
            self.assertEqual(variant["top8_differences"], [1, 2])
            self.assertEqual([r["step"] for r in variant["winner_changes"]], [1])
        with self.assertRaisesRegex(ValueError, "frozen IDs"):
            compare(run, [4, 5], [1, 2, 4], 8)

    def test_release_records_and_rejects_bad_prefix(self):
        final = dict(ok=dict(token_ids=[1, 2, 3]))
        for token in (2, 9):
            packets = [dict(partial=dict(position=1, token_ids=[1])), final,
                       dict(ok=dict(token_ids=[token])), dict(ok=dict(token_ids=[3])), final]
            name = __package__+".graph_release."
            with patch(name+"channel") as channel, patch(name+"receive", side_effect=[(x, 0) for x in packets]):
                args = ("host", Path("deploy.json"), {}, [4], [1, 2, 3])
                if token == 9:
                    with self.assertRaisesRegex(ValueError, "differs"):
                        stream(*args)
                    continue
                replies, steps = stream(*args)
                self.assertEqual(replies, packets[:2]+[final])
                self.assertEqual(steps, [dict(step=i, reply=packets[i+1]) for i in (1, 2)])
                writes = channel.return_value.__enter__.return_value.stdin.write.call_args_list
                self.assertEqual([json.loads(x.args[0])["input"]["token_ids"] for x in writes[2:4]],
                                 [[4, 1], [4, 1, 2]])
