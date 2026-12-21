import io
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from builders.graph.measure import decoder_plans, digest, exchange, lengths, prediction_scores


class VariantTests(TestCase):
    def test_score_replay_requires_all_generated_positions_and_timed_ids(self):
        ids = list(range(17))
        ops = [dict(position=3, top_scores=[[99, 1.]])]
        ops.extend(dict(position=4+i, top_scores=[[i, 2.], [33, 1.]]) for i in ids)
        reply = dict(ok=dict(token_ids=ids), trace=[dict(resources=dict(operators=ops))])
        rows = prediction_scores(reply, 5, digest(ids))
        self.assertEqual([step[0][0] for step in rows], ids)
        with self.assertRaisesRegex(ValueError, "timed"):
            prediction_scores(reply, 5, digest(ids[::-1]))
        ops[-1]["top_scores"][0][0] = 0
        with self.assertRaisesRegex(ValueError, "greedy"):
            prediction_scores(reply, 5, digest(ids))
        ops[-1]["position"] = 19
        with self.assertRaisesRegex(ValueError, "positions"):
            prediction_scores(reply, 5, digest(ids))

    def test_panels(self):
        rows = [dict(token_ids=list(range(n))) for n in (2, 4, 8)]
        self.assertEqual(lengths(dict(screen=rows, holdout=rows)), [2, 4, 8])
        for bad in (rows[::-1], [dict(token_ids=[True])], [dict(rows[0], max_new_tokens=1)]):
            with self.assertRaises(ValueError):
                lengths(dict(screen=rows, holdout=bad))

    def test_first_and_decode_are_separate(self):
        with patch("builders.graph.measure.perf_counter_ns", return_value=100), \
                patch("builders.graph.measure.receive") as receive:
            ids = list(range(17))
            proc = SimpleNamespace(stdin=io.BytesIO())
            first = {"partial": {"position": 4, "token_ids": [0]}}
            receive.side_effect = [(first, 150), ({"ok": {"token_ids": ids}}, 350)]
            self.assertEqual(exchange(proc, b"prompt\n", 4), (digest(ids), 50, 200))
            resume = json.loads(proc.stdin.getvalue().splitlines()[1])
            self.assertEqual(resume["data"], {"max_new_tokens": 16})
            for wrong in (ids[:-1], ids[::-1], ids[:-1]+[False]):
                receive.side_effect = [(first, 150), ({"ok": {"token_ids": wrong}}, 350)]
                with self.assertRaises(ValueError):
                    exchange(proc, b"prompt\n", 4)
            receive.side_effect = [({"ok": {"values": [2]}}, 180)]
            self.assertEqual(exchange(proc, b"static\n", None), (digest({"values": [2]}), 80, None))

    @patch("builders.graph.measure.inspect_pair")
    @patch("builders.graph.measure.decoder_identity")
    def test_fixed_profile_still_checks_logical_pair(self, read, inspect):
        folders = {"original": "a", "fast": "b"}
        original = dict(graph_sha256="1"*64, direct_stream=dict(turns=16, cpu_placement="inherit"))
        trial = dict(original, graph_sha256="2"*64)
        read.side_effect = [original, trial]
        self.assertEqual(decoder_plans(folders, 128)["fast"], trial)
        weight_hash = read.call_args_list[0].kwargs["weight_hash"]
        self.assertTrue(callable(weight_hash))
        self.assertIs(read.call_args_list[1].kwargs["weight_hash"], weight_hash)
        inspect.assert_called_once_with(["a", "b"], 128, direct=True, weight_hash=weight_hash)
        for change in (dict(turns=1, cpu_placement="inherit"), None):
            read.side_effect = [original, dict(trial, direct_stream=change)]
            with self.assertRaisesRegex(ValueError, "identical"):
                decoder_plans(folders, 128)

    @patch("builders.graph.measure.decoder_identity")
    def test_repeated_physical_plan(self, read):
        read.return_value = {"graph_sha256": "a"*64}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            decoder_plans({"original": "a", "same": "b"}, 16)


class BurstTests(TestCase):
    def test_disjoint_matching_profiles(self):
        from builders.graph.graph_bursts import validate

        def panel(n):
            return [dict(prompts=[[n], [n+1]], generated=2),
                    dict(prompts=[[n+2], [n+3, n]], generated=3)]

        screen, holdout = panel(0), panel(4)
        profiles = validate(dict(screen=screen, holdout=holdout))
        self.assertEqual(profiles[1], dict(lengths=[1, 2], generated=3))
        for bad in (panel(1), holdout[::-1]):
            with self.assertRaises(ValueError):
                validate(dict(screen=screen, holdout=bad))

    @patch("builders.graph.graph_bursts.perf_counter_ns", return_value=100)
    @patch("builders.graph.graph_bursts.receive")
    def test_reply_times_follow_arrival_and_outputs_follow_ids(self, receive, clock):
        from builders.graph import graph_bursts

        receive.side_effect = [(dict(id="1", ok=dict(token_ids=[3, 4])), 130),
                               (dict(id="0", ok=dict(token_ids=[5, 6])), 170)]
        case = dict(prompts=[[1], [2]], generated=2)
        proc = SimpleNamespace(stdin=io.BytesIO())
        result = graph_bursts.exchange(proc, graph_bursts.wire(case), case)
        self.assertEqual(result, (digest({"0": [5, 6], "1": [3, 4]}), 70, [30, 70]))


class MatrixBurstTests(TestCase):
    def test_iteration_profiles(self):
        from builders.graph.matrix_bursts import validate

        graph = dict(row_range=[1, 3], nodes=[dict(shape=[3, 1])], max_iterations=3)
        panels = {key: [dict(matrices=[[n], [n+1]*3], iterations=[1, 3]),
                        dict(matrices=[[n+2]*2, [n+3]*3], iterations=[2, 2])]
                  for key, n in (("screen", 0), ("holdout", 4))}
        self.assertEqual(validate(panels, graph)[0]["iterations"], [1, 3])
        for counts in ([1], [True, 3], [0, 2], [1, 4], [3, 1], [2, 2]):
            panels["holdout"][0]["iterations"] = counts
            with self.assertRaises(ValueError):
                validate(panels, graph)

    def test_matching_shapes_and_disjoint_values(self):
        from builders.graph.matrix_bursts import validate

        def panel(n):
            return [dict(matrices=[[n], [n+1]*3]), dict(matrices=[[n+2]*2, [n+3]*3])]

        graph = dict(row_range=[1, 3], nodes=[dict(shape=[3, 1])])
        panels = dict(screen=panel(0), holdout=panel(4))
        self.assertEqual(validate(panels, graph), [dict(lengths=[1, 3]), dict(lengths=[2, 3])])
        for bad in (panel(0), panel(4)[::-1], [dict(matrices=[[1], [2]])],
                    [dict(matrices=[[True], [1, 2, 3]])], [dict(matrices=[[1], [1]*4])]):
            with self.assertRaises(ValueError):
                validate(dict(panels, holdout=bad), graph)

    def test_reply_identity_and_shape(self):
        from builders.graph.matrix_bursts import outputs

        a = dict(id="0", ok=dict(values=[2], shape=[1, 1]))
        b = dict(id="1", ok=dict(values=[7, 3], shape=[2, 1]))
        self.assertEqual(outputs([a, b], 2), outputs([b, a], 2))
        for rows in ([a, a], [a], [a, dict(b, ok=dict(b["ok"], shape=[3, 1]))]):
            with self.assertRaises(ValueError):
                outputs(rows, 2)
