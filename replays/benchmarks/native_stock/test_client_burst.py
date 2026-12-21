import unittest
from contextlib import nullcontext
from unittest.mock import patch

from check_client_burst import check_budget, intervals, measure, measure_stream, token_differences, verify


class ClientBurstTest(unittest.TestCase):
    def test_serialized_training_padding_does_not_change_service_prompts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tokenizers import Tokenizer, models, pre_tokenizers
        import sequence_panel

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "plugin.json"
            profile.write_text('{"prefix":"","suffix":""}')
            tokenizer = Tokenizer(models.WordLevel({"?": 0, "PAD": 1}, unk_token="?"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            path = root / "tokenizer.json"
            tokenizer.save(str(path))
            expected = sequence_panel.prepare(root, profile)["rows"]
            tokenizer.enable_truncation(max_length=3)
            tokenizer.enable_padding(length=1024, pad_id=1, pad_token="PAD")
            tokenizer.save(str(path))
            self.assertEqual(sequence_panel.prepare(root, profile)["rows"], expected)
            self.assertEqual(len(Tokenizer.from_file(str(path)).encode("a").ids), 1024)

    def test_collapsed_service_cannot_qualify(self):
        from check_client_burst import verify_panel_output
        for engine in ("muxrt", "sglang", "vllm"):
            with self.assertRaisesRegex(ValueError, "only token ID 0"):
                verify_panel_output(engine, [[0, 0], [0, 0]])
            verify_panel_output(engine, [[0, 0], [0, 1]])

    def test_measured_order_uses_last_delivery_and_alternates(self):
        from check_client_burst import measurement_window
        single = [[dict(ns=[3]), dict(ns=[1])]] * 2
        trials = [[dict(ns=[1, 2]), dict(ns=[2, 5])]] * 2
        valid = dict(single=[1, 15], trials=[4, 10])
        self.assertEqual(measurement_window(valid, single, trials), (1, 18))
        for starts in [None, {}, dict(valid, single=[1]), dict(valid, single=[1, 14]),
                       dict(valid, trials=[3, 10]), dict(valid, trials=[4, 8]),
                       dict(valid, single=[True, 15]), dict(valid, single=[1, 10], trials=[4, 15])]:
            with self.assertRaises(ValueError):
                measurement_window(starts, single, trials)

    def test_measured_orders_are_disjoint_and_reversed(self):
        from check_client_burst import verify_order
        a, b, c, d = [(i, i + 10) for i in range(0, 40, 10)]
        verify_order([(a, b), (d, c)])
        verify_order([(c, d), (b, a)])
        for windows in [[(a, b), (c, d)], [(b, a), (d, c)], [(a, b), (b, a)],
                        [(a, c), (d, b)], [(a, (9, 18)), (d, c)]]:
            with self.assertRaises(ValueError):
                verify_order(windows)

    def test_paired_deletion_keeps_decode_denominators(self):
        from check_client_burst import leave_one_out
        base = [(10, 20, 30, 6), (90, 8, 98, 4)]
        native = [(10, 10, 20, 3), (30, 8, 38, 6)]
        first, decode, _ = leave_one_out(base, native)
        self.assertEqual(first, (0, 200))
        self.assertEqual(decode, (0, 50))
        self.assertEqual(leave_one_out(base, base), [(0, 0)]*3)
        with self.assertRaises(ValueError):
            leave_one_out(base, native[:1])
        with self.assertRaises(ValueError):
            leave_one_out(base[:1], native[:1])

    def test_completion_slack_selection(self):
        from profile_layouts import verify_selection

        def sample(layout, first, total):
            timing = dict(first_output_us=first, remaining_us=total-first, batch_width=4)
            return dict(layout=layout, total_us=total, batches=[dict(count=1, **timing)], **timing)

        base = sample(None, 30, 1000)
        compact = sample(None, 25, 1012)
        near = sample("near", 20, 1010)
        outside = sample("outside", 5, 1011)
        report = dict(samples=[base], smaller_profile=compact, smaller_layouts=[near, outside],
                      completion_slack_pct=1)
        verify_selection(report, near, "near", slack=1)
        for winner, layout, pct in [(base, None, 1), (near, "outside", 1), (outside, "outside", 1),
                                    (near, "near", 2), (near, "near", None)]:
            with self.assertRaises(ValueError):
                verify_selection(report, winner, layout, slack=pct)
        charges = [dict(profile=name, layout=row["layout"], resident_mib=charge)
                   for name, row, charge in (("normal", base, 15), ("compact", compact, 8),
                                             ("compact", near, 12), ("compact", outside, 10))]
        memory = dict(report, prefer_memory=True, charges=charges)
        verify_selection(memory, near, "near", slack=1, prefer_memory=True, profile="compact", resident_mib=12)
        for winner, profile, charge in [(base, "normal", 15), (compact, "compact", 8),
                                        (near, "normal", 12), (near, "compact", 8)]:
            with self.assertRaises(ValueError):
                verify_selection(memory, winner, winner["layout"], slack=1, prefer_memory=True,
                                 profile=profile, resident_mib=charge)
        with self.assertRaises(ValueError):
            verify_selection(memory, near, "near", slack=1)
        for bad in [charges[:-1], charges[::-1], [dict(charges[0], resident_mib=True), *charges[1:]]]:
            with self.assertRaises(ValueError):
                verify_selection(dict(memory, charges=bad), near, "near", slack=1, prefer_memory=True,
                                 profile="compact", resident_mib=12)
        tight = dict(samples=[base, near, outside], completion_slack_pct=1)
        verify_selection(tight, near, "near", slack=1, single_profile=True)
        with self.assertRaisesRegex(ValueError, "missing alternate"):
            verify_selection(tight, near, "near", slack=1)
        for invalid in [report, dict(tight, smaller_layouts=[outside]), dict(tight, samples=[base])]:
            with self.assertRaises(ValueError):
                verify_selection(invalid, near, "near", slack=1, single_profile=True)
        with self.assertRaisesRegex(ValueError, "objective"):
            verify_selection(tight, outside, "outside", slack=1, single_profile=True)
        # Observing continuation costs is compatible with the panel.
        # Ranking even a losing candidate with a deadline is not.
        outside["batches"][0]["continuation_p95_us"] = 17
        verify_selection(report, near, "near", slack=1)
        for key in ("completion_target_us", "first_output_target_us", "continuation_target_us"):
            outside["batches"][0][key] = 10
            with self.assertRaisesRegex(ValueError, "objective"):
                verify_selection(report, near, "near", slack=1)
            del outside["batches"][0][key]
        outside["total_us"] = 1010
        with self.assertRaisesRegex(ValueError, "durations"):
            verify_selection(report, near, "near", slack=1)

    def test_engine_target(self):
        from check_client_burst import compare, meets_engine_target
        base = [100, 200]
        self.assertTrue(meets_engine_target(base, base, [20, 20]))
        self.assertTrue(meets_engine_target(base, [101, 201], [20, 20]))
        self.assertFalse(meets_engine_target(base, [99.999, 240], [20, 19]))
        self.assertFalse(meets_engine_target(base, [120, 199.999], [20, 19]))
        self.assertFalse(meets_engine_target(base, [120, 240], [20, 21]))
        for settings in [dict(isolate_first=True), dict(budget=200)]:
            with self.assertRaisesRegex(ValueError, "requires"):
                compare(None, None, "bf16", 0, engine_target=True, **settings)

    def setUp(self):
        self.panel = [[([1, 2], 64)]*4]
        self.trial = {"1": dict(ns=10, tokens=[[1] for _ in range(4)]),
                      "64": dict(ns=640, tokens=[[1]*64 for _ in range(4)])}

    def test_varying_width_and_grading_order(self):
        from staggered_panel import varied_bursts
        from check_client_burst import restore_order, varied_metrics
        groups = [[([i], 64) for i in range(start, start+4)] for start in range(0, 64, 4)]
        panel, order = varied_bursts(groups)
        self.assertEqual([len(case) for case in panel], [4, 4, 1, 3, 2, 2]*4)
        self.assertEqual(order[:8], [0, 2, 4, 6, 1, 3, 5, 7])
        self.assertEqual([order[i] % 2 for i in range(8, 64, 16)], [0, 1, 0, 1])
        trials = [[dict(tokens=[i]*64, ns=list(range(1+i%2, 65+i%2))) for [i], _ in case]
                  for case in panel]
        _, costs, output, early = measure_stream(panel, trials, None)
        self.assertEqual(restore_order(order, output), [[i]*64 for i in range(64)])
        self.assertEqual(sum(c[3] for c in costs)+early, 64*63)
        waits, rates = varied_metrics(panel, trials, order)
        self.assertEqual(waits, [1e-6, 2e-6])
        self.assertEqual(rates[4], [4e9/1.5, 4e9])
        with self.assertRaises(ValueError):
            restore_order([0]*64, output)
        with self.assertRaises(ValueError):
            varied_bursts(groups[:-1])
        trials[3].pop()
        with self.assertRaises(ValueError):
            measure_stream(panel, trials, None)

    def test_isolated_requests_alternate_without_reusing_ids(self):
        import client_burst
        calls = []

        def capture(proc, model, case, key, *, clock):
            clock["start"] = 100 + key
            calls.append((key, case))
            return [dict(tokens=[1]*n, ns=list(range(1, n+1))) for _, n in case]

        with patch.object(client_burst, "identity", return_value={}), \
                patch.object(client_burst, "four_panel", return_value=self.panel*2), \
                patch.object(client_burst, "service", return_value=nullcontext()), \
                patch.object(client_burst, "streamed", side_effect=capture):
            report = client_burst.run(None, None, 1, isolate_first=True)
        self.assertEqual([k for k, _ in calls], list(range(0, 24, 4)))
        for (_, case), count in zip(calls, [64, 1, 1, 64, 64, 1], strict=True):
            self.assertEqual(case, [([1, 2], count)]*4)
        self.assertEqual(len(report["single"]), 2)
        self.assertEqual(report["starts"], dict(single=[108, 120], trials=[112, 116]))
        self.assertEqual(len(report["trials"]), 2)
        measure_stream(self.panel*2, report["trials"], single=report["single"])

    def test_only_integer_tokens_and_clocks_count(self):
        for key, value in (("ns", float("nan")), ("ns", True), ("tokens", False), ("tokens", -1)):
            for isolated in (True, False):
                rows = [[dict(tokens=[0]*64, ns=list(range(1, 65))) for _ in range(4)]]
                probes = [[dict(tokens=[0], ns=[1]) for _ in range(4)]]
                (probes if isolated else rows)[0][0][key][0] = value
                with self.subTest(key=key, value=value, isolated=isolated), self.assertRaises(ValueError):
                    measure_stream(self.panel, rows, single=probes)

    def test_isolated_first_does_not_move_stream_boundaries(self):
        rows = [[dict(tokens=[i]*64, ns=list(range(i+1, i+65))) for i in range(4)]]
        probes = [[dict(tokens=[i], ns=[i+10]) for i in range(4)]]
        rates, costs, _, early = measure_stream(self.panel, rows, single=probes)
        self.assertEqual(early, 6)
        self.assertEqual(costs, [(13, 63, 67, 246)])
        self.assertEqual(rates, [8e9/13, 246e9/63, 256e9/67])
        for bad in ([], [[]], [probes[0][::-1]], [rows[0]]):
            with self.assertRaises(ValueError):
                measure_stream(self.panel, rows, single=bad)
        with self.assertRaisesRegex(ValueError, "first token mismatch at burst 0, slot 0"):
            measure_stream(self.panel, rows, single=[probes[0][::-1]])
        probes[0][0]["ns"] = [0]
        with self.assertRaises(ValueError):
            measure_stream(self.panel, rows, single=probes)

    def test_answer_boundary(self):
        self.assertEqual(token_differences([[1, 2, 3], [1, 4], [1, 5]],
                                           [[1, 2, 4], [3, 4], [1, 5]], [2, 4]), (2, 1))

    def test_budget_requires_both_measurement_and_plan(self):
        def report(peak=100 << 20, count=42):
            return dict(engine="muxrt", native_limit_mib=100,
                        gpu_memory=dict(peak_bytes=peak, active_samples=count,
                                        interval_ms=20, budget_mib=100))
        self.assertTrue(check_budget(report(), 100))
        self.assertFalse(check_budget(report((100 << 20)+1), 100))
        baseline = report()
        baseline.pop("native_limit_mib")
        for bad in [baseline.copy(), report(0), report(count=0), {}]:
            with self.assertRaises(ValueError):
                check_budget(bad, 100)
        baseline["engine"] = "vllm"
        self.assertTrue(check_budget(baseline, 100))
        with self.assertRaises(ValueError):
            check_budget(report(), None)
        with self.assertRaises(ValueError):
            check_budget(report(), 99)
        self.assertTrue(check_budget({}, None))

    def test_common_boundary(self):
        self.trial["1"]["tokens"][0] = [2]
        rates, costs, output, changed = measure(self.panel, [self.trial])
        self.assertEqual(rates, [8e9/10, 252e9/630, 256e9/640])
        self.assertEqual(costs, [(10, 630, 640)])
        self.assertEqual((len(output), changed), (4, 1))
        self.assertEqual(intervals(costs, costs), [(0, 0)]*3)

    def test_incomplete_reply(self):
        self.trial["64"]["tokens"][2].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            measure(self.panel, [self.trial])

    def test_invalid_difference(self):
        self.trial["64"]["ns"] = 8
        with self.assertRaisesRegex(ValueError, "wall times"):
            measure(self.panel, [self.trial])

    def test_generation_plan_requires_graph_and_checkpoint_layout(self):
        from check_client_burst import verify_generation_plan
        config = dict(num_hidden_layers=2, num_key_value_heads=3, hidden_size=512,
                      num_attention_heads=8, head_dim=128)
        group = dict(kind="paged_kv", layers=2, page_tokens=16, dtype="bf16",
                     format="dense-paged-v1-3x128", bytes_per_token=1536, bytes_per_seq=0)
        node = dict(id="turn", inputs=[], reads=["kv"], write="kv")
        phases = dict(prefill=dict(nodes=[dict(node, op="paged.prefill.balanced")],
                                   next=["prefill", "decode"], terminal=True),
                      decode=dict(nodes=[dict(node, op="paged.decode.budgeted")],
                                  next=["decode"], terminal=True))
        plan = dict(version=1, states=dict(kv=dict(group=0, recovery="replay")),
                    tasks=dict(generate=dict(entry="prefill", phases=phases)))
        native = dict(execution_plan=plan, state_spec=dict(groups=[group]))
        verify_generation_plan(native, config)
        # A different head geometry may have the same byte count.
        with self.assertRaises(ValueError):
            verify_generation_plan(native, dict(config, num_key_value_heads=6, head_dim=64))
        with self.assertRaises(ValueError):
            verify_generation_plan(dict(state_spec=native["state_spec"]), config)
        phases["decode"]["nodes"][0]["op"] = "paged.decode.single"
        with self.assertRaises(ValueError):
            verify_generation_plan(native, config)

    def test_reject_mismatched_plan(self):
        run = dict(engine="muxrt", schedule="one", sessions=4, context=1024, bf16_reduction="full")
        verify(run, dict(schedule="one"), "muxrt", "bf16")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify(run, dict(schedule="two"), "muxrt", "bf16")
        with self.assertRaisesRegex(ValueError, "capacity"):
            verify(dict(run, sessions=2), {}, "muxrt", "bf16")

    def test_paged_bf16_needs_matching_cache_and_accumulation(self):
        run = dict(engine="muxrt", sessions=4, context=1024, bf16_reduction=None,
                   paged_kv_dtype="BF16", paged_kv_bytes=128, paged_accumulation="FP32")
        verify(run, {}, "muxrt", "bf16", 128)
        from check_client_burst import matched_head
        self.assertFalse(matched_head(run))
        for dtype in ("BF16", "FP32"):
            verify(dict(run, paged_activation_dtype=dtype), {}, "muxrt", "bf16", 128)
            reported = dict(run, paged_logits_dtype=dtype)
            verify(reported, {}, "muxrt", "bf16", 128)
            self.assertEqual(matched_head(reported), dtype == "BF16")
        for key, value in (("paged_activation_dtype", "FP16"), ("paged_logits_dtype", "FP16"), ("paged_kv_dtype", "FP32"), ("paged_kv_bytes", 64),
                           ("paged_accumulation", "BF16"), ("bf16_reduction", "full")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(dict(run, **{key: value}), {}, "muxrt", "bf16", 128)
        for key in ("paged_kv_dtype", "paged_kv_bytes", "paged_accumulation"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify({k: v for k, v in run.items() if k != key}, {}, "muxrt", "bf16", 128)

    def test_reject_unmatched_stock(self):
        cfg = dict(dtype="torch.bfloat16", head_dtype="torch.bfloat16", kv_dtype="torch.bfloat16",
                   max_len=1024, kv_bytes=603979776, block_size=16, blocks=256, prefix=False,
                   speculative=False, sequences=4, temperature=0, ignore_eos=True, tp=1, pp=1, dp=1,
                   max_tokens=64, quantization=None, reduction={"bf16_reduced": False})
        run = dict(engine="vllm", runtime=cfg)
        verify(run, {}, "vllm", "bf16")
        for key, value in (("kv_dtype", "fp8"), ("prefix", True), ("speculative", True),
                           ("quantization", "compressed-tensors"), ("reduction", {"bf16_reduced": True})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(dict(run, runtime=dict(cfg, **{key: value})), {}, "vllm", "bf16")

    def test_burst_width_preserves_work_and_accounts_for_each_token(self):
        from staggered_panel import burst_panel, schedule_digest
        original = [[([i], 64) for i in range(4)], [([i], 64) for i in range(4, 8)]]
        digests = set()
        for width in (1, 2, 4):
            panel = burst_panel(original, width)
            digests.add(schedule_digest(panel))
            self.assertEqual([x for group in panel for x in group], sum(original, []))
            trials = [[dict(ns=list(range(1, 65)), tokens=[i]*64) for [i], _ in group]
                      for group in panel]
            rates, _, output, early = measure_stream(panel, trials, width)
            self.assertEqual((rates, early), ([width*1e9]*3, 0))
            self.assertEqual([row[0] for row in output], list(range(8)))
            if width != 4:
                with self.assertRaises(ValueError):
                    measure_stream(panel, trials)
            full = [{key:dict(ns=row["ns"], tokens=row["tokens"][:width])
                     for key, row in self.trial.items()} for _ in panel]
            self.assertEqual(len(measure(panel, full, width)[2]), 8)
        self.assertEqual(len(digests), 3)
        for width in (0, 3, 5):
            with self.assertRaises(ValueError):
                burst_panel(original, width)

    def test_stream_accounts_for_early_decode(self):
        rows = [dict(ns=list(range(start, start+640, 10)), tokens=[1]*64)
                for start in (1, 3, 5, 12)]
        rates, costs, answers, overlap = measure_stream(self.panel, [rows])
        self.assertEqual((len(answers), overlap), (4, 1))
        self.assertEqual(costs, [(12, 630, 642, 251)])
        self.assertEqual(rates, [8e9/12, 251e9/630, 256e9/642])
        self.assertEqual(intervals(costs, costs), [(0, 0)]*3)
        rows[1]["ns"][1] = 3
        with self.assertRaisesRegex(ValueError, "delivery stream"):
            measure_stream(self.panel, [rows])

    def test_stream_checks_ids_and_terminal_prefix(self):
        from io import BytesIO
        from pathlib import Path
        from types import SimpleNamespace
        from client_burst import streamed
        case = [([7], 2), ([8], 1)]
        frames = (b'{"id":"0","delta":{"index":0,"token_id":4}}\n'
                  b'{"id":"1","ok":{"token_ids":[6]}}\n'
                  b'{"id":"0","ok":{"token_ids":[4,5]}}\n')

        def replay(data):
            proc = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(data))
            return streamed(proc, Path("sample"), case, 0)

        self.assertEqual([r["tokens"] for r in replay(frames)], [[4, 5], [6]])
        for bad in (frames.replace(b'[4,5]', b'[7,5]'), frames.replace(b'"index":0', b'"index":2'),
                    frames.replace(b'"1"', b'"3"')):
            with self.assertRaises(ValueError):
                replay(bad)
