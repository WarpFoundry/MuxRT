import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from builders.graph.batch import decoder_pair, select, sha
from builders.graph.routes import package
from .graph_route_trials import bind
from .graph_routes import opening_batches, route_jobs
from .graph_layouts import matched_decoders
from .graph_gates import paired_timings


class SessionTiming(unittest.TestCase):
    def test_prefill_limits_share_a_session_without_changing_resume(self):
        from .graph_prefill import with_rows
        requests = []

        def sdk(request):
            requests.append(request)
            if "input" in request:
                return {"partial": {"token_ids": [1]}}, 2
            return {"ok": {"token_ids": [1]*17}}, 10

        modes = {n: with_rows(sdk, n) for n in (64, 512)}
        prompt = list(range(65))
        _, _, samples = paired_timings(modes, prompt)
        self.assertEqual(len(samples), 48)
        self.assertEqual([r["input"]["prefill_rows"] for r in requests[::2]], [64, 512, 512, 64]*14)
        for opening, resume in zip(requests[::2], requests[1::2], strict=True):
            self.assertEqual(opening["input"]["token_ids"], prompt)
            self.assertEqual(resume, dict(sequence=0, end=True, data=dict(max_new_tokens=16)))

    def test_repeats_follow_the_same_sdk_session(self):
        turns = []

        def sdk(name):
            def exchange(request):
                if "input" in request:
                    turns.append(name)
                    return {"partial": {"token_ids": [1]}}, 2
                return {"ok": {"token_ids": [1]*17}}, 10
            return exchange

        sessions = {n: sdk(n) for n in ("baseline", "candidate")}
        expected, medians, original = paired_timings(sessions, [1])
        order = turns.copy()
        turns.clear()
        ids, times, probe = paired_timings(sessions, [1], repeat=True)
        self.assertEqual((ids, times), (expected, medians))
        self.assertEqual(turns, [mode for mode in order for _ in range(2)])
        self.assertEqual(len(probe), 48)
        for i, sample in enumerate(probe):
            self.assertEqual(sample["previous"], order[7+i])
            self.assertEqual(sample["repeat"], dict(first_ms=2, next16_ms=10))
            self.assertNotIn("repeat", original[i])

    def test_reject_mismatched_warmup_repeat(self):
        with patch("replays.benchmarks.graph_gates._generate",
                   side_effect=[([1]*17, {}), ([2]*17, {})]):
            with self.assertRaisesRegex(ValueError, "repeated generation"):
                paired_timings(dict(baseline=None, candidate=None), [1], repeat=True)


def screening(policy):
    def phase():
        return {order: dict(speedup=1.2, wins=count, pairs=count)
                for order, count in (("pooled", 24), ("control_first", 12), ("candidate_first", 12))}
    return dict(schema="decoder-screen-v1", panels=2,
                results={str(n): dict(phases=dict(prefill=phase(), decode=phase()), rejected=[])
                         for n in policy["lengths"]},
                **{k: policy[k] for k in ("plans_sha256", "physical_nodes", "batch_size",
                                          "hardware", "host_sha256")})


class DecoderPlans(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.host = root/"muxrt"
        self.host.write_bytes(b"muxrt")
        self.folders = {name: root/name for name in ("baseline", "candidate")}
        for name, folder in self.folders.items():
            package = folder/"package"
            package.mkdir(parents=True)
            (folder/"deploy.json").write_text(json.dumps(dict(
                models=[dict(device="gpu", path="package", prewarm=False)])))
            for key in ("worker", "weights.bin"):
                (package/key).write_bytes(key.encode())
            phases = {p: dict(nodes=[0]) for p in ("prefill", "decode")}
            graph = dict(dtype="bf16", generation="greedy", nodes=[dict(shape=[32, 8])],
                         prefix=dict(fallback=None, prefill_rows=4 if name == "baseline" else 8))
            target = dict(max_sessions=1, native_worker="worker", session_mib={"$device": 4},
                          resident_mib={"$device": 449, "cpu:0": 256}, work_mib={"$device": 16},
                          worker_options=dict(graph=graph),
                          execution_plan=dict(tasks=dict(forward=dict(phases=phases))))
            (package/"muxrt_model.json").write_text(json.dumps(dict(
                files=["weights.bin", "worker"], targets=dict(cuda=target))))

    def test_equal_underreported_grants_are_not_valid_measurements(self):
        for folder in self.folders.values():
            path = folder/"package/muxrt_model.json"
            manifest = json.loads(path.read_bytes())
            manifest["targets"]["cuda"]["resident_mib"]["$device"] -= 1
            path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "device reservation"):
            decoder_pair(tuple(self.folders.values()), 8)

    @patch("replays.benchmarks.graph_workspace.trace")
    def test_workers_must_differ_on_a_fixed_deployment(self, trace):
        control, variant = (f/"package" for f in self.folders.values())
        trace.side_effect = [dict(width=8, steps=[], logits_sha256="a") for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "distinct"):
            matched_decoders(self.host, self.folders, [4, 8], workers=True)
        (variant/"worker").write_bytes(b"new")
        with self.assertRaisesRegex(ValueError, "fixed deployment"):
            matched_decoders(self.host, self.folders, [4, 8], workers=True)
        (variant/"muxrt_model.json").write_bytes((control/"muxrt_model.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "capacity"):
            matched_decoders(self.host, self.folders, [4, 17], workers=True)
        info = matched_decoders(self.host, self.folders, [4, 8], workers=True)
        self.assertEqual(info["task"], "decoder-worker-comparison")
        self.assertEqual(info["session_mib"], 4)

    @patch("replays.benchmarks.graph_workspace.trace")
    def test_trace_may_split_prompts_but_not_change_scores(self, trace):
        trace.side_effect = [dict(width=8, steps=[1, 2], logits_sha256="a"), dict(width=8, steps=[1], logits_sha256="a")]
        result = matched_decoders(self.host, self.folders, [4, 8])
        self.assertEqual(len(set(result["plans_sha256"])), 2)
        trace.side_effect = [dict(width=8, steps=[], logits_sha256=k) for k in ("a", "b")]
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            matched_decoders(self.host, self.folders, [4, 8])

    @patch("replays.benchmarks.graph_workspace.trace")
    def test_full_scores_use_the_measured_prompt_prefix(self, trace):
        trace.side_effect = [dict(width=8, steps=[], logits_sha256="a") for _ in range(2)]
        report = matched_decoders(self.host, self.folders, [2, 4], token_start=2)
        self.assertEqual(report["diagnostic"]["prompt_ids"], [2, 3, 4, 5])
        self.assertEqual([c.kwargs["prompt"] for c in trace.call_args_list], [[2, 3, 4, 5]]*2)

    @patch("replays.benchmarks.graph_workspace.trace")
    def test_cyclic_prompts_and_score_layouts(self, trace):
        folders = tuple(self.folders.values())
        path = folders[1]/"package/muxrt_model.json"
        data = json.loads(path.read_bytes())
        prefix = data["targets"]["cuda"]["worker_options"]["graph"]["prefix"]
        prefix.update(prefill_rows=4, score_windows={"n2": 7})
        path.write_text(json.dumps(data))
        for period in (0, True, 5, 17):
            with self.assertRaises(ValueError):
                matched_decoders(self.host, self.folders, [8, 16], token_start=4, token_period=period)
        trace.assert_not_called()
        trace.side_effect = [dict(width=8, steps=[], logits_sha256="a") for _ in range(2)]
        result = matched_decoders(self.host, self.folders, [8, 16], token_start=4, token_period=4)
        self.assertEqual(result["capacity"], 32)
        self.assertEqual(result["token_period"], 4)
        self.assertEqual(trace.call_args.kwargs["prompt"], [4, 5, 6, 7]*4)
        self.assertEqual(len(set(result["plans_sha256"])), 2)
        for tracing in (True, False):
            row = json.loads(route_jobs(folders[0]/"deploy.json", [16], tracing))
            self.assertEqual(row["input"]["token_ids"], [4, 5, 6, 7, 0, 1, 2, 3]*2)
        # State ownership still has to match, even for equal byte counts.
        prefix["history_pages"] = {"n0": 3}
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "same decoder"):
            decoder_pair(folders, 16)

    @patch("builders.graph.routes.hardware", return_value="gpu")
    def test_package_routes(self, _):
        self.host.write_bytes(b"host")
        folders = tuple(self.folders.values())
        policy = dict(decoder_pair(folders, 8), schema="decoder-lengths-v1", lengths=[4, 8],
                      hardware="gpu", host_sha256=sha(self.host), total_session_mib=8, max_session_mib=8,
                      total_device_mib=938, max_device_mib=938)
        dest = self.host.parent/"routed"
        with self.assertRaisesRegex(ValueError, "screening"):
            package(policy, self.host, *folders, dest, 8)
        for metric in (dict(wins=6), dict(speedup=1), dict(speedup=float("nan")), dict(pairs=24)):
            screen = screening(policy)
            screen["results"]["4"]["phases"]["decode"]["candidate_first"].update(metric)
            with self.assertRaises(ValueError):
                package(dict(policy, screening=screen), self.host, *folders, dest, 8)
        policy["screening"] = screening(policy)
        with self.assertRaisesRegex(ValueError, "local device"):
            package(policy, self.host, *folders, dest, 8, max_device_mib=937)
        for changes in (dict(max_device_mib=937), dict(total_device_mib=469), dict(device_reservation=None),
                        dict(lengths=[4, 6, 8]), dict(screening=dict(screening(policy), panels=1)),
                        dict(screening=dict(screening(policy), plans_sha256=["a"*64, "b"*64]))):
            with self.assertRaises(ValueError):
                package(dict(policy, **changes), self.host, *folders, dest, 8)
        for changes in (dict(lengths=[8, 4]), dict(lengths=[4, 4]), dict(lengths=[True]),
                        dict(host_sha256="bad"), dict(total_session_mib=4), dict(hardware="other")):
            with self.assertRaises(ValueError):
                package(dict(policy, **changes), self.host, *folders, dest, 8)
        with self.assertRaises(ValueError):
            package(policy, self.host, *folders[::-1], dest, 8)
        with self.assertRaises(ValueError):
            package(policy, self.host, *folders, dest, 7)
        self.assertFalse(dest.exists())
        # A second read could publish a different plan than the one audited.
        reads = []
        read = Path.read_bytes

        def snapshot(path):
            if path.name == "muxrt_model.json":
                reads.append(path)
            return read(path)

        with patch.object(Path, "read_bytes", snapshot):
            path = package(policy, self.host, *folders, dest, 8, max_device_mib=938)
        self.assertEqual(reads, [folder/"package/muxrt_model.json" for folder in folders])
        self.assertEqual([m["profile"] for m in json.loads(path.read_bytes())["models"]],
                         ["control", "candidate"])
        profiles = json.loads((dest/"package/muxrt_model.json").read_bytes())["targets"]["cuda"]
        self.assertEqual([p["input_max_items"]["forward"]["/token_ids"] for p in profiles],
                         [{"except": [4, 8]}, {"only": [4, 8]}])
        with self.assertRaises(ValueError):
            package(policy, self.host, *folders, dest, 8)

    @patch("builders.graph.routes.hardware", return_value="gpu")
    @patch("builders.graph.routes.inspect_shared")
    def test_shared_route(self, inspect, _):
        self.host.write_bytes(b"host")
        folders = tuple(self.folders.values())
        policy = dict(decoder_pair(folders, 8), schema="decoder-shared-lengths-v1", lengths=[4, 8],
                      hardware="gpu", host_sha256=sha(self.host), total_session_mib=4, max_session_mib=4,
                      total_device_mib=469, max_device_mib=469)
        policy["screening"] = screening(policy)
        dest = self.host.parent/"shared"
        with self.assertRaises(ValueError):
            package(policy, self.host, *folders, dest, 3)
        inspect.side_effect = ValueError("unsupported worker")
        with self.assertRaisesRegex(ValueError, "unsupported worker"):
            package(policy, self.host, *folders, dest, 4)
        self.assertFalse(dest.exists())
        inspect.side_effect = None
        path = package(policy, self.host, *folders, dest, 4)
        self.assertEqual(len(json.loads(path.read_bytes())["models"]), 1)
        target = json.loads((dest/"package/muxrt_model.json").read_bytes())["targets"]["cuda"]
        self.assertEqual(target["session_mib"]["$device"], 4)
        self.assertEqual(target["worker_options"]["graph"]["prefix"]["prefill_rows"], 4)
        route = target["worker_options"]["length_route"]
        self.assertEqual(route["prefix"]["prefill_rows"], 8)
        self.assertEqual(route["lengths"], [4, 8])

        self.assertEqual(len(bind(*folders, dest, policy, 8)), 64)
        with self.assertRaisesRegex(ValueError, "shared package"):
            bind(*folders, dest, dict(policy, lengths=[4]), 8)
        (dest/"package/worker").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "shared package"):
            bind(*folders, dest, policy, 8)

    @patch("builders.graph.batch.hardware", return_value="gpu")
    @patch("builders.graph.routes.hardware", return_value="gpu")
    @patch("builders.graph.routes.inspect_shared")
    def test_multi_session_route(self, inspect, *_):
        self.host.write_bytes(b"host")
        folders = tuple(self.folders.values())
        for folder in folders:
            path = folder/"package/muxrt_model.json"
            desc = json.loads(path.read_bytes())
            desc["targets"]["cuda"].update(max_sessions=4, step_batch={"forward": 4},
                                            open_batch=["forward"])
            path.write_text(json.dumps(desc))
        policy = dict(decoder_pair(folders, 8), schema="decoder-shared-batch-v1", lengths=[4, 8],
                      hardware="gpu", host_sha256=sha(self.host), total_session_mib=16, max_session_mib=16,
                      total_device_mib=529, max_device_mib=529)
        policy["screening"] = screening(policy)
        dest = self.host.parent/"shared"
        for change in (dict(total_session_mib=4), dict(batch_size=2), dict(schema="decoder-shared-lengths-v1")):
            with self.assertRaises(ValueError):
                package(dict(policy, **change), self.host, *folders, dest, 16)
        inspect.assert_not_called()
        path = package(policy, self.host, *folders, dest, 16)
        self.assertEqual(inspect.call_args.args[1]["max_sessions"], 4)
        chosen = dict(policy, schema="graph-routed-plan-v1", graph_sha256=bind(*folders, dest, policy, 8),
                      worker_sha256=policy["files_sha256"]["worker"],
                      weights_sha256=policy["files_sha256"]["weights.bin"])
        self.assertEqual(select(chosen, self.host, [*folders, dest], 16), path)
        with self.assertRaises(ValueError):
            select(chosen, self.host, [dest], 15)

        attention = dict(policy, schema="decoder-attention-v1")
        alternate = self.host.parent/"attention"
        package(attention, self.host, *folders, alternate, 16)
        self.assertEqual(inspect.call_args.args[1]["worker_options"]["length_route"]["batch_rule"],
                         "shared_attention")
        self.assertNotEqual(bind(*folders, alternate, attention, 8), chosen["graph_sha256"])
        with self.assertRaises(ValueError):
            bind(*folders, alternate, policy, 8)

        together = dict(policy, schema="decoder-unanimous-v1")
        folder = self.host.parent/"together"
        package(together, self.host, *folders, folder, 16)
        self.assertNotEqual(bind(*folders, folder, together, 8), chosen["graph_sha256"])
        with self.assertRaises(ValueError):
            bind(*folders, folder, policy, 8)

    def test_opening_batches_from_dispatch(self):
        rows = [dict(id=str(i), trace=[dict(turn=1, dispatch_us=100+i%2, batch_width=2)]) for i in range(4)]
        self.assertEqual(opening_batches(rows, 4), [[0, 2], [1, 3]])
        with self.assertRaises(ValueError):
            opening_batches(rows[:-1], 4)

    def test_reject_unmatched_plans_before_running_workers(self):
        for lengths in ([4], [4, 4], [4, 17]):
            with self.assertRaises(ValueError):
                matched_decoders(self.host, self.folders, lengths)
        package = self.folders["candidate"]/"package"
        for key in ("weights.bin", "worker"):
            (package/key).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "same decoder"):
                matched_decoders(self.host, self.folders, [4, 8])
            (package/key).write_bytes(key.encode())
        path = package/"muxrt_model.json"
        manifest = json.loads(path.read_bytes())
        manifest["targets"]["cuda"]["worker_options"]["graph"]["nodes"][0]["shape"][1] = 2
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "same decoder"):
            matched_decoders(self.host, self.folders, [4, 8])
