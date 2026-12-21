"""Offline validation for the graph/vLLM comparison protocol."""
from copy import deepcopy
import gzip
import json
from statistics import median
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from . import graph_baseline
from .graph_baseline import check_vllm, checkpoint_digest, digest, summarize, summarize_orders


def read(name):
    evidence = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint"
    return json.loads((evidence/(name+".json")).read_text())


class BaselineTest(unittest.TestCase):
    def test_worker_screen_replays_only_worker_difference(self):
        root = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint/prediction-window"
        for frontend in ("onnx", "pt2"):
            with gzip.open(root/f"{frontend}-vs.json.gz") as source:
                report = json.load(source)
            with tempfile.TemporaryDirectory() as tmp:
                audit = Path(tmp)/"audit.json"
                audit.write_text("{}")
                argv = ["bench", "host", "candidate", "source", str(audit), "--capacity", "640",
                        "--screen-worker", "control", "--turns", "16"]
                seen = []
                def record(args, engine, cases, cache):
                    seen.append((args.folder.name, args.turns))
                    return deepcopy(report["runs"][len(seen)-1])
                with (patch("sys.argv", argv), patch.object(graph_baseline, "environment", return_value={}),
                      patch.object(graph_baseline, "panel", return_value=[]),
                      patch.object(graph_baseline, "run", side_effect=record),
                      patch.object(graph_baseline, "check_package",
                                   side_effect=[report["identity"], report["control"]]),
                      patch("builtins.print") as output):
                    graph_baseline.main()
                self.assertEqual(seen, [(n, 16) for n in ("control", "candidate", "candidate", "control")])
                self.assertEqual(json.loads(output.call_args.args[0])["runs"], report["runs"])
                self.assertEqual(dict(report["control"], worker_sha256=report["identity"]["worker_sha256"]),
                                 report["identity"])
                self.assertNotEqual(report["control"], report["identity"])

    def test_worker_screen_respects_published_stream(self):
        root = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint/prompt-input"
        with gzip.open(root/"screen-smol-onnx.json.gz") as stream:
            report = json.load(stream)
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp)/"audit.json"
            audit.write_text("{}")
            argv = ["bench", "host", "candidate", "source", str(audit), "--screen-worker", "control"]
            def run(args, engine, cases, cache):
                self.assertTrue(args.published_stream)
                self.assertEqual(args.turns, 16)
                return dict(samples=[])
            with (patch("sys.argv", argv), patch.object(graph_baseline, "environment", return_value={}),
                  patch.object(graph_baseline, "panel", return_value=[]),
                  patch.object(graph_baseline, "run", side_effect=run) as calls,
                  patch.object(graph_baseline, "check_package",
                               side_effect=[report["identity"], report["control"]]) as checked,
                  patch("builtins.print")):
                graph_baseline.main()
            self.assertEqual(calls.call_count, 4)
            self.assertTrue(all(call.kwargs["profiled"] for call in checked.call_args_list))

    def test_recorded_direct_turns(self):
        root = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint/stream-turns"
        for frontend in ("onnx", "pt2"):
            with gzip.open(root/f"{frontend}-screen.json.gz") as source:
                runs = json.load(source)["runs"]
            self.assertEqual([r["runtime"].get("stream_turns", 1) for r in runs], [1, 16, 16, 1])
            self.assertEqual(len({r["peak_mib"] for r in runs}), 1)
            def outputs(run):
                return [(s["case"], s["length"], s["ids"]) for s in run["samples"]]
            for run in runs[1:]:
                self.assertEqual(outputs(run), outputs(runs[0]))
            for length in (16, 128, 512):
                times = [median(s["remaining_ms"] for s in run["samples"]
                                if s["length"] == length) for run in runs]
                self.assertLess(max(times[1:3]), min(times[::3]))


    @classmethod
    def setUpClass(cls):
        cls.report = read("vllm-multipage")

    def test_dual_reference_capture(self):
        for name in ("dual-reference", "device-bound"):
            with self.subTest(name=name):
                self.check_capture(name)

    def check_capture(self, name):
        import gzip
        import hashlib
        from .graph_baseline import check_sglang

        root = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint"/name
        decision = json.loads((root/"decision.json").read_bytes())
        promotion = json.loads((root/"promotion.json").read_bytes())
        self.assertIsNone(promotion["selected"])
        self.assertFalse(decision["passed"])
        native = []
        for engine, check in (("sglang", check_sglang), ("vllm", check_vllm)):
            reports = []
            for kind in ("answers", "perf"):
                data = gzip.decompress((root/f"{engine}-{kind}.json.gz").read_bytes())
                self.assertEqual(hashlib.sha256(data).hexdigest(),
                                 promotion["evidence"]["paired"][f"{engine}_{kind}_sha256"])
                reports.append(json.loads(data))
            answers, perf = reports
            if name == "device-bound":
                self.assertRegex(perf["device_sha256"], "^[0-9a-f]{64}$")
                self.assertRegex(perf["identity"]["plan_sha256"], "^[0-9a-f]{64}$")
                self.assertEqual(answers["device_sha256"], perf["device_sha256"])
            self.assertEqual(answers["identities"]["pt2"], perf["identity"])
            self.assertEqual(answers["identities"]["onnx"], perf["identity"])
            self.assertEqual(answers["answers"]["pt2"], answers["answers"]["onnx"])
            check(answers["reference"], capacity=640, generated=1)
            runs = perf["runs"]
            for run in runs[1:3]:
                check(run["runtime"], capacity=640)
            self.assertEqual(perf["by_order"], json.loads(json.dumps(summarize_orders(runs, engine))))
            self.assertEqual(perf["medians"], json.loads(json.dumps(summarize(runs, engine))))
            native.append((perf.get("device_sha256"), perf["identity"], answers["answers"]["pt2"], perf["prompts_sha256"],
                           [s["ids"] for s in runs[0]["samples"]]))
        self.assertEqual(*native)

    def test_sglang_single_stream_receipt(self):
        from .graph_baseline import check_sglang, reference_command
        cfg = dict(dtype="torch.bfloat16", head_dtype="torch.bfloat16", kv_dtype="torch.bfloat16",
                   max_len=640, block_size=16, prefix=False, speculative=False, quantization=None,
                   sequences=1, world_size=1, temperature=0, ignore_eos=True, max_tokens=16,
                   skip_tokenizer=True, stream_interval=1, bf16_reduced=False, eager=False,
                   capacity=672, attention="FlashInferAttnBackend", tied_head_equal=True)
        def check(runtime):
            check_sglang(dict(version="1.0.0", runtime=runtime), capacity=640)
        check(cfg)
        for field in set(cfg)-{"tied_head_equal"}:
            with self.subTest(field=field), self.assertRaises(ValueError):
                check({k: v for k, v in cfg.items() if k != field})
        for field, value in (("tied_head_equal", False), ("capacity", 4096), ("sequences", 4),
                             ("prefix", 0), ("bf16_reduced", True), ("max_tokens", 1), ("eager", True)):
            with self.assertRaises(ValueError):
                check(dict(cfg, **{field: value}))
        with self.assertRaises(ValueError):
            reference_command("sglang", "model", 16, 640, {}, capture=True)

    def test_device_and_plan_identity_match_installed_selection(self):
        import hashlib
        from types import SimpleNamespace
        from builders.graph.batch import select
        device = SimpleNamespace(hardware="GPU, driver, 12.0", queue="cuda:GPU-one")
        queue = hashlib.sha256(device.queue.encode()).hexdigest()
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(graph_baseline, "CudaDevice", return_value=device),
              patch("builders.graph.batch.CudaDevice", return_value=device)):
            root = Path(tmp)
            host = root/"muxrt"
            package = root/"package"
            package.mkdir()
            for path in (host, root/"tokenizer.json", root/"model.safetensors", root/"config.json",
                         package/"worker", package/"weights.bin"):
                path.write_bytes(path.name.encode())
            env = graph_baseline.environment(host, root)
            graph = dict(dtype="bf16", generation="greedy", nodes=[dict(op="embedding", shape=[640, 8])],
                         prefix=dict(fallback=None, page_rows=16, prefill_rows=512))
            target = dict(native_worker="worker", max_sessions=1, session_mib={"$device": 4},
                          worker_options=dict(graph=graph), state_spec=dict(groups=[]))
            manifest = dict(model="graph", tasks=["forward"], targets=dict(cuda=target), files=["weights.bin", "worker"])
            path = package/"muxrt_model.json"
            path.write_text(json.dumps(manifest))
            (root/"deploy.json").write_text(json.dumps(dict(models=[dict(device="gpu", path="package", prewarm=False)])))
            audit = dict(graph_sha256=hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest(),
                         weights_sha256=digest(package/"weights.bin"), checkpoint_sha256=digest(root/"model.safetensors"),
                         config_sha256=digest(root/"config.json"), verified_parameters=1)
            measured = graph_baseline.check_package(root, root, audit, capacity=640)
            artifact = {k: measured[k] for k in ("worker_sha256", "manifest_sha256", "weights_sha256", "session_mib")}
            artifact["graph_sha256"] = measured["plan_sha256"]
            policy = dict(**env, artifact=artifact, schema="graph-decoder-v1", max_session_mib=4)
            self.assertEqual(select(policy, host, [root], 4), root/"deploy.json")
            device.queue = "cuda:GPU-two"
            with self.assertRaisesRegex(ValueError, "different host or CUDA device"):
                select(policy, host, [root], 4)
            device.queue = "cuda:GPU-one"
            graph["prefix"]["prefill_rows"] = 32
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "one measured graph"):
                select(policy, host, [root], 4)

    def test_qualification_uses_the_published_profile(self):
        from types import SimpleNamespace
        from .graph_baseline import bind_stream

        identity = dict(direct_stream=dict(turns=16, cpu_placement="pair"))
        args = SimpleNamespace(turns=None, cpu_placement=None)
        bind_stream(args, identity, identity)
        self.assertEqual((args.turns, args.cpu_placement), (16, "pair"))
        args.host = "muxrt"
        env = {"MUXRT_CPU_PLACEMENT": "pair"}
        command = graph_baseline.stream_command(args, "deploy.json", env)
        self.assertEqual(command, ["muxrt", "stream", "deploy.json", "--reuse"])
        self.assertNotIn("MUXRT_CPU_PLACEMENT", env)
        with self.assertRaisesRegex(ValueError, "different"):
            bind_stream(args, identity, {})
        for override in (dict(turns=1), dict(cpu_placement="compact")):
            with self.assertRaisesRegex(ValueError, "override"):
                bind_stream(SimpleNamespace(**override), identity)
        args = SimpleNamespace()
        bind_stream(args, {})
        self.assertEqual((args.turns, args.cpu_placement), (1, "inherit"))

    def test_unprofiled_launch_retains_requested_placement_and_turns(self):
        from types import SimpleNamespace
        args = SimpleNamespace(host="host", turns=8, cpu_placement="compact")
        graph_baseline.bind_stream(args, {})
        env = {}
        self.assertEqual(graph_baseline.stream_command(args, "deploy", env),
                         ["host", "stream", "deploy", "--reuse", "--turns", "8"])
        self.assertEqual(env["MUXRT_CPU_PLACEMENT"], "compact")

    def test_measured_manifest_cannot_redirect_runtime(self):
        from .graph_baseline import measured_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"package").mkdir()
            manifest = dict(model="graph", tasks=["forward"], files=["worker", "weights.bin"],
                            targets=dict(cuda=dict(native_worker="worker")))
            path = root/"package/muxrt_model.json"
            path.write_text(json.dumps(manifest))
            deploy = root/"deploy.json"
            model = dict(path="package", device="gpu", prewarm=False)
            for bad in (dict(path="unmeasured"), dict(prewarm=0), dict(device="cpu")):
                deploy.write_text(json.dumps(dict(models=[dict(model, **bad)])))
                with self.assertRaisesRegex(ValueError, "audited"):
                    measured_manifest(root)
            deploy.write_text(json.dumps(dict(models=[model])))
            self.assertEqual(measured_manifest(root), manifest)
            manifest["targets"]["cuda"]["native_worker"] = "unmeasured"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "unexpected"):
                measured_manifest(root)

    def test_shared_timing_requires_distinct_imports_and_same_deployment(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from .graph_quality import frontend_pair
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(source=root, frontends=[root/"net.onnx", root/"net.pt2"])
            for fmt, path in zip(("onnx", "pt2"), args.frontends):
                folder = root/fmt
                folder.mkdir()
                path.write_text(fmt)
                (folder/"mapping.json").write_text(fmt)
                (folder/"audit").write_text("{}")
                setattr(args, fmt, folder)
                setattr(args, fmt+"_audit", folder/"audit")
            with patch("replays.benchmarks.graph_quality.check_package", return_value={"worker": "w"}):
                self.assertEqual(frontend_pair(args)["comparison"], "frontends-v1")
                with patch("replays.benchmarks.graph_quality.check_package", side_effect=[{}, {"worker": "x"}]):
                    with self.assertRaisesRegex(ValueError, "identical deployment"):
                        frontend_pair(args)
                args.pt2 = args.onnx
                with self.assertRaisesRegex(ValueError, "independent deployments"):
                    frontend_pair(args)

    def test_independent_order_reports_match_raw_timings(self):
        for panel in ("quality-gate", "parallel-quality", "prefill-sweep"):
            raw = "abba-512" if panel == "prefill-sweep" else "abba"
            perf = read(panel+"/"+raw)
            result = read("release-parity/orders/"+panel)
            self.assertEqual(result["manifest_sha256"], perf["identity"]["manifest_sha256"])
            self.assertEqual(result["policy"], "decoder-parity-v2")
            for name, table in summarize_orders(perf["runs"]).items():
                for length, row in table.items():
                    item = result["by_prompt_tokens"][str(length)]["by_order"][name]
                    self.assertAlmostEqual(item["first_speedup"], row["relative_prompt_ids_per_s"])
                    self.assertAlmostEqual(item["decode_speedup"], row["relative_decode_ids_per_s"])

    def test_order_medians_keep_reverse_regression_visible(self):
        runs = deepcopy(self.report["runs"])
        for run, ms in zip(runs, (1, 4, 4, 5), strict=True):
            for sample in run["samples"]:
                sample.update(first_ms=ms, remaining_ms=ms)
        orders = summarize_orders(runs)
        for metric in ("relative_prompt_ids_per_s", "relative_decode_ids_per_s"):
            self.assertGreater(summarize(runs)[128][metric], 1)
            self.assertGreater(orders["muxrt_first"][128][metric], 1)
            self.assertLess(orders["vllm_first"][128][metric], 1)
        with self.assertRaises(ValueError):
            summarize_orders(runs[:2])

    def test_joint_quality_and_performance_identity(self):
        answers, perf, result = (read("quality-gate/"+k) for k in ("answers", "abba", "result"))
        for key in ("hardware", "capacity", "tokenizer_sha256", "host_sha256", "sdk_sha256"):
            self.assertEqual(answers[key], perf[key])
        self.assertEqual(answers["identities"]["fused"], perf["identity"])
        self.assertEqual(result["manifest_sha256"], perf["identity"]["manifest_sha256"])
        check_vllm(answers["reference"], capacity=640, generated=1)
        for run in perf["runs"][1:3]:
            check_vllm(run["runtime"], capacity=640)
            with self.assertRaises(ValueError):
                check_vllm(run["runtime"])
            cfg = dict(answers["reference"]["runtime"], max_tokens=16)
            self.assertEqual(run["runtime"], dict(answers["reference"], runtime=cfg))
        self.assertEqual(perf["medians"], json.loads(json.dumps(summarize(perf["runs"]))))
        self.assertFalse(result["passed"])
        self.assertIn("no_score_drop_vs_vllm", result["failures"])

    def test_parallel_quality_diagnostics(self):
        from .graph_quality import disagreements
        root = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint/parallel-quality"
        answers, perf, result, scores, control = (read("parallel-quality/"+k)
            for k in ("answers", "abba", "result", "scores", "control"))
        self.assertEqual(answers["projection_fusion"], "parallel_linear")
        self.assertEqual(answers["identities"]["fused"], perf["identity"])
        self.assertEqual(scores["answers_sha256"], digest(root/"answers.json"))
        indices = disagreements(answers["answers"], result["quality"]["questions"])
        self.assertEqual(indices, [row["index"] for row in scores["rows"]])
        self.assertEqual(control["disagreements"], len(indices))
        self.assertEqual(control["changes"], result["quality"]["changes_from"]["vllm"])
        for actual, detail in zip(scores["rows"], control["rows"], strict=True):
            self.assertEqual(actual["length"], detail["length"])
            for engine in ("plain", "fused", "vllm"):
                ranked = actual[engine]
                self.assertEqual(len(dict(ranked)), 8)
                self.assertEqual(ranked[0][0], answers["answers"][engine][actual["index"]])
                self.assertEqual(ranked[0][1]-ranked[1][1], detail[engine]["lead"])
        with self.assertRaisesRegex(ValueError, "invalid answer panel"):
            disagreements(dict(answers["answers"], fused=[]), result["quality"]["questions"])

    def test_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            single = source/"model.safetensors"
            single.write_bytes(b"old")
            self.assertEqual(checkpoint_digest(source), digest(single))
            index = source/"model.safetensors.index.json"
            index.write_text(json.dumps(dict(weight_map=dict(a="a.safetensors", b="b.safetensors"))))
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                checkpoint_digest(source)
            single.rename(source/"a.safetensors")
            second = source/"b.safetensors"
            second.write_bytes(b"second")
            before = checkpoint_digest(source)
            second.write_bytes(b"changed")
            self.assertNotEqual(checkpoint_digest(source), before)
            index.write_text(json.dumps(dict(weight_map=dict(a="../bad.safetensors"))))
            with self.assertRaisesRegex(ValueError, "shard name"):
                checkpoint_digest(source)

    def test_reject_unmatched_settings(self):
        settings = self.report["runs"][1]["runtime"]
        check_vllm(settings)
        for key, val in (("dtype", "torch.float16"), ("kv_dtype", "torch.float8"),
                         ("prefix", True), ("speculative", True), ("temperature", 1.0),
                         ("quantization", "fp4"), ("blocks", 1), ("max_len", 512), ("tp", 2)):
            altered = deepcopy(settings)
            altered["runtime"][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_vllm(altered)

    def paired_versions(self, earlier, later):
        previous, current = read(earlier+"-reference"), read(later+"-reference")
        workers = previous.pop("worker_sha256"), current.pop("worker_sha256")
        self.assertEqual(previous, current)
        for rows in (128, 512):
            before, after = [read(f"vllm-{name}{rows}") for name in (earlier, later)]
            for report, worker in zip((before, after), workers, strict=True):
                self.assertEqual(worker, report["identity"]["worker_sha256"])
                self.assertEqual(report["identity"]["prefill_rows"], rows)
                self.assertEqual(report["medians"], json.loads(json.dumps(summarize(report["runs"]))))
            for key in ("prompts_sha256", "hardware", "capacity", "seed", "generated", "mismatched_cases"):
                self.assertEqual(before[key], after[key])
            for key in ("weights_sha256", "graph_sha256", "checkpoint_sha256", "config_sha256"):
                self.assertEqual(before["identity"][key], after["identity"][key])
            for a, b in zip(before["runs"], after["runs"], strict=True):
                self.assertEqual(a["engine"], b["engine"])
                self.assertEqual(a["runtime"], b["runtime"])
                for left, right in zip(a["samples"], b["samples"], strict=True):
                    for key in ("case", "length", "ids"):
                        self.assertEqual(left[key], right[key])
            yield rows, before, after

    def test_gate_candidate_preserves_outputs(self):
        reference = {}
        for tag, pairs in (("plain", 0), ("paired", 30)):
            report = read(f"vllm-gate-{tag}")
            self.assertEqual(report["medians"], json.loads(json.dumps(summarize(report["runs"]))))
            for key in ("prompts_sha256", "hardware", "generated", "capacity", "mismatched_cases"):
                self.assertEqual(report[key], reference.setdefault(key, report[key]))
            for key in ("worker_sha256", "weights_sha256", "checkpoint_sha256", "config_sha256", "prefill_rows"):
                value = report["identity"][key]
                self.assertEqual(value, reference.setdefault(key, value))
            for run in report["runs"]:
                if run["engine"] == "vllm":
                    check_vllm(run["runtime"])
                ids = [(s["case"], s["length"], s["ids"]) for s in run["samples"]]
                self.assertEqual(len(ids), 24)
                self.assertEqual(ids, reference.setdefault(run["engine"], ids))
            for length in (16, 128, 512):
                activity = read(f"gate-{tag}-{length}-activity")
                for key in ("worker_sha256", "graph_sha256", "weights_sha256"):
                    self.assertEqual(activity[key], report["identity"][key])
                self.assertEqual(activity["generated"], reference.setdefault(length, activity["generated"]))
                for phase, steps in (("prefill", 1), ("decode", 15)):
                    calls = activity[phase]["mean_request"]["launches"]
                    self.assertEqual(calls.get("gated_projection", 0), pairs*steps)
                    self.assertEqual(calls["compute"], (90-pairs)*steps)
                    self.assertEqual(calls["tiled_projection"]+calls.get("block_projection", 0),
                                     (211-2*pairs)*steps)

    def test_shared_value_staging(self):
        controls = {}
        for tag in ("base", "async"):
            report = read(f"vllm-value-{tag}")
            self.assertEqual(report["medians"], json.loads(json.dumps(summarize(report["runs"]))))
            self.assertEqual([run["engine"] for run in report["runs"]], ["muxrt", "vllm", "vllm", "muxrt"])
            for run in report["runs"]:
                if run["engine"] == "vllm":
                    check_vllm(run["runtime"])
                ids = [(r["case"], r["length"], r["ids"]) for r in run["samples"]]
                self.assertEqual(len(ids), 24)
                self.assertEqual(ids, controls.setdefault(run["engine"], ids))
            identity = report["identity"].copy()
            worker = identity.pop("worker_sha256")
            self.assertEqual(identity, controls.setdefault("identity", identity))
            for key in ("hardware", "prompts_sha256", "mismatched_cases"):
                self.assertEqual(report[key], controls.setdefault(key, report[key]))
            for length in (16, 128, 512):
                activity = read(f"value-{tag}-{length}-activity")
                self.assertEqual(activity["worker_sha256"], worker)
                for field in ("weights_sha256", "graph_sha256"):
                    self.assertEqual(activity[field], identity[field])
                self.assertEqual(activity["generated"], controls.setdefault(length, activity["generated"]))
                self.assertEqual(activity["prompt_tokens"], length)
                step = activity["decode"]["mean_request"]
                flag = "" if tag == "base" else (",true" if length >= 128 else ",false")
                self.assertEqual(step["specializations"][f"causal_attention<1{flag}>"]["launches"], 450)
                self.assertEqual(step["launches"]["tiled_projection"], 211*15)
                self.assertEqual(step["launches"]["rms_rows"], 61*15)

    def test_projection_setup_and_decode(self):
        for rows, _, new in self.paired_versions("query", "panels"):
            for length in ([512] if rows == 128 else [16, 512]):
                suffix = "" if length == 512 else f"-{length}"
                control, observed = [read(f"{name}{rows}{suffix}-activity") for name in ("query", "panels")]
                for key in ("generated", "weights_sha256", "graph_sha256", "prompt_blocks", "decode_steps"):
                    self.assertEqual(control[key], observed[key])
                for key in ("worker_sha256", "weights_sha256"):
                    self.assertEqual(observed[key], new["identity"][key])
                setup = observed["setup"]["pack_projection"]
                self.assertEqual(setup["launches"], 210)
                self.assertGreater(setup["kernel_us"], 0)
                for phase in ("prefill", "decode"):
                    launches = observed[phase]["mean_request"]["launches"]
                    self.assertEqual(control[phase]["mean_request"]["launches"], launches)
                    self.assertNotIn("pack_projection", launches)
                kernels = observed["decode"]["mean_request"]["specializations"]
                steps = observed["decode_steps"]
                self.assertEqual(kernels["tiled_projection<12,true>"]["launches"], 210*steps)
                self.assertEqual(kernels["tiled_projection<12,false>"]["launches"], steps)

    def test_attention_dispatch(self):
        for rows, _, new in self.paired_versions("runmap", "query"):
            for length in ([512] if rows == 128 else [16, 511, 512]):
                suffix = "" if length == 512 else f"-{length}"
                report = read(f"query{rows}{suffix}-activity")
                self.assertEqual(report["worker_sha256"], new["identity"]["worker_sha256"])
                self.assertEqual(report["prompt_tokens"], length)
                prefill = report["prefill"]["mean_request"]
                kernels = prefill["specializations"]
                self.assertEqual(kernels["causal_attention<8>"]["launches"], 30*len(report["prompt_blocks"]))
                self.assertEqual(kernels.get("causal_attention<1>", {}).get("launches", 0),
                                 30 if length == 511 else 0)
                decode = report["decode"]["mean_request"]["specializations"]
                self.assertNotIn("causal_attention<8>", decode)
                self.assertEqual(decode["causal_attention<1>"]["launches"], 30*report["decode_steps"])

    def test_projection_and_page_runs(self):
        for rows, before, after in self.paired_versions("slots", "runmap"):
            a, b = [read(f"{name}{rows}-activity") for name in ("slots", "runmap")]
            self.assertEqual(a["generated"], b["generated"])
            for report, timing in ((a, before), (b, after)):
                for key in ("worker_sha256", "weights_sha256"):
                    self.assertEqual(report[key], timing["identity"][key])
                self.assertEqual(report["prompt_blocks"], [rows]*(512//rows))
                request = report["prefill"]["mean_request"]
                self.assertAlmostEqual(request["span_us"], request["inter_step_gap_us"] +
                                       report["prefill"]["mean_span_us"]*(512//rows))
            old = a["prefill"]["mean_request"]["launches"]
            new = b["prefill"]["mean_request"]["launches"]
            self.assertEqual(old["map_page"], 61*32)
            self.assertEqual(new["map_pages"], 61*(512//rows))
            self.assertEqual(new.get("block_projection", 0), 150 if rows == 512 else 0)
            self.assertEqual(new.get("block_projection", 0)+new["tiled_projection"], old["tiled_projection"])
            self.assertNotIn("block_projection", b["decode"]["mean_request"]["launches"])

    def test_scratch_preserves_outputs(self):
        before, after = read("block-reference"), read("slots-reference")
        for report in (before, after):
            report.pop("worker_sha256")
        self.assertEqual(before, after)
        baseline = read("vllm-block128")
        policies = set()
        for rows, budget in ((128, 25), (512, 65)):
            result = read(f"vllm-slots{rows}")
            identity = result["identity"]
            self.assertEqual(identity["prefill_rows"], rows)
            self.assertEqual(identity["session_mib"], budget)
            policies.add(identity["graph_without_prefill_rows_sha256"])
            self.assertEqual(result["prompts_sha256"], baseline["prompts_sha256"])
            self.assertEqual(result["medians"], json.loads(json.dumps(summarize(result["runs"]))))
            for old, new in zip(baseline["runs"], result["runs"], strict=True):
                self.assertEqual(old["engine"], new["engine"])
                self.assertEqual([s["ids"] for s in old["samples"]], [s["ids"] for s in new["samples"]])
        self.assertEqual(len(policies), 1)

    def test_wide_blocks_preserve_trajectories(self):
        wide = read("vllm-block128")
        screen = read("block512-screen")
        self.assertEqual(wide["identity"]["prefill_rows"], 128)
        self.assertEqual(screen["identity"]["prefill_rows"], 512)
        self.assertEqual(json.loads(json.dumps(summarize(wide["runs"]))), wide["medians"])
        for report in (wide, screen):
            self.assertEqual(report["prompts_sha256"], self.report["prompts_sha256"])
            for key in ("checkpoint_sha256", "weights_sha256", "config_sha256"):
                self.assertEqual(report["identity"][key], self.report["identity"][key])
        for old, new in zip(self.report["runs"], wide["runs"], strict=True):
            self.assertEqual(old["engine"], new["engine"])
            self.assertEqual([s["ids"] for s in old["samples"]], [s["ids"] for s in new["samples"]])
            if new["engine"] == "muxrt":
                self.assertEqual([s["ids"] for s in new["samples"]], [s["ids"] for s in screen["samples"]])
            else:
                check_vllm(new["runtime"])

    def test_report(self):
        runs = self.report["runs"]
        self.assertEqual([row["engine"] for row in runs], ["muxrt", "vllm", "vllm", "muxrt"])
        self.assertEqual(json.loads(json.dumps(summarize(runs))), self.report["medians"])
        for row in runs:
            self.assertEqual(len(row["samples"]), 24)
            self.assertTrue(all(len(s["ids"]) == 16 for s in row["samples"]))
        for first, last in ((0, 3), (1, 2)):
            self.assertEqual([s["ids"] for s in runs[first]["samples"]],
                             [s["ids"] for s in runs[last]["samples"]])
        self.assertEqual(self.report["mismatched_cases"],
                         [a["case"] for a,b in zip(runs[0]["samples"], runs[1]["samples"], strict=True)
                          if a["ids"] != b["ids"]])

    def test_large_vocab_reduction(self):
        before, after = [read("qwen3-vllm-"+mode) for mode in ("warp", "block")]
        profiles = [read("qwen3-profile-"+mode) for mode in ("warp", "block")]
        self.assertEqual(profiles[0]["generated"], profiles[1]["generated"])
        for report, profile in zip((before, after), profiles, strict=True):
            for key in ("worker_sha256", "graph_sha256", "weights_sha256"):
                self.assertEqual(profile[key], report["identity"][key])
            self.assertEqual(report["medians"], json.loads(json.dumps(summarize(report["runs"]))))
            a, b, c, d = report["runs"]
            check_vllm(b["runtime"])
            self.assertEqual(b["runtime"], c["runtime"])
            self.assertEqual(len(a["samples"]), 24)
            self.assertEqual(report["mismatched_cases"], [
                x["case"] for x, y in zip(a["samples"], b["samples"], strict=True)
                if x["ids"] != y["ids"]])
            for left, right in ((a, d), (b, c)):
                self.assertEqual([s["ids"] for s in left["samples"]], [s["ids"] for s in right["samples"]])
        for key in ("hardware", "prompts_sha256", "mismatched_cases", "capacity", "generated"):
            self.assertEqual(before[key], after[key])
        self.assertNotEqual(before["identity"].pop("worker_sha256"), after["identity"].pop("worker_sha256"))
        self.assertEqual(before["identity"], after["identity"])
        for a, b in zip(before["runs"], after["runs"], strict=True):
            self.assertEqual(a["runtime"], b["runtime"])
            for x, y in zip(a["samples"], b["samples"], strict=True):
                for key in ("case", "length", "ids"):
                    self.assertEqual(x[key], y[key])

    def test_memory_bounded_selection_matches_unpacked_generation(self):
        root = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint/measured-workspace"
        for model in ("smol", "qwen"):
            folder = root/model
            policy = json.loads((folder/"policy.json").read_bytes())
            with gzip.open(folder/"stream.json.gz") as f:
                comparison = json.load(f)
            control, packed = comparison["uncapped"], comparison["capped"]
            a, b = control["identity"], packed["identity"]
            self.assertEqual(policy["artifact"]["manifest_sha256"], b["manifest_sha256"])
            self.assertEqual(policy["artifact"]["graph_sha256"], b["plan_sha256"])
            self.assertEqual(policy["host_sha256"], comparison["host_sha256"])
            for field in ("direct_stream", "checkpoint_sha256", "worker_sha256", "weights_sha256", "prefill_rows"):
                self.assertEqual(a[field], b[field])
            self.assertLessEqual(b["session_mib"], policy["max_session_mib"])
            self.assertLess(policy["max_session_mib"], a["session_mib"])
            self.assertLess(b["workspace_bytes"], a["workspace_bytes"])
            self.assertLess(b["diagnostic_rows"], packed["trace"]["positions"]-1)
            for field in ("ids", "logits_sha256", "positions", "width"):
                self.assertEqual(control["trace"][field], packed["trace"][field])
            self.assertLess(max(r["peak_mib"] for r in packed["runs"]),
                            min(r["peak_mib"] for r in control["runs"]))
            def outputs(run):
                return [(row["case"], row["length"], row["ids"]) for row in run["samples"]]
            expected = outputs(control["runs"][0])
            self.assertEqual(len(expected), 24)
            for run in control["runs"] + packed["runs"]:
                self.assertEqual(outputs(run), expected)

    def test_diagnostic_workspace(self):
        report = read("qwen3-workspace")
        ref = read("qwen3-vllm-block")
        self.assertEqual(report["prompts_sha256"], ref["prompts_sha256"])
        self.assertEqual(report["order"], ["uncapped", "capped", "capped", "uncapped"])
        before, after = [report[k]["identity"] for k in ("uncapped", "capped")]
        for k in ("checkpoint_sha256", "config_sha256", "worker_sha256", "weights_sha256", "prefill_rows"):
            self.assertEqual(before[k], after[k])
        left, right = [report[k]["trace"] for k in ("uncapped", "capped")]
        self.assertEqual(left["steps"], ["prefill", "decode"])
        self.assertEqual(right["steps"], ["prefill", "prefill", "decode"])
        for key in ("logits_sha256", "ids", "positions", "width"):
            self.assertEqual(left[key], right[key])
        self.assertEqual((left["positions"], left["width"]), (20, 151936))
        self.assertIsNone(before["diagnostic_rows"])
        self.assertEqual(after["diagnostic_rows"], 17)
        self.assertLess(after["workspace_bytes"], before["workspace_bytes"])
        self.assertLess(after["session_mib"], before["session_mib"])
        for mode in ("uncapped", "capped"):
            self.assertEqual(len(report[mode]["runs"]), 2)
            for run in report[mode]["runs"]:
                for x, y in zip(run["samples"], ref["runs"][0]["samples"], strict=True):
                    for key in ("case", "length", "ids"):
                        self.assertEqual(x[key], y[key])

    def test_shared_greedy_scan(self):
        report, ref = read("qwen3-vllm-split"), read("qwen3-vllm-block")
        sdk, batch = read("qwen3-split-sdk"), read("smollm2-split-batch")
        self.assertEqual(report["identity"]["worker_sha256"], batch["worker_sha256"])
        self.assertEqual(batch["widths"], [1, 2])
        self.assertEqual(batch["shared_requests"][1], {"prefill": 2, "decode": 2})
        self.assertEqual(sdk["max_absolute_error"], 0)
        self.assertEqual(sdk["workers_sha256"]["candidate"], batch["worker_sha256"])
        self.assertEqual(sdk["files_sha256"]["weights.bin"], report["identity"]["weights_sha256"])
        for mode, name in (("baseline", "rows"), ("candidate", "split")):
            profile = read("qwen3-profile-"+name)
            self.assertEqual(profile["worker_sha256"], sdk["workers_sha256"][mode])
            self.assertEqual(profile["graph_sha256"], report["identity"]["graph_sha256"])
            for phase in ("prefill", "decode"):
                costs = profile[phase]["mean_kernel_us"]
                self.assertEqual("argmax" in costs, mode == "candidate")
                self.assertAlmostEqual(profile[phase]["mean_sampling_us"],
                                       costs["argmax_token"]+costs.get("argmax", 0))
        self.assertEqual(report["prompts_sha256"], ref["prompts_sha256"])
        self.assertEqual(report["mismatched_cases"], ref["mismatched_cases"])
        self.assertEqual(report["medians"], json.loads(json.dumps(summarize(report["runs"]))))
        for a, b in zip(report["runs"], ref["runs"], strict=True):
            self.assertEqual(a["runtime"], b["runtime"])
            for x, y in zip(a["samples"], b["samples"], strict=True):
                for key in ("case", "length", "ids"):
                    self.assertEqual(x[key], y[key])

    def test_wide_attention_staging(self):
        from statistics import median
        before = read("qwen3-vllm-split")
        after = read("qwen3-vllm-attention")
        sdk = read("qwen3-attention-sdk")
        profiles = read("qwen3-attention-profiles")
        self.assertEqual(after["medians"], json.loads(json.dumps(summarize(after["runs"]))))
        self.assertEqual(before["prompts_sha256"], after["prompts_sha256"])
        self.assertEqual(before["mismatched_cases"], after["mismatched_cases"])
        for a, b in zip(before["runs"], after["runs"], strict=True):
            self.assertEqual(a["runtime"], b["runtime"])
            for x, y in zip(a["samples"], b["samples"], strict=True):
                self.assertEqual((x["case"], x["length"], x["ids"]), (y["case"], y["length"], y["ids"]))
        for mode, report, width in (("baseline", before, 0), ("candidate", after, 128)):
            worker = report["identity"]["worker_sha256"]
            self.assertEqual(sdk["workers_sha256"][mode], worker)
            for n in ("16", "128", "512"):
                trial = sdk["reports"][n]
                samples = [s for s in trial["samples"] if s["mode"] == mode]
                self.assertEqual([s["pair"] for s in samples], list(range(24)))
                for key in ("first_ms", "next16_ms"):
                    self.assertEqual(median(s[key] for s in samples), trial["medians"][mode][key])
                profile = profiles[n][mode]
                self.assertEqual(profile["worker_sha256"], worker)
                self.assertEqual(profile["generated"], trial["ids"][:16])
                records = profile["decode_attention"]
                self.assertEqual([r["context"] for r in records], list(range(int(n)+1, int(n)+16)))
                self.assertTrue(all(r["launches"] == 28 and r["head_width"] == 128 and
                                    r["staged_width"] == width for r in records))
                self.assertAlmostEqual(sum(r["kernel_us"] for r in records)/15,
                                       profile["decode"]["mean_kernel_us"]["causal_attention"])

    def test_device_projection_grid(self):
        from statistics import median
        sdk = read("qwen3-projection-paired")
        before, after = read("qwen3-vllm-attention"), read("qwen3-vllm-grid")
        base, grid = read("qwen3-projection-base"), read("qwen3-projection-grid")
        trial = read("qwen3-projection-qualification")
        for mode, profile, panel in (("baseline", base, before), ("candidate", grid, after)):
            self.assertEqual(sdk["workers_sha256"][mode], profile["worker_sha256"])
            for key in ("worker_sha256", "graph_sha256", "weights_sha256"):
                self.assertEqual(profile[key], panel["identity"][key])
            for result in sdk["reports"].values():
                samples = [s for s in result["samples"] if s["mode"] == mode]
                self.assertEqual([s["pair"] for s in samples], list(range(24)))
                for key in ("first_ms", "next16_ms"):
                    self.assertEqual(median(s[key] for s in samples), result["medians"][mode][key])
        self.assertEqual(base["generated"], grid["generated"])
        self.assertEqual(grid["generated"], trial["generated"])
        self.assertEqual(grid["worker_sha256"], trial["worker_sha256"])
        self.assertFalse(trial["qualification"]["accepted"])
        self.assertTrue(any(len(row["medians_ms"]) == 3 for row in trial["projection_choices"]))
        kernels = {row["kernel"] for row in grid["verified_projections"]}
        self.assertIn("block_projection<true,8>", kernels)
        self.assertIn("block_projection<true,4>", kernels)
        self.assertTrue(any(k.startswith("tiled_projection<16,true,") for k in kernels))
        self.assertEqual(after["medians"], json.loads(json.dumps(summarize(after["runs"]))))
        self.assertEqual(before["prompts_sha256"], after["prompts_sha256"])
        self.assertEqual(before["mismatched_cases"], after["mismatched_cases"])
        for a, b in zip(before["runs"], after["runs"], strict=True):
            self.assertEqual(a["runtime"], b["runtime"])
            for x, y in zip(a["samples"], b["samples"], strict=True):
                for key in ("case", "length", "ids"):
                    self.assertEqual(x[key], y[key])

    def test_private_rms_rotary(self):
        from statistics import median
        sdk = read("qwen3-rms-sdk")
        base, fused = read("qwen3-rms-control"), read("qwen3-rms-fused")
        before, after = read("qwen3-vllm-grid"), read("qwen3-vllm-rotary")
        self.assertEqual(sdk["pairs"], 56)
        self.assertEqual((sdk["trace"]["positions"], sdk["trace"]["width"]), (20, 151936))
        for key in ("worker_sha256", "weights_sha256", "host_sha256", "generated"):
            self.assertEqual(base[key], fused[key])
        for key in ("worker_sha256", "weights_sha256", "graph_sha256"):
            self.assertEqual(fused[key], after["identity"][key])
        self.assertEqual(base["graph_sha256"], before["identity"]["graph_sha256"])
        self.assertEqual(sdk["files_sha256"]["worker"], fused["worker_sha256"])
        self.assertEqual(sdk["files_sha256"]["weights.bin"], fused["weights_sha256"])
        for phase, steps in (("prefill", 1), ("decode", 15)):
            launches = dict(base[phase]["mean_request"]["launches"])
            self.assertEqual(launches.pop("rotate"), steps*sdk["pairs"])
            launches["rms_rows"] -= steps*sdk["pairs"]
            launches["rms_rotary"] = steps*sdk["pairs"]
            self.assertEqual(launches, fused[phase]["mean_request"]["launches"])
        for report in sdk["reports"].values():
            for mode in ("baseline", "candidate"):
                samples = [s for s in report["samples"] if s["mode"] == mode]
                self.assertEqual([s["pair"] for s in samples], list(range(24)))
                for key in ("first_ms", "next16_ms"):
                    self.assertEqual(median(s[key] for s in samples), report["medians"][mode][key])
        self.assertEqual(after["medians"], json.loads(json.dumps(summarize(after["runs"]))))
        self.assertEqual(before["prompts_sha256"], after["prompts_sha256"])
        self.assertEqual(before["mismatched_cases"], after["mismatched_cases"])
        for a, b in zip(before["runs"], after["runs"], strict=True):
            self.assertEqual(a["engine"], b["engine"])
            for x, y in zip(a["samples"], b["samples"], strict=True):
                for key in ("case", "length", "ids"):
                    self.assertEqual(x[key], y[key])

    def test_first_differing_scores(self):
        import hashlib
        baseline = read("qwen3-vllm-rotary")
        path = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint/qwen3-vllm-rotary.json"
        trace, report = read("qwen3-first-scores"), read("qwen3-score-control")
        self.assertEqual(trace["reference_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(trace["prompts_sha256"], baseline["prompts_sha256"])
        for key in ("graph_sha256", "weights_sha256", "checkpoint_sha256", "config_sha256"):
            self.assertEqual(trace["identity"][key], baseline["identity"][key])
        self.assertEqual([r["case"] for r in trace["rows"]], baseline["mismatched_cases"])
        self.assertEqual(len(baseline["runs"][0]["samples"]), report["cases"])
        ties = 0
        for row, diff in zip(trace["rows"], report["differences"], strict=True):
            step = row["step"]
            self.assertEqual((diff["case"], diff["step"]), (row["case"], step))
            leads = []
            for run in baseline["runs"]:
                engine = run["engine"]
                actual = row[engine]
                sample, = [s for s in run["samples"] if s["case"] == row["case"]]
                self.assertEqual(sample["ids"], actual["ids"])
                self.assertEqual(sample["ids"][:step], row["prefix"])
                scores = actual["scores"]
                self.assertEqual(scores, sorted(scores, key=lambda p: (-p[1], p[0])))
                self.assertEqual(len(dict(scores)), 8)
                self.assertEqual(scores[0][0], sample["ids"][step])
                self.assertEqual(scores[0][0], diff[engine]["winner"])
                leads.append(scores[0][1]-scores[1][1])
                self.assertEqual(leads[-1], diff[engine]["lead"])
            self.assertNotEqual(diff["muxrt"]["winner"], diff["vllm"]["winner"])
            ties += min(leads) == 0
        self.assertEqual(ties, report["tied_leaders"])

    def test_append_node_controls(self):
        report = read("qwen3-append-nodes")
        scores = read("qwen3-first-scores")
        self.assertEqual(report["reference_sha256"], scores["reference_sha256"])
        for key in ("weights_sha256", "graph_sha256"):
            self.assertEqual(report[key], scores["identity"][key])
        self.assertEqual(report["physical_nodes"], 367)
        self.assertFalse(report["settings"]["reduced_precision"])
        self.assertFalse(report["settings"]["split_k"])
        equal = dict.fromkeys(("rms", "attention", "both"), 0)
        for row, sample in zip(report["cases"], scores["rows"], strict=True):
            self.assertEqual((row["case"], row["step"]), (sample["case"], sample["step"]))
            self.assertEqual(row["blocks"], [sample["length"]]+[1]*row["step"])
            self.assertEqual(row["native_id"], sample["muxrt"]["ids"][row["step"]])
            self.assertEqual(row["baseline_id"], sample["vllm"]["ids"][row["step"]])
            self.assertLessEqual(set(row["local_elements"]), {"rms", "causal_gqa"})
            for control in row["shape_controls"].values():
                self.assertEqual(control["reshaped"], 0)
                self.assertEqual(control["changed"], control["full"])
            for mode, control in row["controls"].items():
                if control["differing"] == 0:
                    equal[mode] += 1
                    self.assertEqual(control["winner"], row["native_id"])
        self.assertEqual(equal, dict(rms=3, attention=2, both=7))

    def test_labelled_bf16_comparison(self):
        import gzip
        from .graph_quality import CAPACITY, LABELS
        with gzip.open(LABELS) as f:
            labels = json.load(f)
        run = read("qwen3-quality")
        score = read("qwen3-quality-summary")
        self.assertEqual(run["panel_sha256"], labels["prefix"])
        self.assertEqual(run["tokenizer_sha256"], labels["tokenizer"])
        self.assertEqual(run["orders"], ["forward", "reverse"])
        self.assertEqual(run["capacity"], CAPACITY)
        check_vllm(run["reference"], capacity=CAPACITY, generated=1)
        base, fused = (run["identities"][key] for key in ("plain", "fused"))
        for key in ("checkpoint_sha256", "config_sha256", "weights_sha256", "verified_parameters",
                    "worker_sha256", "prefill_rows"):
            self.assertEqual(base[key], fused[key])
        self.assertNotEqual(base["graph_sha256"], fused["graph_sha256"])
        self.assertEqual(base["checkpoint_sha256"], read("qwen3-vllm-rotary")["identity"]["checkpoint_sha256"])
        rows, answers = labels["rows"], run["answers"]
        self.assertEqual(len({row["id"] for row in rows}), 384)
        self.assertEqual(score["questions"], len(rows))
        self.assertEqual(answers["plain"], answers["fused"])
        for name, predictions in answers.items():
            correct = invalid = 0
            subjects = {}
            for item, token in zip(rows, predictions, strict=True):
                valid = [labels["letters"][c] for c in "ABCDEFGHIJ"[:item["choices"]]]
                invalid += token not in valid
                hit = token == labels["letters"][item["answer"]]
                correct += hit
                subject = item["subject"]
                subjects[subject] = subjects.get(subject, 0)+hit
            self.assertEqual(score["totals"][name], dict(correct=correct, invalid=invalid))
            self.assertEqual(subjects, {k: v[name] for k, v in score["correct_by_subject"].items()})
        for name, changes in score["changes_from"].items():
            result = dict(lost=[], gained=[], other=[])
            for item, old, new in zip(rows, answers[name], answers["fused"], strict=True):
                if old != new:
                    gold = labels["letters"][item["answer"]]
                    result["lost" if old == gold else "gained" if new == gold else "other"].append(item["id"])
            self.assertEqual(changes, result)
        self.assertTrue(score["fusion_ids_equal"])
        self.assertLess(score["totals"]["fused"]["correct"], score["totals"]["vllm"]["correct"])
        self.assertFalse(score["no_score_drop_vs_vllm"])

    def test_grouped_attention_width(self):
        from statistics import median
        sdk = read("qwen3-grouped-sdk")
        external = read("qwen3-grouped-abba")
        prior = read("qwen3-vllm-rotary")
        self.assertEqual(external["medians"], json.loads(json.dumps(summarize(external["runs"]))))
        self.assertEqual(external["prompts_sha256"], prior["prompts_sha256"])
        self.assertEqual(external["mismatched_cases"], prior["mismatched_cases"])
        for old, new in zip(prior["runs"], external["runs"], strict=True):
            self.assertEqual(old["engine"], new["engine"])
            self.assertEqual(old["runtime"], new["runtime"])
            for a, b in zip(old["samples"], new["samples"], strict=True):
                self.assertEqual((a["case"], a["length"], a["ids"]), (b["case"], b["length"], b["ids"]))
        for suffix, length in (("", 512), ("129", 129)):
            base = read("qwen3-grouped-base"+suffix)
            candidate = read("qwen3-grouped-fixed"+suffix)
            for key in ("host_sha256", "graph_sha256", "weights_sha256", "generated", "prompt_blocks"):
                self.assertEqual(base[key], candidate[key])
            for key in ("worker_sha256", "graph_sha256", "weights_sha256"):
                self.assertEqual(candidate[key], external["identity"][key])
            for mode, report, fixed in (("baseline", base, 0), ("candidate", candidate, 128)):
                self.assertEqual(sdk["workers_sha256"][mode], report["worker_sha256"])
                self.assertEqual(report["prompt_tokens"], length)
                bindings = report["prefill_attention"]
                expected = [(0, length//8*8, 8, fixed)]
                if length == 129:
                    expected.append((128, 1, 1, 128))
                self.assertEqual([(x["first"], x["rows"], x["queries"], x["fixed_width"])
                                  for x in bindings], expected)
                self.assertTrue(all(x["launches"] == 28 and x["head_width"] == 128 for x in bindings))
                self.assertAlmostEqual(sum(x["kernel_us"] for x in bindings),
                                       report["prefill"]["mean_kernel_us"]["causal_attention"])
        for result in sdk["reports"].values():
            for mode in ("baseline", "candidate"):
                rows = [s for s in result["samples"] if s["mode"] == mode]
                self.assertEqual([s["pair"] for s in rows], list(range(24)))
                for k in ("first_ms", "next16_ms"):
                    self.assertEqual(median(x[k] for x in rows), result["medians"][mode][k])
        quality = read("qwen3-grouped-quality")
        previous = read("qwen3-quality")
        for key in ("answers", "panel_sha256", "tokenizer_sha256", "reference", "orders"):
            self.assertEqual(quality[key], previous[key])
        for mode in ("plain", "fused"):
            self.assertEqual(quality["identities"][mode]["worker_sha256"], external["identity"]["worker_sha256"])
            for key in ("graph_sha256", "weights_sha256", "config_sha256", "checkpoint_sha256"):
                self.assertEqual(quality["identities"][mode][key], previous["identities"][mode][key])

    def test_eight_output_panels(self):
        from statistics import median
        sdk = read("qwen3-panel8-paired")
        prior, current = read("qwen3-grouped-abba"), read("qwen3-panel8-vllm")
        self.assertEqual(prior["prompts_sha256"], current["prompts_sha256"])
        self.assertEqual(current["medians"], json.loads(json.dumps(summarize(current["runs"]))))
        self.assertEqual(prior["mismatched_cases"], current["mismatched_cases"])
        for a, b in zip(prior["runs"], current["runs"], strict=True):
            self.assertEqual((a["engine"], a["runtime"]), (b["engine"], b["runtime"]))
            for old, new in zip(a["samples"], b["samples"], strict=True):
                self.assertEqual((old["case"], old["ids"]), (new["case"], new["ids"]))
        for before, after, prompt in (("grouped-fixed", "panel8-fixed512", "narrow_block"),
                                      ("panel8-base128", "panel8-fixed128", "narrow_prompt")):
            base, variant = read("qwen3-"+before), read("qwen3-"+after)
            for key in ("generated", "host_sha256", "graph_sha256", "weights_sha256", "prompt_tokens"):
                self.assertEqual(base[key], variant[key])
            for profile, mode in ((base, "baseline"), (variant, "candidate")):
                self.assertEqual(profile["worker_sha256"], sdk["workers_sha256"][mode])
            for key in ("worker_sha256", "graph_sha256", "weights_sha256"):
                self.assertEqual(variant[key], current["identity"][key])
            def sites(profile):
                return {(r["phase"], r["inputs"], r["outputs"], tuple(r["nodes"])): r
                        for r in profile["verified_projections"]}
            old, new = sites(base), sites(variant)
            self.assertEqual(old.keys(), new.keys())
            for key, row in new.items():
                self.assertEqual(row["launches_per_request"], old[key]["launches_per_request"])
                if row["outputs"] == 1024:
                    family = prompt if row["phase"] == "prefill" else "narrow_projection"
                    self.assertTrue(row["kernel"].startswith(family+"<"))
                else:
                    self.assertEqual(row["kernel"], old[key]["kernel"])
        for result in sdk["reports"].values():
            for mode in ("baseline", "candidate"):
                samples = [s for s in result["samples"] if s["mode"] == mode]
                self.assertEqual([s["pair"] for s in samples], list(range(24)))
                for k in ("first_ms", "next16_ms"):
                    self.assertEqual(median(s[k] for s in samples), result["medians"][mode][k])
        quality = read("qwen3-panel8-quality")
        previous = read("qwen3-grouped-quality")
        for key in ("answers", "orders", "panel_sha256", "reference", "tokenizer_sha256"):
            self.assertEqual(quality[key], previous[key])
        for name in ("plain", "fused"):
            self.assertEqual(quality["identities"][name]["worker_sha256"], current["identity"]["worker_sha256"])
            for key in ("graph_sha256", "weights_sha256", "config_sha256", "checkpoint_sha256"):
                self.assertEqual(quality["identities"][name][key], previous["identities"][name][key])
        calibration = read("qwen3-panel8-calibration")
        self.assertEqual(calibration["generated"], read("qwen3-panel8-fixed512")["generated"])
        self.assertEqual(calibration["worker_sha256"], current["identity"]["worker_sha256"])
        self.assertFalse(calibration["qualification"]["accepted"])
        self.assertTrue(all(row["status"] == "restored" for row in calibration["projection_choices"]))
        narrow = [row for row in calibration["projection_choices"] if row["kernel"].startswith("narrow_")]
        self.assertEqual(len(narrow), 6)
        self.assertTrue(all(len(row["medians_ms"]) == 2 for row in narrow))

    def test_resident_graphs_keep_separate_sessions(self):
        onnx = read("resident-graphs/summary")
        torch = read("resident-graphs/torch-summary")
        self.assertEqual(onnx["binding"]["probe_sha256"], torch["binding"]["probe_sha256"])
        self.assertEqual(onnx["binding"]["models"]["b"]["graph_sha256"],
                         torch["binding"]["models"]["b"]["graph_sha256"])
        for record, source in ((onnx, "primary"), (torch, "peer")):
            models = record["binding"]["models"]
            self.assertEqual(models["a"]["graph_sha256"], read("paired-depth/both")[source]["graph_sha256"])
            self.assertNotEqual(models["a"]["weights_sha256"], models["b"]["weights_sha256"])
            self.assertTrue(record["repeated_speedup"])
            self.assertTrue(record["reduced_driver_memory"])
            for label, credit in (("full", 0), ("compact", 192)):
                for row in record[label]["panels"]:
                    peak = sum(m["peak_mib"] for m in models.values())
                    self.assertEqual(row["grant_mib"], peak-credit if row["shared"] else peak)
                    self.assertEqual(row["pairs"], 32)
                for pair in record[label]["comparisons"]:
                    self.assertFalse(pair["slower_phases"])
                    self.assertGreater(pair["p95_speedup"], 1)
                    self.assertGreater(pair["throughput_ratio"], 1)

    def test_sdk_switches_with_identical_deployment(self):
        root = "sdk-switches/"
        summary = read(root+"both")
        control = read(root+"control")
        worker = summary["primary"]["workers_sha256"]["candidate"]
        self.assertEqual(control["worker_sha256"], worker)
        self.assertFalse(summary["repeated_improvement"]["prefill"])
        for length, row in summary["switch_control"]["lengths"].items():
            prefill = row["prefill"]
            self.assertAlmostEqual(prefill["difference_ms"], prefill["dual_ms"]-prefill["single_ms"])
            self.assertGreater(prefill["difference_ms"], .1)
            self.assertLess(abs(prefill["single_ms"]), .005)
            for key in ("primary", "peer"):
                for direction in ("forward", "reverse"):
                    graph = summary[key]
                    timings = graph["switch_probe"][direction][length]["prefill"]
                    self.assertEqual(graph[direction][length]["prefill"]["wins"], 12)
                    self.assertGreater(timings["repeat_wins"], timings["pairs"]//2)

    def test_paired_depth_keeps_order_effects_separate(self):
        root = "paired-depth/"
        panel, trace = read(root+"both"), read(root+"tail")
        expected = trace["checks"]["base-control"]["result"]
        self.assertEqual((expected["positions"], expected["width"]), (128, 49152))
        self.assertFalse(panel["repeated_improvement"]["prefill"])
        for label, graph in (("primary", "base"), ("peer", "pt")):
            run = panel[label]
            for slot, suffix in (("baseline", "control"), ("candidate", "candidate")):
                check = trace["checks"][graph+"-"+suffix]
                self.assertEqual(check["result"], expected)
                self.assertEqual(check["manifest"], run["files_sha256"]["muxrt_model.json"])
                self.assertEqual(check["worker"], run["workers_sha256"][slot])
            for order in ("forward", "reverse"):
                for length in ("96", "128", "512"):
                    effects = run["order_effects"][order][length]["prefill"]
                    self.assertEqual(effects["first_wins"], 24)
                    self.assertEqual(run[order][length]["prefill"]["wins"], 12)
                    self.assertGreater(effects["block_wins"], effects["blocks"]//2)
        site, = read(root+"check")["activity"]["changes"]
        self.assertEqual((site["phase"], site["baseline"], site["candidate"]),
                         ("prefill", "paired_prompt<16>", "paired_prompt<12>"))
        self.assertLess(site["after_us"], site["before_us"])
        selected = read(root+"selected")
        self.assertEqual(selected["worker_sha256"], panel["primary"]["workers_sha256"]["candidate"])
        choice, = [r for r in selected["projection_choices"] if r["rows"] == 128 and r["inputs"] == 1536]
        self.assertEqual((choice["kernel"], choice["candidate"], len(choice["medians_ms"])),
                         ("paired_prompt<12>", 0, 3))
        self.assertFalse(selected["qualification"]["accepted"])

    def test_paired_prompt_across_graphs(self):
        root = "paired-prompt/"
        panel, trace = read(root+"both"), read(root+"tail")
        self.assertEqual(trace["count"], 97)
        expected = trace["checks"]["base"]["result"]
        self.assertEqual((expected["positions"], expected["width"]), (98, 49152))
        for label, graph in (("primary", "base"), ("peer", "pt")):
            run = panel[label]
            for slot, suffix in (("baseline", ""), ("candidate", "-new")):
                check = trace["checks"][graph+suffix]
                self.assertEqual(check["result"], expected)
                self.assertEqual(check["manifest"], run["files_sha256"]["muxrt_model.json"])
                self.assertEqual(check["worker"], run["workers_sha256"][slot])
            for direction in ("forward", "reverse"):
                for length in ("96", "128", "512"):
                    self.assertGreater(run[direction][length]["prefill"]["speedup"], 1.05)
        changes = read(root+"result")["activity"]["changes"]
        self.assertEqual(len(changes), 4)
        for site in changes:
            self.assertEqual(site["phase"], "prefill")
            self.assertEqual(site["candidate"], site["baseline"].replace("narrow_prompt", "paired_prompt"))
            self.assertLess(site["after_us"], site["before_us"])

    def test_worker_turn_gaps_and_cpu_placement(self):
        prefix = "worker-turns/"
        reference = read(prefix+"inherit")
        for mode in ("inherit", "compact", "pair"):
            report = read(prefix+mode)
            self.assertEqual(report["requested_cpu_placement"], mode)
            for key in ("hardware", "worker_sha256", "host_sha256", "graph_sha256", "generated"):
                self.assertEqual(report[key], reference[key])
            segments = report["decode_gaps"]
            self.assertEqual(set(segments), {"sample_to_ready", "worker_reply", "round_trip", "prepare", "launch"})
            self.assertEqual({row["count"] for row in segments.values()}, {60})
            self.assertAlmostEqual(sum(row["total_us"] for row in segments.values())/report["measured_requests"],
                                   report["decode"]["mean_request"]["inter_step_gap_us"])
        external = read(prefix+"external")
        self.assertEqual(external["medians"], json.loads(json.dumps(summarize(external["runs"]))))
        for name in ("screen", "pt-screen"):
            screen = read(prefix+name)
            self.assertNotEqual(screen["identity"]["worker_sha256"], reference["worker_sha256"])
            self.assertEqual(screen["identity"]["worker_sha256"], external["identity"]["worker_sha256"])
            self.assertEqual(screen["sdk_sha256"], external["sdk_sha256"])
            self.assertEqual(screen["prompts_sha256"], external["prompts_sha256"])
            for run in screen["runs"]:
                self.assertEqual([s["ids"] for s in run["samples"]],
                                 [s["ids"] for s in external["runs"][0]["samples"]])

    def test_short_reduction_profiles(self):
        prefix = "short-reduction/"
        external = read(prefix+"external")
        pair = read(prefix+"comparison")["primary"]
        self.assertEqual(external["identity"]["worker_sha256"], pair["workers_sha256"]["candidate"])
        self.assertEqual(external["identity"]["manifest_sha256"], pair["files_sha256"]["muxrt_model.json"])
        self.assertEqual(external["medians"], json.loads(json.dumps(summarize(external["runs"]))))
        for n in (16, 128, 512):
            report = read(prefix+f"activity-{n}")["activity"]
            self.assertEqual(report["prompt_tokens"], n)
            self.assertEqual(report["graph_sha256"], external["identity"]["graph_sha256"])
            self.assertEqual(report["plan_sha256"], pair["graph_sha256"])
            for slot, stage in zip(("old", "new"), report["workers"], strict=True):
                raw = read(prefix+f"{slot}-{n}")
                self.assertEqual(stage["worker_sha256"], raw["worker_sha256"])
                self.assertEqual(raw["generated"], report["generated"])
                for phase in ("prefill", "decode"):
                    cost = stage[phase]
                    self.assertAlmostEqual(cost["span_us"], sum(v for k, v in cost.items() if k != "span_us"))
                    self.assertAlmostEqual(cost["projection_us"], sum(
                        row["kernel_us_per_request"] for row in raw["verified_projections"] if row["phase"] == phase))
            change, = [row for row in report["changes"] if row["phase"] == "decode"]
            self.assertEqual((change["rows"], change["inputs"], change["outputs"]), (1, 576, 1536))
            self.assertTrue(change["baseline"].startswith("tiled_projection<"))
            self.assertEqual(change["candidate"], "narrow_projection<4>")

    def test_short_attention_dispatch_and_bindings(self):
        prefix = "short-attention/"
        anchor = read(prefix+"comparison")["primary"]
        for length in (16, 63, 64, 112, 128):
            old, new = [read(f"{prefix}{w}-{length}") for w in ("old", "new")]
            self.assertEqual(old["generated"], new["generated"])
            self.assertEqual(len(new["generated"]), 17)
            for profile, worker in ((old, "baseline"), (new, "candidate")):
                self.assertEqual(profile["worker_sha256"], anchor["workers_sha256"][worker])
                # The SDK worker comparison historically calls the physical plan hash graph_sha256.
                self.assertEqual(profile["plan_sha256"], anchor["graph_sha256"])
                self.assertEqual(profile["graph_sha256"], old["graph_sha256"])
                for key in ("hardware", "host_sha256", "weights_sha256"):
                    self.assertEqual(profile[key], anchor[key])
                rows = profile["decode_attention"]
                self.assertEqual([r["context"] for r in rows], list(range(length+1, length+17)))
                for row in rows:
                    short = worker == "candidate" and row["context"] < 128
                    self.assertEqual(row.get("direct_width"), 64 if short else None)
                    self.assertEqual(row["staged_width"], 64 if row["context"] >= 128 else 0)
                    self.assertEqual(row["launches"], 30)
                request = profile["decode"]["mean_request"]
                self.assertAlmostEqual(sum(r["kernel_us"] for r in rows), request["kernel_us"]["causal_attention"])
                if length == 63:
                    tail = profile["prefill_attention"][-1]
                    self.assertEqual((tail["first"], tail["rows"]), (56, 7))
                    self.assertEqual(tail.get("direct_width"), 64 if worker == "candidate" else None)

    def test_staged_decode_attention(self):
        from statistics import median
        for name, width, layers in (("qwen", 128, 28), ("small", 64, 30)):
            prefix = "decode-attention/"+name+"-"
            old, new = read(prefix+"before"), read(prefix+"after")
            for key in ("generated", "host_sha256", "graph_sha256", "weights_sha256", "hardware"):
                self.assertEqual(old[key], new[key])
            for profile, threads in [(old, None), (new, 512)]:
                rows = profile["decode_attention"]
                self.assertEqual([r["context"] for r in rows], list(range(513, 528)))
                for row in rows:
                    self.assertEqual((row["head_width"], row["staged_width"], row["launches"],
                                      row.get("softmax_threads")), (width, width, layers, threads))
                self.assertAlmostEqual(sum(r["kernel_us"] for r in rows),
                                       profile["decode"]["mean_request"]["kernel_us"]["causal_attention"])
            first, repeat = read(prefix+"paired"), read(prefix+"repeat")
            self.assertEqual(first["files_sha256"], repeat["files_sha256"])
            self.assertEqual(first["reports"]["512"]["ids"], repeat["reports"]["512"]["ids"])
            for report in (first, repeat):
                self.assertEqual(report["workers_sha256"], dict(baseline=old["worker_sha256"],
                                                               candidate=new["worker_sha256"]))
                self.assertEqual(report["files_sha256"]["weights.bin"], new["weights_sha256"])
                for run in report["reports"].values():
                    if report is repeat:
                        self.assertRegex(run["top8_sha256"], "^[0-9a-f]{64}$")
                    for mode in ("baseline", "candidate"):
                        samples = [s for s in run["samples"] if s["mode"] == mode]
                        self.assertEqual([s["pair"] for s in samples], list(range(24)))
                        for key in ("first_ms", "next16_ms"):
                            self.assertEqual(median(s[key] for s in samples), run["medians"][mode][key])

    def test_attention_comparison_preserves_both_engines(self):
        baseline = read("qwen3-panel8-vllm")
        current = read("decode-attention/vllm")
        self.assertEqual(current["identity"]["worker_sha256"], read("decode-attention/qwen-after")["worker_sha256"])
        self.assertEqual(current["medians"], json.loads(json.dumps(summarize(current["runs"]))))
        for key in ("hardware", "prompts_sha256", "mismatched_cases"):
            self.assertEqual(current[key], baseline[key])
        for before, after in zip(baseline["runs"], current["runs"], strict=True):
            self.assertEqual((before["engine"], before["runtime"]), (after["engine"], after["runtime"]))
            for a, b in zip(before["samples"], after["samples"], strict=True):
                self.assertEqual((a["case"], a["ids"]), (b["case"], b["ids"]))
