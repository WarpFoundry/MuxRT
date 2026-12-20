"""Offline validation for the graph/vLLM comparison protocol."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from .graph_baseline import check_vllm, summarize


class BaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint/vllm-multipage.json"
        cls.report = json.loads(path.read_text())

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

    def test_attention_dispatch(self):
        evidence = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint"
        def read(name):
            return json.loads((evidence/(name+".json")).read_text())
        previous, current = read("runmap-reference"), read("query-reference")
        previous.pop("worker_sha256")
        worker = current.pop("worker_sha256")
        self.assertEqual(previous, current)
        for rows in (128, 512):
            old, new = [read(f"vllm-{key}{rows}") for key in ("runmap", "query")]
            self.assertEqual(worker, new["identity"]["worker_sha256"])
            self.assertEqual(old["prompts_sha256"], new["prompts_sha256"])
            self.assertEqual(new["medians"], json.loads(json.dumps(summarize(new["runs"]))))
            for key in ("weights_sha256", "graph_sha256", "checkpoint_sha256"):
                self.assertEqual(old["identity"][key], new["identity"][key])
            for a, b in zip(old["runs"], new["runs"], strict=True):
                self.assertEqual(a["engine"], b["engine"])
                self.assertEqual(a["runtime"], b["runtime"])
                self.assertEqual([s["ids"] for s in a["samples"]], [s["ids"] for s in b["samples"]])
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
        evidence = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint"
        def read(name):
            return json.loads((evidence/(name+".json")).read_text())
        previous, current = read("slots-reference"), read("runmap-reference")
        previous.pop("worker_sha256")
        worker = current.pop("worker_sha256")
        self.assertEqual(previous, current)
        for rows in (128, 512):
            before, after = [read(f"vllm-{name}{rows}") for name in ("slots", "runmap")]
            self.assertEqual(after["identity"]["worker_sha256"], worker)
            self.assertEqual(after["prompts_sha256"], before["prompts_sha256"])
            self.assertEqual(after["identity"]["graph_sha256"], before["identity"]["graph_sha256"])
            self.assertEqual(after["medians"], json.loads(json.dumps(summarize(after["runs"]))))
            for old, new in zip(before["runs"], after["runs"], strict=True):
                self.assertEqual(new["engine"], old["engine"])
                self.assertEqual(new["runtime"], old["runtime"])
                self.assertEqual([s["ids"] for s in new["samples"]], [s["ids"] for s in old["samples"]])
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
        evidence = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint"
        def read(name):
            return json.loads((evidence/(name+".json")).read_text())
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
        evidence = Path(__file__).resolve().parents[1]/"evidence/graph-checkpoint"
        wide = json.loads((evidence/"vllm-block128.json").read_text())
        screen = json.loads((evidence/"block512-screen.json").read_text())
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
