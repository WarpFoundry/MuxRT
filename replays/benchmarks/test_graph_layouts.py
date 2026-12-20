import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .graph_layouts import matched_decoder_plans


class DecoderPlans(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.host = root/"muxrt"
        (root/"examples").mkdir()
        (root/"examples/stream_input").write_bytes(b"sdk")
        self.folders = {name: root/name for name in ("baseline", "candidate")}
        for name, folder in self.folders.items():
            package = folder/"package"
            package.mkdir(parents=True)
            (folder/"deploy.json").write_text(json.dumps(dict(
                models=[dict(device="gpu", path="package", prewarm=False)])))
            for key in ("worker", "weights.bin"):
                (package/key).write_bytes(key.encode())
            phases = {p: dict(nodes=[]) for p in ("prefill", "decode")}
            graph = dict(dtype="bf16", generation="greedy", nodes=[dict(shape=[32, 1])],
                         prefix=dict(fallback=None, prefill_rows=4 if name == "baseline" else 8))
            target = dict(max_sessions=1, native_worker="worker", session_mib={"$device": 4},
                          worker_options=dict(graph=graph),
                          execution_plan=dict(tasks=dict(forward=dict(phases=phases))))
            (package/"muxrt_model.json").write_text(json.dumps(dict(
                files=["weights.bin", "worker"], targets=dict(cuda=target))))

    @patch("replays.benchmarks.graph_workspace.trace")
    def test_trace_may_split_prompts_but_not_change_scores(self, trace):
        trace.side_effect = [dict(steps=[1, 2], logits_sha256="a"), dict(steps=[1], logits_sha256="a")]
        result = matched_decoder_plans(self.host, self.folders, [4, 8])
        self.assertEqual(len(set(result["plans_sha256"])), 2)
        trace.side_effect = [dict(steps=[], logits_sha256=k) for k in ("a", "b")]
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            matched_decoder_plans(self.host, self.folders, [4, 8])

    def test_reject_unmatched_plans_before_running_workers(self):
        for lengths in ([4], [4, 4], [4, 17]):
            with self.assertRaises(ValueError):
                matched_decoder_plans(self.host, self.folders, lengths)
        package = self.folders["candidate"]/"package"
        for key in ("weights.bin", "worker"):
            (package/key).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "same decoder"):
                matched_decoder_plans(self.host, self.folders, [4, 8])
            (package/key).write_bytes(key.encode())
        path = package/"muxrt_model.json"
        manifest = json.loads(path.read_bytes())
        manifest["targets"]["cuda"]["worker_options"]["graph"]["nodes"][0]["shape"][1] = 2
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "same decoder"):
            matched_decoder_plans(self.host, self.folders, [4, 8])
