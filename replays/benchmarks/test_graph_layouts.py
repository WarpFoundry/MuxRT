import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from builders.graph.batch import decoder_pair, sha
from builders.graph.routes import package
from .graph_route_trials import bind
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

    @patch("builders.graph.routes.hardware", return_value="gpu")
    def test_package_routes(self, _):
        self.host.write_bytes(b"host")
        folders = tuple(self.folders.values())
        policy = dict(decoder_pair(folders, 8), schema="decoder-lengths-v1", lengths=[4, 8],
                      hardware="gpu", host_sha256=sha(self.host), total_session_mib=8, max_session_mib=8)
        dest = self.host.parent/"routed"
        for changes in (dict(lengths=[8, 4]), dict(lengths=[4, 4]), dict(lengths=[True]),
                        dict(host_sha256="bad"), dict(total_session_mib=4), dict(hardware="other")):
            with self.assertRaises(ValueError):
                package(dict(policy, **changes), self.host, *folders, dest, 8)
        with self.assertRaises(ValueError):
            package(policy, self.host, *folders[::-1], dest, 8)
        with self.assertRaises(ValueError):
            package(policy, self.host, *folders, dest, 7)
        self.assertFalse(dest.exists())
        path = package(policy, self.host, *folders, dest, 8)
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
                      hardware="gpu", host_sha256=sha(self.host), total_session_mib=4, max_session_mib=4)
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
