"""Step-level graph buckets: admission against the page pool, selection, fallback, receipts."""
import subprocess
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugin_sdk.step_graphs import GraphBucket, StepGraphPlan
from plugins.devices.step_graph import CapturedStep, StepGraphs
from runtime.cache.pool import MIB, PagePool
from runtime.step_graphs import RECEIPT_FIELDS


class Allocator:
    def alloc(self, spec):
        return bytearray(1)

    def free(self, buffer):
        pass

    def nbytes(self, buffer):
        return 1

    def fits(self, buffer, spec):
        return True

    def event_wait(self, events, buffer):
        return None

    def event_done(self, event):
        return True


def bucket(width, mib=1):
    return {"width": width, "mib": mib, "ports": {
        "tokens": {"dtype": "int64", "shape": [width], "direction": "input"},
        "logits": {"dtype": "float16", "shape": [width, 4], "direction": "output"}}}


def step(inputs):
    """One decode step on lists: each token's logits row."""
    return {"logits": [[t, t + 1, t + 2, t + 3] for t in inputs["tokens"]]}


class Backend:
    """Captures by recording the step; replay reruns it on the static (padded) inputs."""

    def __init__(self, fail=()):
        self.fail, self.replays, self.resets = set(fail), [], 0

    def capture(self, fn, bucket):
        if bucket.width in self.fail:
            raise RuntimeError("capture failed")
        ports = bucket.port_map()
        static = {n: [0] * p["shape"][0] for n, p in ports.items() if p["direction"] == "input"}
        return CapturedStep(bucket, static, fn(static), graph=fn)

    def load(self, entry, inputs, width):
        for name, static in entry.inputs.items():
            static[:] = list(inputs[name]) + [0] * (len(static) - width)

    def replay(self, entry):
        self.replays.append(entry.bucket.width)
        entry.outputs = entry.graph(entry.inputs)

    def view(self, entry, width):
        return {n: v[:width] for n, v in entry.outputs.items()}

    def reset(self, entry):
        self.resets += 1


class Buckets(unittest.TestCase):
    def test_bucket_ports_match_the_graph_context_form(self):
        b = GraphBucket.from_dict(bucket(4, 2))
        self.assertEqual(b.as_dict(), bucket(4, 2))
        self.assertEqual(GraphBucket(b.width, b.mib, b.ports), b)
        for bad in [dict(bucket(4), width=0), dict(bucket(4), mib=-1),
                    dict(bucket(4), extra=1),
                    {"width": 4, "mib": 0, "ports": {"x": {"dtype": "int64", "shape": [3],
                                                           "direction": "input"}}},
                    {"width": 4, "mib": 0, "ports": {"x": {"dtype": "int64", "shape": [4],
                                                           "direction": "inout"}}}]:
            with self.assertRaises((ValueError, KeyError)):
                GraphBucket.from_dict(bad)

    def test_selection_picks_the_smallest_bucket_that_fits(self):
        plan = StepGraphPlan([bucket(8), bucket(1), bucket(4)])
        self.assertEqual([plan.select(w).bucket.width for w in (1, 2, 4, 5, 8)], [1, 4, 4, 8, 8])
        miss = plan.select(9)
        self.assertFalse(miss.hit)
        self.assertEqual(miss.reason, "wider_than_buckets")
        self.assertEqual(StepGraphPlan([]).select(1).reason, "no_buckets")
        with self.assertRaises(ValueError):
            StepGraphPlan([bucket(4), bucket(4)])
        with self.assertRaises(ValueError):
            plan.select(0)

    def test_graph_memory_is_revoked_from_the_page_pool(self):
        pool = PagePool(16, 10 * MIB, Allocator())
        plan = StepGraphPlan([bucket(1, 3), bucket(2, 4), bucket(4, 5)], pool=pool)
        self.assertEqual([b.width for b in plan.admitted], [1, 2])
        self.assertEqual(plan.skipped, {4: "memory"})
        self.assertEqual(pool.budget, 3 * MIB)
        self.assertEqual(plan.receipt()["graph_mib"], 7)
        plan.release()
        self.assertEqual(pool.budget, 10 * MIB)
        self.assertEqual(plan.receipt()["graph_mib"], 0)

    def test_byte_budget_without_a_pool(self):
        plan = StepGraphPlan([bucket(1, 2), bucket(2, 2), bucket(4, 0)], budget_bytes=3 * MIB)
        self.assertEqual([b.width for b in plan.admitted], [1, 4])
        self.assertEqual(plan.skipped, {2: "memory"})


class Executor(unittest.TestCase):
    def test_hits_replay_and_misses_run_operator_by_operator(self):
        backend = Backend()
        graphs = StepGraphs(StepGraphPlan([bucket(2), bucket(4)]), step, backend).capture()
        for tokens in ([5], [1, 2, 3], [1, 2, 3, 4, 5]):
            self.assertEqual(graphs.run({"tokens": tokens}, len(tokens)), step({"tokens": tokens}))
        self.assertEqual(backend.replays, [2, 4])
        receipt = graphs.receipt()
        self.assertEqual({k: receipt[k] for k in RECEIPT_FIELDS},
                         dict(graph_hits=2, graph_misses=1, graph_mib=2))
        self.assertEqual(receipt["fallbacks"], {"wider_than_buckets": 1})
        self.assertEqual(receipt["replays"], {"2": 1, "4": 1})
        graphs.release()
        self.assertEqual(backend.resets, 2)
        self.assertEqual(graphs.run({"tokens": [1]}, 1), step({"tokens": [1]}))
        self.assertEqual(graphs.receipt()["fallbacks"],
                         {"no_buckets": 1, "wider_than_buckets": 1})

    def test_a_failed_capture_falls_back_and_returns_its_memory(self):
        pool = PagePool(16, 8 * MIB, Allocator())
        backend = Backend(fail={2})
        graphs = StepGraphs(StepGraphPlan([bucket(2, 2), bucket(4, 2)], pool=pool), step,
                            backend).capture()
        self.assertEqual(pool.budget, 6 * MIB)
        self.assertEqual(graphs.run({"tokens": [7]}, 1), step({"tokens": [7]}))
        self.assertEqual(backend.replays, [4])
        receipt = graphs.receipt()
        self.assertEqual(receipt["skipped"], {"2": "capture_failed: RuntimeError"})
        self.assertEqual(receipt["graph_mib"], 2)

    def test_uncaptured_bucket_is_a_miss(self):
        graphs = StepGraphs(StepGraphPlan([bucket(2)]), step, Backend())
        self.assertEqual(graphs.run({"tokens": [3]}, 1), step({"tokens": [3]}))
        self.assertEqual(graphs.receipt()["fallbacks"], {"not_captured": 1})

    def test_platform_and_plugin_modules_import_without_torch(self):
        code = ("import sys; sys.modules['torch'] = None; sys.modules['numpy'] = None\n"
                "import plugin_sdk.step_graphs, runtime.step_graphs, plugins.devices.step_graph")
        subprocess.run([sys.executable, "-c", code], check=True,
                       env={"PYTHONPATH": f"{_REPO / 'src/platform/python'}:{_REPO / 'src'}"})


if __name__ == "__main__":
    unittest.main()
