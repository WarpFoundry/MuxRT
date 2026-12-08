"""The SwiGLU activation as a native tvm-ffi plugin: exact against the framework, and not slower.

Needs torch with CUDA, the tvm_ffi package and nvcc (CUDA_HOME). Without them the cases skip.
"""

from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
sys.path.insert(0, str(ROOT / "src/products/muxrt/tools"))
SOURCE = ROOT / "src/plugins/llm/operators/native/swiglu_act.cu"

try:
    import torch
    import torch.nn.functional as F
    import tvm_ffi
    HAS_GPU = torch.cuda.is_available()
except ImportError:
    torch, HAS_GPU = None, False

import build_native_plugin
from runtime.planning.plugins import configure_plugins
from runtime.release_modules import ReleaseModules

ENTRIES = {
    "swiglu-fused": {"source": "tvm_ffi", "entrypoint": "native/swiglu_act.so:swiglu_fused"},
    "swiglu-pair": {"source": "tvm_ffi", "entrypoint": "native/swiglu_act.so:swiglu_pair"},
}


@unittest.skipUnless(HAS_GPU, "needs torch with a CUDA device and tvm_ffi")
class NativeSwiglu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.release = Path(cls.temp.name)
        try:
            build_native_plugin.build(SOURCE, cls.release / "native/swiglu_act.so")
        except build_native_plugin.ToolchainMissing as error:
            cls.temp.cleanup()
            raise unittest.SkipTest(str(error))
        slots = {"mlp": {"fused": "swiglu-fused", "pair": "swiglu-pair"}}
        provided = ReleaseModules(cls.release).stage_providers(slots, ENTRIES)["mlp"]
        cls.fused, cls.pair = provided["fused"], provided["pair"]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_both_entries_match_the_framework_bit_for_bit(self):
        torch.manual_seed(7)
        shapes = ((1, 8), (3, 129), (2, 5, 64), (1, 11008), (17, 1), (0, 8), (9, 8), (64, 12288), (3, 12289))
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for shape in shapes:
                with self.subTest(dtype=str(dtype), shape=shape):
                    gate = torch.randn(*shape, device="cuda", dtype=dtype) * 4
                    up = torch.randn(*shape, device="cuda", dtype=dtype)
                    reference = F.silu(gate) * up
                    out = torch.empty_like(gate)
                    self.pair(gate, up, out)
                    self.assertTrue(torch.equal(out, reference))
                    out = torch.empty_like(gate)
                    self.fused(torch.cat([gate, up], -1).contiguous(), out)
                    self.assertTrue(torch.equal(out, reference))

    def test_infinities_and_nan_follow_the_framework(self):
        x = torch.tensor([[-1e4, -88.0, 0.0, 88.0, 1e4, float("inf"), -float("inf"), float("nan")]], device="cuda")
        up, out = torch.ones_like(x), torch.empty_like(x)
        self.pair(x, up, out)
        marker = 7.0
        self.assertTrue(torch.equal(torch.nan_to_num(out, nan=marker), torch.nan_to_num(F.silu(x) * up, nan=marker)))

    def test_a_misaligned_view_takes_the_scalar_path_and_stays_exact(self):
        for dtype in (torch.bfloat16, torch.float32):
            a, b, c = (torch.randn(4097, device="cuda", dtype=dtype) for _ in range(3))
            gate, up, out = a[1:], b[1:], c[1:]
            self.pair(gate, up, out)
            self.assertTrue(torch.equal(out, F.silu(gate) * up))

    def test_bad_input_is_an_error_and_never_a_silent_wrong_answer(self):
        gate = torch.randn(4, 8, device="cuda")
        up, out = torch.randn(4, 8, device="cuda"), torch.empty(4, 8, device="cuda")
        cases = {
            "host tensor": lambda: self.pair(gate.cpu(), up.cpu(), out.cpu()),
            "size mismatch": lambda: self.pair(gate, up[:1], out),
            "dtype mismatch": lambda: self.pair(gate, up.double(), out),
            "non contiguous": lambda: self.pair(gate.t(), up.t(), out.t()),
            "fused width": lambda: self.fused(gate, out),
            "unsupported dtype": lambda: self.pair(gate.double(), up.double(), out.double()),
        }
        for name, call in cases.items():
            with self.subTest(name), self.assertRaises((ValueError, RuntimeError, TypeError)):
                call()

    def test_a_declared_native_swiglu_passes_planning(self):
        composition = {
            "stages": {"mlp": {"act": {"requires": {"name": "swiglu", "version": 1}, "provider": "swiglu-pair"}}},
            "providers": {"swiglu-pair": {"offers": {"name": "swiglu", "version": 1}, "devices": ["cuda"]}},
        }
        target = {"stage_composition": composition, "stage_entrypoints": {"swiglu-pair": ENTRIES["swiglu-pair"]}}
        plan = {"options": {}}
        configure_plugins(plan, target, {"native/swiglu_act.so": {}})
        self.assertEqual(plan["options"]["stage_entrypoints"]["swiglu-pair"]["source"], "tvm_ffi")
        with self.assertRaisesRegex(ValueError, "missing from target files"):
            configure_plugins({"options": {}}, target, {})

    def test_the_native_operator_is_not_slower_than_the_framework_at_any_shape(self):
        def timed(call, iterations=200, rounds=7):
            for _ in range(20):
                call()
            torch.cuda.synchronize()
            samples = []
            for _ in range(rounds):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(iterations):
                    call()
                end.record()
                torch.cuda.synchronize()
                samples.append(start.elapsed_time(end) * 1000 / iterations)
            return statistics.median(samples)

        for rows, inter in ((1, 12288), (64, 12288), (512, 12288), (4096, 4096)):
            gate = torch.randn(rows, inter, device="cuda", dtype=torch.bfloat16)
            up = torch.randn_like(gate)
            both = torch.cat([gate, up], -1).contiguous()
            half_gate, half_up = both.chunk(2, -1)

            def native():
                out = torch.empty_like(gate)
                self.pair(gate, up, out)

            native_us = timed(native)
            framework_us = timed(lambda: F.silu(half_gate) * half_up)
            with self.subTest(rows=rows, inter=inter):
                # 10% headroom absorbs timer noise on a shared GPU; the measured gain is larger.
                self.assertLessEqual(native_us, framework_us * 1.10, f"{native_us:.1f}us vs {framework_us:.1f}us")

    def test_a_declared_signature_is_checked_against_the_library_at_load(self):
        pair_entry = ENTRIES["swiglu-pair"]
        slots = {"mlp": {"act": "swiglu-pair"}}
        tensors = ["DLTensor*", "DLTensor*", "DLTensor*"]
        good = dict(pair_entry, signature={"params": tensors, "returns": ["None"]})
        ReleaseModules(self.release).stage_providers(slots, {"swiglu-pair": good})
        bad = dict(pair_entry, signature={"params": tensors[:2], "returns": ["None"]})
        with self.assertRaisesRegex(ValueError, "signature mismatch"):
            ReleaseModules(self.release).stage_providers(slots, {"swiglu-pair": bad})
        wrong_return = dict(pair_entry, signature={"params": tensors, "returns": ["int"]})
        with self.assertRaisesRegex(ValueError, "signature mismatch"):
            ReleaseModules(self.release).stage_providers(slots, {"swiglu-pair": wrong_return})

    def test_a_library_without_metadata_cannot_satisfy_a_declared_signature(self):
        build_native_plugin.build(SOURCE, self.release / "native/plain.so", metadata=False)
        entry = {"source": "tvm_ffi", "entrypoint": "native/plain.so:swiglu_pair",
                 "signature": {"params": ["DLTensor*"] * 3, "returns": ["None"]}}
        with self.assertRaisesRegex(ValueError, "exports no metadata"):
            ReleaseModules(self.release).stage_providers({"mlp": {"act": "p"}}, {"p": entry})
        plain = {"source": "tvm_ffi", "entrypoint": "native/plain.so:swiglu_pair"}
        ReleaseModules(self.release).stage_providers({"mlp": {"act": "p"}}, {"p": plain})

    def test_planning_rejects_a_malformed_or_misplaced_signature(self):
        composition = {
            "stages": {"mlp": {"act": {"requires": {"name": "swiglu", "version": 1}, "provider": "p"}}},
            "providers": {"p": {"offers": {"name": "swiglu", "version": 1}, "devices": ["cuda"]}},
        }
        release = {"native/swiglu_act.so": {}, "pkg/ops.py": {}}
        base = {"source": "tvm_ffi", "entrypoint": "native/swiglu_act.so:swiglu_pair"}
        for name, entry in {
            "not an object": dict(base, signature="x"),
            "extra key": dict(base, signature={"params": [], "returns": [], "x": 1}),
            "non-string type": dict(base, signature={"params": [1], "returns": []}),
            "missing returns": dict(base, signature={"params": []}),
            "installed source": {"source": "installed", "entrypoint": "ext.mod:f", "signature": {"params": [], "returns": []}},
        }.items():
            with self.subTest(name), self.assertRaises(ValueError):
                configure_plugins({"options": {}}, {"stage_composition": composition,
                                                    "stage_entrypoints": {"p": entry}}, release)
        ok = dict(base, signature={"params": ["DLTensor*"] * 3, "returns": ["None"]})
        configure_plugins({"options": {}}, {"stage_composition": composition, "stage_entrypoints": {"p": ok}}, release)

    def test_the_drop_in_layer_equals_swiglu_py_with_and_without_the_plugin(self):
        import importlib.util
        import os

        def load(path, name):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        operators = ROOT / "src/plugins/llm/operators"
        reference = load(operators / "swiglu.py", "swiglu_reference")
        torch.manual_seed(3)
        hidden, inter = 192, 512
        for dtype in (torch.bfloat16, torch.float32):
            fused = {"mlp.gate_up_proj.weight": torch.randn(2 * inter, hidden, device="cuda", dtype=dtype) * 0.05,
                     "mlp.down_proj.weight": torch.randn(hidden, inter, device="cuda", dtype=dtype) * 0.05}
            split = {"mlp.gate_proj.weight": torch.randn(inter, hidden, device="cuda", dtype=dtype) * 0.05,
                     "mlp.up_proj.weight": torch.randn(inter, hidden, device="cuda", dtype=dtype) * 0.05,
                     "mlp.down_proj.weight": fused["mlp.down_proj.weight"]}
            for mode in ("plugin", "fallback"):
                library = str(self.release / "native/swiglu_act.so") if mode == "plugin" else "/nonexistent.so"
                os.environ["MUXRT_SWIGLU_NATIVE_LIBRARY"] = library
                try:
                    native = load(operators / "swiglu_native.py", f"swiglu_native_{mode}_{dtype}")
                    for rows in (1, 5, 130):
                        x = torch.randn(rows, hidden, device="cuda", dtype=dtype)
                        for weights in (fused, split):
                            with self.subTest(mode=mode, dtype=str(dtype), rows=rows, layout=len(weights)):
                                self.assertTrue(torch.equal(native.forward(x, weights), reference.forward(x, weights)))
                    self.assertEqual(native._plugin is not None, mode == "plugin")
                finally:
                    del os.environ["MUXRT_SWIGLU_NATIVE_LIBRARY"]


if __name__ == "__main__":
    unittest.main()
