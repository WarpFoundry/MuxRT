"""Quantization format: manifest validation, scheme-keyed kernel choice and the load receipt."""

import subprocess
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime import quant_format
from runtime.operator_registry import Capability, OperatorRejected, Requirement, resolve
from runtime.quant_format import QuantScheme

AWQ = {"scheme": "awq", "bits": 4, "group_size": 128, "scale_dtype": "float16",
       "layout": "awq-packed", "zero_point": "uint4"}


def _cap(impl, provider, quants=()):
    return Capability("matmul@1", impl, provider, f"sha256:{impl}", ("bfloat16",), ("dense",),
                      quants=tuple(quants))


class QuantSchemeTest(unittest.TestCase):
    def test_manifest_scheme_round_trips_with_a_key(self):
        scheme = QuantScheme.from_manifest({"name": "qwen", "quant": AWQ})
        self.assertEqual(scheme.key, "awq_int4/g128/float16")
        self.assertEqual(scheme.as_dict(), AWQ)
        per_channel = QuantScheme.from_dict({"scheme": "gptq", "bits": 8, "group_size": "channel",
                                             "scale_dtype": "bfloat16", "layout": "plain"})
        self.assertEqual(per_channel.key, "gptq_int8/ch/bfloat16")
        self.assertNotIn("zero_point", per_channel.as_dict())
        self.assertIsNone(QuantScheme.from_manifest({"name": "fp16"}))

    def test_manifest_validation_is_strict(self):
        bad = [({**AWQ, "act_order": True}, "unknown fields"),
               ({k: v for k, v in AWQ.items() if k != "layout"}, "missing"),
               ({**AWQ, "bits": 7}, "bits"), ({**AWQ, "bits": True}, "bits"),
               ({**AWQ, "group_size": 96}, "group_size"), ({**AWQ, "group_size": 0}, "group_size"),
               ({**AWQ, "group_size": True}, "group_size"),
               ({**AWQ, "scheme": "AWQ"}, "scheme"), ({**AWQ, "scale_dtype": ""}, "scale_dtype"),
               ([], "object")]
        for data, word in bad:
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, word):
                QuantScheme.from_dict(data)


class QuantResolutionTest(unittest.TestCase):
    def setUp(self):
        self.scheme = QuantScheme.from_dict(AWQ)

    def test_stamped_requirements_pick_the_kernel_for_the_scheme(self):
        reqs = quant_format.stamp([{"contract": "matmul@1", "dtype": "bfloat16", "layout": "dense"},
                                   Requirement("rms_norm@1", "bfloat16", "dense")],
                                  self.scheme, contracts={"matmul@1"})
        self.assertEqual([r.quant for r in reqs], ["awq_int4/g128/float16", None])
        lock = resolve(reqs[:1], [_cap("gemm", "torch"),
                                   _cap("awq_gemm", "cuda", ["awq_int4/g128/float16"])])
        out = quant_format.receipt(self.scheme, reqs, lock)
        self.assertEqual(out["key"], "awq_int4/g128/float16")
        self.assertEqual(out["format"], AWQ)
        self.assertEqual(out["kernels"], [{"contract": "matmul@1", "implementation": "awq_gemm",
                                           "provider": "cuda", "digest": "sha256:awq_gemm",
                                           "fallback_reason": None}])

    def test_no_kernel_for_the_scheme_rejects_instead_of_dequantizing(self):
        reqs = quant_format.stamp([Requirement.from_dict(
            {"contract": "matmul@1", "dtype": "bfloat16", "layout": "dense",
             "fallback": {"implementation": "gemm", "digest": "sha256:gemm"}})], self.scheme)
        with self.assertRaises(OperatorRejected) as raised:
            resolve(reqs, [_cap("gemm", "torch")])
        self.assertIn("no implicit dequantization", str(raised.exception))

    def test_unquantized_artifacts_change_nothing(self):
        reqs = [Requirement("matmul@1", "bfloat16", "dense")]
        self.assertEqual(quant_format.stamp(reqs, None), reqs)
        self.assertIsNone(quant_format.receipt(None, reqs, resolve(reqs, [_cap("gemm", "torch")])))
        self.assertNotIn("quant", reqs[0].as_dict())
        self.assertNotIn("quants", _cap("gemm", "torch").as_dict())

    def test_one_artifact_has_one_format(self):
        other = Requirement("matmul@1", "bfloat16", "dense", quant="gptq_int4/g128/float16")
        with self.assertRaisesRegex(ValueError, "artifact is awq_int4"):
            quant_format.stamp([other], self.scheme)
        lock = resolve([other], [_cap("w4", "cuda", ["gptq_int4/g128/float16"])])
        with self.assertRaisesRegex(ValueError, "artifact is awq_int4"):
            quant_format.receipt(self.scheme, [other], lock)

    def test_repack_records_layouts_and_digests(self):
        data, record = quant_format.repack(self.scheme, "layers.0.qweight", b"\x01\x02\x03\x04",
                                           "marlin", lambda b: bytes(reversed(b)))
        self.assertEqual(data, b"\x04\x03\x02\x01")
        self.assertEqual((record.from_layout, record.to_layout), ("awq-packed", "marlin"))
        self.assertTrue(record.before.startswith("sha256:"))
        self.assertNotEqual(record.before, record.after)
        reqs = quant_format.stamp([Requirement("matmul@1", "bfloat16", "dense")], self.scheme)
        lock = resolve(reqs, [_cap("marlin_gemm", "cuda", [self.scheme.key])])
        out = quant_format.receipt(self.scheme, reqs, lock, [record])
        self.assertEqual(out["repacks"], [record.as_dict()])
        with self.assertRaisesRegex(ValueError, "keeps the artifact layout"):
            quant_format.repack(self.scheme, "w", b"x", "awq-packed", bytes)
        with self.assertRaisesRegex(ValueError, "no bytes"):
            quant_format.repack(self.scheme, "w", b"x", "marlin", lambda b: b"")

    def test_imports_without_torch(self):
        code = ("import sys; sys.modules['torch'] = None; "
                f"sys.path[:0] = [{str(_REPO / 'src/platform/python')!r}]; "
                "import runtime.quant_format, plugin_sdk.operators")
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
