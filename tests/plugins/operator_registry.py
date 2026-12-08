"""Operator contracts resolve to a lock that names each implementation, provider and digest."""
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugin_sdk.operators import (Capability, Lock, OperatorRejected, Rejection, Requirement,
                                  load_declarations, parse_contract, resolve, resolve_for_load,
                                  source_digest)

CASES = _REPO / "src/platform/crates/plugin-core/tests/operator_cases.json"
LLM_OPERATORS = _REPO / "src/plugins/llm/operators"
DEVICES = _REPO / "src/plugins/devices"


def cap(contract, provider, dtypes, max_tokens=None):
    return Capability(contract, f"{provider}_impl", provider, f"sha256:{provider}",
                      tuple(dtypes), ("paged",), max_tokens)


def req(contract, dtype, tokens=None, fallback=False):
    return Requirement.from_dict({
        "contract": contract, "dtype": dtype, "layout": "paged", "tokens": tokens,
        **({"fallback": {"implementation": "generic", "digest": "sha256:g"}} if fallback else {})})


class OperatorRegistryTest(unittest.TestCase):
    def test_the_shared_cases_resolve_like_the_rust_twin(self):
        cases = json.loads(CASES.read_text())
        self.assertTrue(cases)
        for case in cases:
            with self.subTest(case["name"]):
                reqs = [Requirement.from_dict(r) for r in case["requirements"]]
                caps = [Capability.from_dict(c) for c in case["capabilities"]]
                if "lock" in case:
                    lock = resolve(reqs, caps)
                    self.assertEqual(lock.as_dict()["operators"], case["lock"])
                    self.assertEqual(Lock.from_json(lock.to_json()), lock)
                else:
                    with self.assertRaises(OperatorRejected) as raised:
                        resolve(reqs, caps)
                    self.assertEqual([r.as_dict() for r in raised.exception.rejections],
                                     case["rejections"])

    def test_contracts_parse_and_bad_ones_are_rejected(self):
        self.assertEqual(str(parse_contract("paged_attn@1")), "paged_attn@1")
        for bad in ["paged_attn", "paged_attn@0", "paged_attn@01", "Paged@1", "@1", "a@x",
                    "1a@1", "a@4294967296", "a@١"]:
            with self.subTest(bad), self.assertRaises(ValueError):
                parse_contract(bad)
        with self.assertRaises(ValueError):
            Requirement.from_dict({"contract": "a@1", "dtype": "x", "layout": "y", "extra": 1})
        with self.assertRaises(ValueError):
            Requirement.from_dict({"contract": "a@1", "dtype": "x", "layout": "y", "tokens": True})

    def test_preference_order_and_one_implementation_per_contract(self):
        caps = [cap("paged_attn@1", "cuda", ["bf16"], 256), cap("paged_attn@1", "triton", ["bf16", "fp16"])]
        lock = resolve([req("paged_attn@1", "bf16", 128)], caps)
        self.assertEqual(lock.operators["paged_attn@1"].provider, "cuda")
        lock = resolve([req("paged_attn@1", "bf16"), req("paged_attn@1", "fp16")], caps)
        self.assertEqual(lock.operators["paged_attn@1"].provider, "triton")

    def test_a_lock_round_trips_reports_and_detects_changes(self):
        caps = [cap("paged_attn@1", "cuda", ["bf16"])]
        lock = resolve([req("paged_attn@1", "bf16", fallback=True)], caps)
        self.assertEqual(Lock.from_json(lock.to_json()), lock)
        self.assertEqual(lock.check(lock), [])
        self.assertEqual(lock.receipt(), [{"contract": "paged_attn@1", "implementation": "cuda_impl",
                                           "provider": "cuda", "digest": "sha256:cuda",
                                           "fallback_reason": None}])
        changed = [Capability(**{**caps[0].__dict__, "digest": "sha256:new"})]
        fresh = resolve([req("paged_attn@1", "bf16", fallback=True)], changed)
        self.assertEqual(lock.check(fresh), [Rejection("paged_attn@1", "cuda_impl digest changed")])
        fallen = resolve([req("paged_attn@1", "bf16", fallback=True)], [])
        self.assertEqual(fallen.receipt()[0]["fallback_reason"], "no provider offers it")
        self.assertEqual(lock.check(fallen)[0].reason, "locked cuda_impl, resolves to generic")
        self.assertEqual([r.reason for r in fallen.check(Lock({}))], ["no longer required"])
        for bad in ['{"version": 2, "operators": {}}', '{"operators": {}}',
                    '{"version": 1, "operators": {"a@1": {"contract": "b@1", "implementation": "x", '
                    '"provider": "p", "digest": "d", "fallback_reason": null}}}',
                    '{"version": 1, "operators": {"a@1": {"contract": "a@1", "implementation": "x", '
                    '"provider": "p", "digest": "d", "fallback_reason": "both"}}}']:
            with self.subTest(bad), self.assertRaises(ValueError):
                Lock.from_json(bad)

    def test_the_shipped_providers_declare_their_operators(self):
        (swiglu,) = load_declarations(LLM_OPERATORS)
        self.assertEqual((swiglu.contract, swiglu.provider), ("swiglu@1", "llm.operators"))
        self.assertEqual(swiglu.digest, source_digest(LLM_OPERATORS / "swiglu.py"))
        (paged,) = load_declarations(DEVICES)
        self.assertEqual((paged.contract, paged.provider), ("paged_attn@1", "devices.shared"))
        self.assertEqual(load_declarations(LLM_OPERATORS / "native"), [])

    def test_a_load_writes_the_lock_and_rejects_a_changed_source(self):
        reqs = [{"contract": "swiglu@1", "dtype": "bfloat16", "layout": "dense"},
                {"contract": "paged_attn@1", "dtype": "bfloat16", "layout": "paged"},
                {"contract": "rope@1", "dtype": "bfloat16", "layout": "dense",
                 "fallback": {"implementation": "rope_reference", "digest": "sha256:r"}}]
        with TemporaryDirectory() as tmp:
            ops = Path(tmp, "operators")
            shutil.copytree(LLM_OPERATORS, ops, ignore=shutil.ignore_patterns("__pycache__", "native"))
            lock_path = Path(tmp, "operators.lock.json")
            first = resolve_for_load(reqs, [ops, DEVICES], lock_path)
            self.assertTrue(lock_path.is_file())
            rows = {r["contract"]: r for r in first.receipt()}
            self.assertEqual(rows["swiglu@1"]["provider"], "llm.operators")
            self.assertEqual(rows["paged_attn@1"]["provider"], "devices.shared")
            self.assertEqual(rows["rope@1"]["fallback_reason"], "no provider offers it")
            self.assertEqual(resolve_for_load(reqs, [ops, DEVICES], lock_path), first)
            with open(ops / "swiglu.py", "a") as f:
                f.write("\n# edited\n")
            with self.assertRaises(OperatorRejected) as raised:
                resolve_for_load(reqs, [ops, DEVICES], lock_path)
            self.assertEqual(raised.exception.rejections,
                             [Rejection("swiglu@1", "swiglu digest changed")])
            with self.assertRaises(OperatorRejected):
                resolve_for_load(reqs[1:2], [ops], Path(tmp, "other.json"))

    def test_a_source_outside_the_provider_is_refused(self):
        with TemporaryDirectory() as tmp:
            plugin = Path(tmp, "p")
            plugin.mkdir()
            Path(tmp, "outside.py").write_text("")
            (plugin / "muxrt-plugin.json").write_text('{"id": "p"}')
            (plugin / "muxrt-operators.json").write_text(json.dumps({"operators": [
                {"contract": "a@1", "implementation": "a", "source": "../outside.py",
                 "dtypes": ["x"], "layouts": ["y"]}]}))
            with self.assertRaises(ValueError):
                load_declarations(plugin)

    def test_the_registry_needs_no_device_library(self):
        code = ("import sys; sys.modules['torch'] = None; sys.modules['numpy'] = None\n"
                f"sys.path[:0] = [{str(_REPO / 'src/platform/python')!r}]\n"
                "import plugin_sdk.operators")
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
