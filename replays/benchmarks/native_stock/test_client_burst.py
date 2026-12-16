import unittest

from check_client_burst import intervals, measure, verify


class ClientBurstTest(unittest.TestCase):
    def setUp(self):
        self.panel = [[([1, 2], 64)]*4]
        self.trial = {"1": dict(ns=10, tokens=[[1] for _ in range(4)]),
                      "64": dict(ns=640, tokens=[[1]*64 for _ in range(4)])}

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

    def test_reject_mismatched_plan(self):
        run = dict(engine="muxrt", schedule="one", sessions=4, context=1024, bf16_reduction="full")
        verify(run, dict(schedule="one"), "muxrt", "bf16")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify(run, dict(schedule="two"), "muxrt", "bf16")
        with self.assertRaisesRegex(ValueError, "capacity"):
            verify(dict(run, sessions=2), {}, "muxrt", "bf16")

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
