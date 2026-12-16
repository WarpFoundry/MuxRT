from types import SimpleNamespace
import unittest

from check_answer_width import success_set
from decode_likelihood import top_token
from vllm_runtime import bf16_kv_bytes


class AnswerWidth(unittest.TestCase):
    def test_forced_id_first_does_not_break_tie(self):
        scores = {t: SimpleNamespace(logprob=p) for t, p in ((32, -0.7), (2, -0.7), (8, -2))}
        self.assertEqual(top_token(scores, 8), [2, 32])
        with self.assertRaisesRegex(ValueError, "truncated"):
            top_token(scores, 2)

    def test_answer_includes_stop_and_seed(self):
        cases = [(s, "inventory", "q", [4], [35, 32, 32, 2]) for s in (3, 7)]
        self.assertEqual(success_set(cases, [[35, 32, 2, 9], [35, 32, 32, 2]], 50), {(7, "q")})
        with self.assertRaises(ValueError):
            success_set(cases, [[35, 32, 32, 2]], 50)

    def test_kv_geometry(self):
        gqa = dict(hidden_size=2560, num_attention_heads=32, num_key_value_heads=8,
                   num_hidden_layers=36, head_dim=128)
        mha = dict(hidden_size=2048, num_attention_heads=32, num_key_value_heads=32,
                   num_hidden_layers=24)
        self.assertEqual(bf16_kv_bytes(gqa, 2), 288 << 20)
        self.assertEqual(bf16_kv_bytes(mha, 2), 384 << 20)
        self.assertEqual(bf16_kv_bytes(mha, 4), 768 << 20)
        routed = dict(hidden_size=1024, num_attention_heads=16, num_key_value_heads=8,
                      num_hidden_layers=28, head_dim=128)
        self.assertEqual(bf16_kv_bytes(routed, 4), 448 << 20)
