"""Run with the optional Omni worker to check its text-only attention substitution."""

import copy
import unittest

import torch
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniTextConfig
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniThinkerTextModel

from text_attention import bind_text_attention


class TextAttentionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_equal_axis_decode_after_multimodal_prefill(self):
        torch.manual_seed(303)
        torch.set_num_threads(1)
        config = Qwen2_5OmniTextConfig(
            vocab_size=103, hidden_size=32, intermediate_size=48, head_dim=8,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            rope_parameters={"rope_type": "default", "mrope_section": [1, 1, 2]},
        )
        config._attn_implementation = "sdpa"
        model = Qwen2_5OmniThinkerTextModel(config).eval()
        original = model.layers[0].self_attn
        decode = bind_text_attention(model)
        self.assertIs(model.layers[0].self_attn, original)
        self.assertIs(decode.layers[0].self_attn.q_proj.weight, original.q_proj.weight)
        cache = model(input_ids=torch.tensor([[2, 17, 8, 9]]),
                      position_ids=torch.tensor([[[0, 1, 1, 2]], [[0, 1, 2, 2]], [[0, 2, 1, 2]]]),
                      use_cache=True).past_key_values
        replica = copy.deepcopy(cache)
        for token, position in ((6, 3), (9, 4), (20, 33), (39, 127)):
            args = dict(input_ids=torch.tensor([[token]]), position_ids=torch.full((3, 1, 1), position),
                        use_cache=True)
            expected = model(**args, past_key_values=cache)
            actual = decode(**args, past_key_values=replica)
            torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, rtol=0, atol=0)
            for a, b in zip(replica.layers, cache.layers, strict=True):
                torch.testing.assert_close(a.keys, b.keys, rtol=0, atol=0)
                torch.testing.assert_close(a.values, b.values, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
