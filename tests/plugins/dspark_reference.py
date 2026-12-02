"""Run with the optional DeepSpec source and Transformers version in the benchmark guide."""

import copy
import unittest
from types import SimpleNamespace

import torch
from deepspec.eval.dspark.evaluator import Qwen3DSparkEvaluator
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from transformers import Qwen3Config, Qwen3ForCausalLM

from plugins.decoding.dspark import DSpark


class DSparkVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(71)
        torch.set_num_threads(2)
        cfg = Qwen3Config(vocab_size=128, hidden_size=32, head_dim=8, intermediate_size=48,
                          num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                          attn_implementation="sdpa", max_position_embeddings=128)
        cls.target = Qwen3ForCausalLM(cfg).eval()
        draft_cfg = copy.deepcopy(cfg)
        for k, v in dict(num_hidden_layers=1, layer_types=["full_attention"], num_target_layers=3,
                         target_layer_ids=[0, 1], mask_token_id=127, num_anchors=1, block_size=4,
                         enable_confidence_head=True, confidence_head_with_markov=True,
                         markov_rank=4, markov_head_type="vanilla").items():
            setattr(draft_cfg, k, v)
        cls.draft = Qwen3DSparkModel(draft_cfg).eval()

    def compare(self, target, draft, cap, stops):
        # Upstream initialization normally selects a CUDA rank and builds real checkpoints.
        # Only model placement/loading is supplied here; its decoding loop remains unchanged.
        evaluator = object.__new__(Qwen3DSparkEvaluator)
        evaluator.args = SimpleNamespace(max_new_tokens=cap, temperature=0.0, confidence_threshold=.3)
        evaluator.target_model = target
        evaluator.draft_model = draft
        evaluator.confidence_head_recorder = None
        ids = [1, 17, 6]
        with torch.inference_mode():
            reference = evaluator.generate_one_sample(input_ids=torch.tensor([ids]), stop_token_ids=stops)
        plugin = DSpark(SimpleNamespace(speculative_target=target), draft, .3)
        session = plugin.open("spec-generate", dict(input_ids=ids, max_new_tokens=cap, stop_ids=stops))
        while "output" not in (step := plugin.step(session)):
            pass
        session.close()
        actual = step["output"]
        self.assertEqual(actual["token_ids"], reference.output_ids[0, len(ids):].tolist())
        self.assertEqual(actual["verification_tokens"], len(actual["token_ids"]) - 1)
        return actual

    def test_rejection_and_early_stop(self):
        result = self.compare(self.target, self.draft, 14, [])
        self.assertLess(result["accepted_tokens"], result["proposed_tokens"])
        stopped = self.compare(self.target, self.draft, 14, [result["token_ids"][1]])
        self.assertEqual(stopped["token_ids"], result["token_ids"][:2])

    def test_fully_accepted_tail_and_prefill_eos(self):
        target, draft = copy.deepcopy(self.target), copy.deepcopy(self.draft)
        with torch.no_grad():
            for model in (target, draft):
                for param in model.parameters():
                    param.zero_()
        result = self.compare(target, draft, 6, [])
        self.assertEqual(result["accepted_tokens"], 4)
        self.assertEqual(result["verification_steps"], 1)
        self.assertEqual(self.compare(target, draft, 8, [0])["verification_steps"], 0)


if __name__ == "__main__":
    unittest.main()
