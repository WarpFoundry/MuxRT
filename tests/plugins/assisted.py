"""Check independent draft-cache ownership and partial rejection against greedy target output."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugins.llm.decoding.assisted import AssistedDecoder, DraftSession


class AssistedTest(unittest.TestCase):
    def test_interleaved_generations_match_target_after_rejections(self):
        try:
            import torch
            from transformers import LlamaConfig, LlamaForCausalLM
        except ImportError as exc:
            self.skipTest(str(exc))
        torch.manual_seed(35)
        torch.set_num_threads(1)
        cfg = LlamaConfig(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa",
                          bos_token_id=1, eos_token_id=None, pad_token_id=0)
        target = LlamaForCausalLM(cfg).eval()
        draft = LlamaForCausalLM(cfg).eval()
        mod = AssistedDecoder(SimpleNamespace(speculative_target=target), draft, {"draft_tokens": 3})
        prompts = [[8, 5, 2], [2, 3, 4]]
        states = [mod.open("spec-generate", {"input_ids": p, "max_new_tokens": 12}) for p in prompts]
        results = {}
        with torch.inference_mode():
            while len(results) < len(prompts):
                for index, state in enumerate(states):
                    if index not in results:
                        step = mod.step(state)
                        if "output" in step:
                            results[index] = step["output"]
            for idx, prompt in enumerate(prompts):
                ids = torch.tensor([prompt])
                expect = target.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=12)
                self.assertEqual(results[idx]["token_ids"], expect[0, len(prompt):].tolist())
                self.assertGreater(results[idx]["proposed_tokens"], results[idx]["accepted_tokens"])
                states[idx].close()

    def test_full_acceptance_then_partial_rejection_reuses_only_valid_draft_kv(self):
        try:
            import torch
            from transformers import LlamaConfig, LlamaForCausalLM
        except ImportError as exc:
            self.skipTest(str(exc))
        torch.manual_seed(294)
        torch.set_num_threads(1)
        config = LlamaConfig(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, eos_token_id=None, pad_token_id=0)
        model = LlamaForCausalLM(config).eval()
        session = DraftSession(model)
        history = [5, 3, 8]
        session.extend(history)
        with torch.inference_mode():
            for accepted in (4, 1, 0, 2):
                proposals = session.propose(4, set())
                ids = torch.tensor([history])
                greedy = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=4,
                                        do_sample=False)[0, len(history):].tolist()
                self.assertEqual(proposals, greedy)
                replacement = (greedy[min(accepted, 3)] + 1) % config.vocab_size
                tokens = proposals[:accepted] + [replacement]
                session.extend(tokens)
                history.extend(tokens)
