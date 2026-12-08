"""Small real-network regression for optional DFlash; run with its worker dependencies."""
import unittest
from pathlib import Path
import sys
from types import SimpleNamespace

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]

from plugins.llm.decoding.dflash_block import DFlash


class BlockDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from dflash.model import DFlashDraftModel
            from transformers import Qwen3Config, Qwen3ForCausalLM
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))
        torch.manual_seed(12)
        torch.set_num_threads(1)
        shared = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_attention_heads=4,
                      num_key_value_heads=2, num_hidden_layers=3, head_dim=8, attn_implementation='sdpa')
        cls.model = Qwen3ForCausalLM(Qwen3Config(**shared)).eval()
        draft = DFlashDraftModel(Qwen3Config(**shared, block_size=4, num_target_layers=3,
                                            dflash_config={'target_layer_ids': [0, 1], 'mask_token_id': 63})).eval()
        cls.plugin = DFlash(SimpleNamespace(speculative_target=cls.model), draft, 4, 1)

    def decode(self, prompt, cap, stops=()):
        session = self.plugin.open('spec-generate', dict(input_ids=prompt, max_new_tokens=cap, stop_ids=stops))
        while 'output' not in (step := self.plugin.step(session)):
            pass
        return step['output']

    def test_measurement_starts_once_even_if_rounds_share_a_slice(self):
        from time import perf_counter_ns

        prompt = dict(input_ids=[1, 7, 9], max_new_tokens=6, measure_decode=True)
        before = perf_counter_ns()
        session = self.plugin.open("spec-generate", prompt)
        while "output" not in (reply := self.plugin.step(session)):
            pass
        session.close()
        result = reply["output"]
        self.assertTrue(before <= result["decode_started_ns"] <= perf_counter_ns())
        self.assertEqual(result["token_ids"], self.decode(prompt['input_ids'], 6)['token_ids'])
        self.assertNotIn('decode_started_ns', self.decode(prompt['input_ids'], 1))

    def test_tokens_cap_and_eos(self):
        import torch
        ids = [13, 19, 2, 7]
        with torch.inference_mode():
            expected = self.model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                                           do_sample=False, max_new_tokens=12, eos_token_id=None,
                                           pad_token_id=0)[0, len(ids):].tolist()
        row = self.decode(ids, 12)
        self.assertEqual(row['token_ids'], expected)
        self.assertEqual(row['verification_tokens'], 11)
        self.assertGreater(row['proposed_tokens'], row['accepted_tokens'])
        self.assertEqual(self.decode(ids, 1)['token_ids'], expected[:1])
        for eos in (expected[0], expected[5]):
            self.assertEqual(self.decode(ids, 12, [eos])['token_ids'], expected[:expected.index(eos)+1])

    def test_no_draft_features_for_target_only_requests(self):
        from unittest.mock import patch

        prompt = [4, 12, 6]
        first, second = self.decode(prompt, 2)["token_ids"]
        for cap, stops, expected in ((1, [], [first]), (2, [], [first, second]), (8, [first], [first])):
            with self.subTest(cap=cap), patch.object(self.plugin, "features", side_effect=AssertionError):
                state = self.plugin.open("spec-generate", dict(input_ids=prompt, max_new_tokens=cap, stop_ids=stops))
                if cap <= 2:
                    self.assertIsNone(state.draft_cache)
                while "output" not in (reply := self.plugin.step(state)):
                    pass
                self.assertEqual(reply["output"]["token_ids"], expected)
                self.assertEqual(reply["output"]["proposed_tokens"], 0)
                self.assertIsNone(state.features)

    def test_final_target_turn_keeps_committed_kv_without_retaining_draft_features(self):
        prompt = [4, 12, 6]
        engine = self.plugin
        request = dict(input_ids=prompt, max_new_tokens=16)
        first = engine.open("spec-generate", request)
        engine.step(first)
        # Preserve the first proposal width. Stop just after a later ordinary
        # round, so its target cache must remain usable for one last prediction.
        engine.step(first)
        cap = first.emitted + 1
        expected = self.decode(prompt, 16)["token_ids"][:cap]
        state = engine.open("spec-generate", dict(request, max_new_tokens=cap))
        while state.emitted < cap - 1:
            engine.step(state)
        self.assertEqual(state.emitted, cap - 1)
        self.assertIsNone(state.features)
        self.assertEqual(engine.step(state)["output"]["token_ids"], expected)

    def test_finite_budget_yields_before_another_indivisible_round(self):
        from unittest.mock import patch
        from plugins.llm.decoding.dflash_block import Session

        engine = DFlash(SimpleNamespace(speculative_target=self.model), self.plugin.draft, 4, 4)
        now = 0.0
        state = Session(emitted=1, cap=100, ended=False, last_round_s=0.)

        def advance(session):
            nonlocal now
            now += .030
            session.emitted += 2

        with patch.object(engine, "round", advance), patch("plugins.llm.decoding.dflash_block.perf_counter", lambda: now):
            for budget, count in [(42, 2), (0, 2), (75, 4), (None, 8)]:
                reply = engine.step_with_budget(state, budget)
                self.assertEqual(reply["work"]["count"], count)

    def test_arrival_hint_returns_after_a_committed_round(self):
        from unittest.mock import patch
        from plugins.llm.decoding.dflash_block import Session

        engine = DFlash(SimpleNamespace(speculative_target=self.model), self.plugin.draft, 4, 4)
        state = Session(emitted=1, cap=100, ended=False, last_round_s=0.)
        def advance(session):
            session.emitted += 2
        with patch.object(engine, "round", advance), patch("plugins.llm.decoding.dflash_block.yield_requested", return_value=True):
            self.assertEqual(engine.step_with_budget(state, None)["work"]["count"], 2)
        with patch.object(engine, "round", advance):
            self.assertEqual(engine.step_with_budget(state, None)["work"]["count"], 8)

    def test_tree_verification_and_capacity_fallback(self):
        import torch

        model = self.model
        class CpuTree:
            fixed_width = True

            def __init__(self, layers, parents):
                self.layers, self.parents = layers, parents

            def prefill(self, ids):
                self.prefix = ids
                out = model(ids, output_hidden_states=True)
                return out.logits[:, -1].argmax(-1, keepdim=True), tuple(out.hidden_states[i + 1] for i in self.layers)

            def prefill_token(self, ids):
                self.prefix = ids
                self.token_only = True
                return model(ids).logits[:, -1].argmax(-1, keepdim=True)

            def verify(self, nodes):
                self.nodes = nodes
                outputs, taps = [], [[] for _ in self.layers]
                for index in range(len(self.parents)):
                    path = [index]
                    while self.parents[path[-1]] >= 0:
                        path.append(self.parents[path[-1]])
                    ids = torch.cat((self.prefix, nodes[:, path[::-1]]), dim=1)
                    out = model(ids, output_hidden_states=True)
                    outputs.append(out.logits[:, -1:].argmax(-1))
                    for bank, layer in zip(taps, self.layers):
                        bank.append(out.hidden_states[layer + 1][:, -1:])
                return torch.cat(outputs, 1), tuple(torch.cat(bank, 1) for bank in taps)

            def commit_tree(self, path):
                self.prefix = torch.cat((self.prefix, self.nodes[:, path]), dim=1)

        prompt = [4, 12, 6]
        for cap, fits in [(2, True), (11, True), (8, False)]:
            base = SimpleNamespace(speculative_target=model,
                open_dflash_tree_verifier=lambda layers, parents, length: CpuTree(layers, parents) if fits else None)
            engine = DFlash(base, self.plugin.draft, 4, 1, sibling_count=2)
            session = engine.open("spec-generate", dict(input_ids=prompt, max_new_tokens=cap))
            while "output" not in (reply := engine.step(session)):
                pass
            self.assertEqual(reply["output"]["token_ids"], self.decode(prompt, cap)["token_ids"])
            self.assertEqual("sibling_hits" in reply["output"], fits)
            self.assertEqual(getattr(session.target_cache, "token_only", False), cap <= 2 and fits)

        from copy import copy
        draft = copy(self.plugin.draft)
        slot = CpuTree(draft.target_layer_ids, (-1, 0, 1, 2, 0, 4))
        def propose(hidden, anchor, previous, forks):
            # Force both alternate edges to match independent target predictions.
            ids = torch.cat((slot.prefix, anchor), dim=1)
            branch = []
            for _ in range(forks):
                token = model(ids).logits[:, -1].argmax(-1, keepdim=True)
                branch.append(token)
                ids = torch.cat((ids, token), dim=1)
            return ((branch[0] + 1) % model.config.vocab_size).expand(1, 3), torch.cat(branch, dim=1)
        draft.propose_from_hidden = propose
        base = SimpleNamespace(speculative_target=model, open_dflash_tree_verifier=lambda *args: slot)
        engine = DFlash(base, draft, 4, 1, continuation_length=2)
        self.assertEqual(engine.parents, slot.parents)
        session = engine.open("spec-generate", dict(input_ids=prompt, max_new_tokens=11))
        while "output" not in (reply := engine.step(session)):
            pass
        self.assertEqual(reply["output"]["token_ids"], self.decode(prompt, 11)["token_ids"])
        self.assertGreaterEqual(reply["output"]["accepted_tokens"], 6)
        self.assertGreater(reply["output"]["sibling_hits"], 0)

    def test_proposer_remapping_keeps_target_history_and_predictions(self):
        import torch
        from unittest.mock import patch

        plugin = self.plugin
        prompt, cap = [1, 7, 9], 8
        ids = torch.tensor([prompt])
        with torch.inference_mode():
            reference = self.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                            max_new_tokens=cap, eos_token_id=None,
                                            pad_token_id=0)[0, len(prompt):].tolist()

        def remap(hidden, anchor, previous, forks):
            anchor.add_(1).remainder_(plugin.target.config.vocab_size)
            previous.fill_(0)
            return anchor.expand(1, hidden.shape[1] - 1), None

        with torch.inference_mode(), patch.object(plugin.draft, "propose_from_hidden", remap, create=True):
            state = plugin.open("spec-generate", dict(input_ids=prompt, max_new_tokens=cap))
            try:
                while "output" not in (result := plugin.step(state)):
                    pass
                self.assertEqual(result["output"]["token_ids"], reference)
                self.assertEqual(state.prompt.tolist(), [prompt])
            finally:
                state.close()

    def test_private_proposal_vocabulary_cannot_change_target_verification(self):
        import torch
        from unittest.mock import patch

        ids = [13, 19, 2, 7]
        expected = self.decode(ids, 12)["token_ids"]
        calls = []

        def propose(hidden):
            calls.append(hidden.shape[1])
            return hidden.new_zeros((*hidden.shape[:-1], self.model.config.vocab_size))

        with patch.object(self.plugin.draft, "proposal_output_head", propose, create=True):
            actual = self.decode(ids, 12)
        self.assertTrue(calls)
        self.assertEqual(actual["token_ids"], expected)

    def test_package_maps_chat_to_its_decoder_and_formats_the_result(self):
        payload = dict(input_ids=[4, 12, 19], max_new_tokens=7)
        expected = self.decode(payload['input_ids'], payload['max_new_tokens'])

        def prepare(task, data):
            self.assertEqual((task, data), ('chat', {'messages': []}))
            return payload, lambda result: {'tokens': result['token_ids'], 'rounds': result['verification_steps']}

        base = SimpleNamespace(speculative_target=self.model, prepare_speculative_request=prepare)
        plugin = DFlash(base, self.plugin.draft, 4, 1)
        session = plugin.open('chat', {'messages': []})
        while 'output' not in (step := plugin.step(session)):
            pass
        session.close()
        self.assertEqual(step['output'], {'tokens': expected['token_ids'], 'rounds': expected['verification_steps']})

    def test_adaptive_width_is_request_local_and_greedy_verified(self):
        base = SimpleNamespace(speculative_target=self.model)
        plugin = DFlash(base, self.plugin.draft, 4, 1, min_width=2)
        payload = dict(input_ids=[1, 18, 9], max_new_tokens=16)
        first = plugin.open("spec-generate", payload)
        second = plugin.open("spec-generate", payload)
        plugin.adjust_width(first, 3, 0)
        plugin.adjust_width(first, 3, 0)
        self.assertEqual((first.proposal_width, second.proposal_width), (2, 4))
        plugin.adjust_width(first, 1, 0)
        plugin.adjust_width(first, 1, 0)
        self.assertEqual(first.proposal_width, 2)
        plugin.adjust_width(first, 1, 1)
        plugin.adjust_width(first, 1, 1)
        self.assertEqual(first.proposal_width, 4)
        while "output" not in (reply := plugin.step(first)):
            pass
        self.assertEqual(reply["output"]["token_ids"], self.decode(payload["input_ids"], 16)["token_ids"])
        first.close()
        second.close()

    def test_buffered_draft_overwrites_rejected_suffix_in_place(self):
        import torch
        from plugins.llm.decoding.dflash_block import DenseDraftCache

        cache = DenseDraftCache(8)
        # K/V arrive with heads before time and need not be contiguous.
        first = torch.arange(24).reshape(1, 4, 2, 3).transpose(1, 2)
        second = first[..., :3, :] + 50
        keys, values = cache.update(first, first + 10, 0)
        pointers = (keys.data_ptr(), values.data_ptr())
        cache.crop(-2)
        keys, values = cache.update(second, second + 10, 0)
        expected = torch.cat((first[..., :2, :], second), dim=-2)
        self.assertTrue(torch.equal(keys, expected))
        self.assertTrue(torch.equal(values, expected + 10))
        self.assertEqual((keys.data_ptr(), values.data_ptr()), pointers)
        self.assertEqual(cache.get_seq_length(), 5)

    def test_buffered_draft_keeps_sessions_independent_and_within_the_plan(self):
        from unittest.mock import Mock

        base = SimpleNamespace(speculative_target=self.model, open_dflash_verifier=Mock(return_value=None))
        plugin = DFlash(base, self.plugin.draft, 4, 1, buffered_draft_context=18)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            plugin.open("spec-generate", dict(input_ids=[1, 2, 3], max_new_tokens=16))
        base.open_dflash_verifier.assert_not_called()
        for invalid in [0, -1]:
            with self.assertRaisesRegex(ValueError, "positive plan context"):
                DFlash(base, self.plugin.draft, 4, 1, buffered_draft_context=invalid)
        incompatible = SimpleNamespace(block_size=4, config=SimpleNamespace(layer_types=["linear_attention"]))
        with self.assertRaisesRegex(ValueError, "full-attention"):
            DFlash(base, incompatible, 4, 1, buffered_draft_context=18)
        warm = plugin.probe(dict(input_ids=[3, 1], max_new_tokens=6))
        self.assertEqual(warm["draft_cache_positions"], 22)
        self.assertEqual(warm["draft_cache_bytes"], 2 * 3 * 2 * 22 * 8 * 4)
        inputs = [([1, 3, 2], 15), ([4, 9, 5], 9)]
        sessions = [plugin.open("spec-generate", dict(input_ids=ids, max_new_tokens=cap)) for ids, cap in inputs]
        outputs = {}
        while len(outputs) < len(sessions):
            for i, session in enumerate(sessions):
                if i not in outputs and "output" in (reply := plugin.step(session)):
                    outputs[i] = reply["output"]
        for i, (ids, cap) in enumerate(inputs):
            self.assertEqual(outputs[i], self.decode(ids, cap))
            sessions[i].close()

    def test_custom_fixed_verifier(self):
        from transformers import DynamicCache
        target, draft = self.model, self.plugin.draft
        touched = []

        class Verifier:
            fixed_width = True

            def __init__(self):
                self.cache = DynamicCache(config=target.config)

            def prefill(self, ids):
                result = target(ids, past_key_values=self.cache, use_cache=True, output_hidden_states=True)
                return result.logits[:, -1:].argmax(-1), [result.hidden_states[i + 1] for i in draft.target_layer_ids]

            def verify(self, ids):
                self.width = ids.shape[1]
                touched.append(self.width)
                result = target(ids, past_key_values=self.cache, use_cache=True, output_hidden_states=True)
                return result.logits.argmax(-1), [result.hidden_states[i + 1] for i in draft.target_layer_ids]

            def commit(self, accepted, width):
                self.cache.crop(accepted - width)

            def close(self):
                touched.append('closed')

        ids = [1, 19, 14]
        base = SimpleNamespace(speculative_target=target, open_dflash_verifier=lambda *_: Verifier())
        plugin = DFlash(base, draft, 4, 1)
        session = plugin.open('spec-generate', dict(input_ids=ids, max_new_tokens=6))
        while 'output' not in (step := plugin.step(session)):
            pass
        session.close()
        self.assertEqual(step['output']['token_ids'], self.decode(ids, 6)['token_ids'])
        self.assertEqual(set(touched[:-1]), {4})
        self.assertEqual(touched[-1], 'closed')

    def test_expired_slice_yields_after_prefill(self):
        session = self.plugin.open('spec-generate', dict(input_ids=[1, 2], max_new_tokens=12))
        first = self.plugin.step_with_budget(session, 0)
        self.assertNotIn('output', first)
        self.assertEqual(session.rounds, 0)
        self.plugin.step_with_budget(session, 0)
        self.assertEqual(session.rounds, 1)

    def test_one_remaining_output_needs_no_draft(self):
        row = self.decode([18, 12, 11], 2)
        self.assertEqual(len(row['token_ids']), 2)
        self.assertEqual(row['proposed_tokens'], 0)
        self.assertEqual(row['verification_steps'], 1)

    def test_delegate_retains_cancel(self):
        original = SimpleNamespace(close=lambda: None)
        plugin = DFlash(SimpleNamespace(speculative_target=self.model, open=lambda *_: original,
                                        step=lambda state: state), self.plugin.draft, 4, 1)
        session = plugin.open('embedding', {})
        self.assertIs(session, original)
        self.assertIs(plugin.step(session), original)


if __name__ == '__main__':
    unittest.main()
