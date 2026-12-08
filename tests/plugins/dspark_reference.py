"""Run with the optional DeepSpec source and Transformers version in the benchmark guide."""

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from deepspec.eval.dspark.evaluator import Qwen3DSparkEvaluator
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from plugins.llm.decoding.dspark import DSpark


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

    def test_bound_draft_cache_owns_each_session_and_rejects_excess_context_at_open(self):
        from plugins.llm.decoding.draft_cache import DensePrefixCache
        from runtime.extension import PlanInputMismatch

        allocated = []

        def allocate(capacity):
            cache = DensePrefixCache(capacity)
            allocated.append(cache)
            return cache

        target = SimpleNamespace(speculative_target=self.target, new_dspark_draft_cache=allocate)
        with self.assertRaisesRegex(ValueError, "positive plan context"):
            DSpark(target, self.draft, .3)
        plugin = DSpark(target, self.draft, .3, context_limit=16)
        inputs = [dict(input_ids=ids, max_new_tokens=12, stop_ids=[]) for ids in ([1, 17, 6], [3, 9, 22, 4])]
        with self.assertRaises(PlanInputMismatch):
            plugin.open("spec-generate", dict(inputs[1], max_new_tokens=13))
        self.assertFalse(allocated)
        control = DSpark(SimpleNamespace(speculative_target=self.target), self.draft, .3)

        def finish(runner, session):
            while "output" not in (reply := runner.step(session)):
                pass
            session.close()
            return reply["output"]

        expected = [finish(control, control.open("spec-generate", data)) for data in inputs]
        sessions = [plugin.open("spec-generate", data) for data in inputs]
        for _ in range(2):  # Prefill, then one verified proposal from each request.
            for session in sessions:
                self.assertNotIn("output", plugin.step(session))
        self.assertEqual([cache.capacity for cache in allocated], [15 + self.draft.block_size, 16 + self.draft.block_size])
        self.assertNotEqual(allocated[0].layers[0][0].data_ptr(), allocated[1].layers[0][0].data_ptr())
        for session, reference in zip(sessions, expected):
            result = finish(plugin, session)
            for key in ("token_ids", "verification_steps", "accepted_tokens"):
                self.assertEqual(result[key], reference[key])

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

    def test_last_linear_position_uses_the_target_prefix_without_proposals(self):
        from unittest.mock import Mock
        from transformers import DynamicCache

        verifier = SimpleNamespace(cache=DynamicCache(config=self.target.config), close=Mock())
        verifier.verify_prefix = Mock(return_value=(torch.tensor([[19]]), ()))
        target = SimpleNamespace(speculative_target=self.target, open_dspark_verifier=lambda *args: verifier)
        plugin = DSpark(target, self.draft, 0)
        plugin.propose = Mock(side_effect=AssertionError("unexpected draft"))
        plugin.new_draft_cache = Mock(side_effect=AssertionError("unexpected draft cache"))

        session = plugin.open("spec-generate", dict(input_ids=[1, 17, 6], max_new_tokens=2))
        from unittest.mock import patch
        with patch.object(self.target, "forward", wraps=self.target.forward) as prefill:
            self.assertEqual(plugin.step(session)["phase"], "prefill")
            self.assertFalse(prefill.call_args.kwargs["output_hidden_states"])
        result = plugin.step(session)["output"]
        session.close()
        current, width = verifier.verify_prefix.call_args.args
        self.assertEqual(current.tolist(), [[result["token_ids"][0]]])
        self.assertEqual(width, self.draft.block_size + 1)
        self.assertEqual(result["token_ids"][1:], [19])
        self.assertEqual((result["proposed_tokens"], result["accepted_tokens"]), (0, 0))
        self.assertEqual((result["verification_steps"], result["verification_tokens"]), (1, 1))
        verifier.close.assert_called_once()

    def test_tree_features_survive_graph_reuse_on_main_and_sibling_paths(self):
        for projected in (False, True):
            with self.subTest(projected=projected):
                self.check_tree_features(projected)

    def check_tree_features(self, projected):
        from unittest.mock import Mock

        choices = torch.tensor([[2, 3, 4, 5], [12, 13, 14, 15]])
        if projected:
            hidden = torch.zeros(1, 4, 8)
            def project(actual, anchor):
                self.assertIs(actual, hidden)
                return None, choices
            selector = SimpleNamespace(project_top_two=project)
        else:
            selector = SimpleNamespace(top_two=lambda logits, anchor: choices)
        target = SimpleNamespace(speculative_target=self.target, build_draft_selector=lambda _: selector)
        engine = DSpark(target, self.draft, 0, side_branches=True)
        taps = [torch.arange(9).reshape(1, 9, 1), torch.arange(10, 19).reshape(1, 9, 1)]
        seen = []
        anchors = []
        def scores(masks, positions, cache, features, start):
            seen.append(features.clone())
            anchors.append(masks[0, 0].item())
            return hidden if projected else (None, None)
        if projected:
            engine.draft_hidden = scores
        else:
            engine.draft_scores = scores
        predictions = [torch.tensor([p]) for p in (
            [2, 3, 9, 0, 0, 0, 0, 0, 0], [2, 13, 0, 0, 0, 0, 17, 0, 0], [31] * 9)]
        verifier = Mock(spec=["verify", "commit_tree"])
        verifier.verify.side_effect = [(p, taps) for p in predictions]
        result = dict(token_ids=[1], verification_steps=0, verification_tokens=0, proposed_tokens=0, accepted_tokens=0)
        rounds = engine.tree_rounds(verifier, result, torch.tensor([[1]]), torch.zeros(1, 4, dtype=torch.long),
                                    None, None, torch.zeros(1, 1, 2), 1, 8, set())
        expected = []
        for turn, path in enumerate(([0, 1, 2], [0, 1, 6])):
            next(rounds)
            self.assertEqual(verifier.commit_tree.call_args.args, (path,))
            expected.append(torch.cat(taps, -1)[:, path])
            predictions[turn].fill_(-1)  # Another request reuses the graph outputs.
            for tap in taps:
                tap.add_(100)
        self.assertEqual(next(rounds)["output"]["token_ids"], [1, 2, 3, 9, 2, 13, 17, 31])
        self.assertEqual(anchors, [1, 9, 17])
        for actual, reference in zip(seen[1:], expected, strict=True):
            torch.testing.assert_close(actual, reference)

    def test_tree_verifier_starts_after_prompt_features_and_projection_temporaries_are_released(self):
        import weakref
        from transformers import DynamicCache

        refs = {}
        def draft_hidden(masks, positions, cache, features, start):
            refs["features"] = weakref.ref(features)
            return torch.zeros(1, 4, 8)

        def project(hidden, anchor):
            refs["hidden"] = weakref.ref(hidden)
            logits = torch.zeros(1, 4, 128)
            refs["logits"] = weakref.ref(logits)
            return logits, torch.tensor([[2, 3, 4, 5], [12, 13, 14, 15]])

        def verify(nodes):
            for name, ref in refs.items():
                self.assertIsNone(ref(), name)
            return torch.full_like(nodes, 31), ()

        verifier = SimpleNamespace(cache=DynamicCache(config=self.target.config), verify=verify,
                                   close=lambda: None)
        base = SimpleNamespace(speculative_target=self.target,
                               build_draft_selector=lambda _: SimpleNamespace(project_top_two=project),
                               open_dspark_tree_verifier=lambda *args: verifier)
        plugin = DSpark(base, self.draft, 0, side_branches=True)
        plugin.draft_hidden = draft_hidden
        session = plugin.open("spec-generate", dict(input_ids=[1, 17, 6], max_new_tokens=2))
        self.assertEqual(plugin.step(session)["phase"], "prefill")
        self.assertEqual(plugin.step(session)["output"]["token_ids"][-1], 31)
        session.close()

    def test_final_anchor_needs_no_draft_features_from_the_previous_verification(self):
        from unittest.mock import Mock
        from transformers import DynamicCache

        choices = torch.tensor([[2, 3, 4, 5], [12, 13, 14, 15]])
        for tree in (False, True):
            with self.subTest(tree=tree):
                verifier = SimpleNamespace(cache=DynamicCache(config=self.target.config), close=Mock(),
                                           commit=Mock(), commit_tree=Mock(),
                                           verify_prefix=Mock(return_value=(torch.tensor([[19]]), ())),
                                           verify=lambda nodes: (torch.full_like(nodes, 31), ()))
                base = SimpleNamespace(speculative_target=self.target, open_dspark_verifier=lambda *args: verifier,
                                       open_dspark_tree_verifier=lambda *args: verifier,
                                       build_draft_selector=lambda _: SimpleNamespace(top_two=lambda *_: choices))
                plugin = DSpark(base, self.draft, 0, side_branches=tree)
                plugin.propose = lambda *_: (choices[:1], None)
                plugin.draft_scores = lambda *_: (None, None)
                session = plugin.open("spec-generate", dict(input_ids=[1, 17, 6], max_new_tokens=3))
                self.assertEqual(plugin.step(session)["phase"], "prefill")
                self.assertEqual(plugin.step(session)["work"], {"unit": "output_tokens", "count": 1})
                if tree:
                    verifier.commit_tree.assert_called_once_with([0])
                else:
                    verifier.commit.assert_called_once_with(1, self.draft.block_size + 1)
                result = plugin.step(session)["output"]
                self.assertEqual(result["token_ids"][1:], [31, 19])
                self.assertEqual(result["verification_steps"], 2)
                anchor, width = verifier.verify_prefix.call_args.args
                self.assertEqual(anchor.item(), 31)
                self.assertEqual(width, len(plugin.tree_parents) if tree else self.draft.block_size + 1)
                session.close()
                verifier.close.assert_called_once()

    def test_extended_queries_preserve_trained_prefix_and_greedy_target(self):
        from transformers import DynamicCache

        base = SimpleNamespace(speculative_target=self.target)
        old = DSpark(base, self.draft, 0)
        wide = DSpark(base, self.draft, 0, proposal_horizon=7)
        torch.manual_seed(471)
        features = torch.randn(1, 3, 64)
        positions = torch.arange(20)[None]
        masks = torch.full((1, 7), self.draft.mask_token_id)
        masks[:, 0] = 3
        with torch.inference_mode():
            caches = [DynamicCache(), DynamicCache()]
            hidden, _ = old.draft_scores(masks[:, :4], positions, caches[0], features, 3)
            extended, _ = wide.draft_scores(masks, positions, caches[1], features, 3)
            torch.testing.assert_close(extended[:, :4], hidden)
            self.assertEqual([cache.get_seq_length() for cache in caches], [3, 3])
            data = dict(input_ids=[1, 17, 6], max_new_tokens=15)
            outputs = []
            for plugin in (old, wide):
                session = plugin.open("spec-generate", data)
                while "output" not in (reply := plugin.step(session)):
                    pass
                outputs.append(reply["output"]["token_ids"])
                session.close()
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(self.draft.block_size, 4)

    def test_rejection_and_early_stop(self):
        result = self.compare(self.target, self.draft, 14, [])
        self.assertLess(result["accepted_tokens"], result["proposed_tokens"])
        stopped = self.compare(self.target, self.draft, 14, [result["token_ids"][1]])
        self.assertEqual(stopped["token_ids"], result["token_ids"][:2])

    def test_learned_draft_resumes_after_consecutive_history_rounds(self):
        from unittest.mock import patch
        from runtime.continuations import Continuations

        target = SimpleNamespace(speculative_target=self.target)
        baseline = DSpark(target, self.draft, .3)
        mixed = DSpark(target, self.draft, .3, lookup_width=12, lookup_ngram=3)
        payload = dict(input_ids=[1, 17, 6], max_new_tokens=24, stop_ids=[])

        def run(plugin):
            session = plugin.open("spec-generate", payload)
            try:
                while "output" not in (step := plugin.step(session)):
                    pass
                return step["output"]
            finally:
                session.close()

        expected = run(baseline)
        calls = []
        learned = mixed.propose

        def check_alignment(masks, positions, cache, features, start):
            gap = start - cache.get_seq_length()
            self.assertEqual(features.shape[1], gap)
            calls.append(gap)
            return learned(masks, positions, cache, features, start)

        mixed.propose = check_alignment
        copied = [0] * 8
        with patch.object(Continuations, "propose", side_effect=[copied, copied] + [[]] * 24):
            actual = run(mixed)
        self.assertEqual(actual["token_ids"], expected["token_ids"])
        self.assertEqual(actual["lookup_rounds"], 2)
        self.assertGreater(calls[0], len(payload["input_ids"]))
        self.assertLess(actual["lookup_accepted"], actual["lookup_proposed"])

    def test_extend_learned_prefix_without_advancing_history_or_draft(self):
        target = copy.deepcopy(self.target)
        draft = copy.deepcopy(self.draft)
        with torch.no_grad():
            for model in (target, draft):
                for parameter in model.parameters():
                    parameter.zero_()
        plugin = DSpark(SimpleNamespace(speculative_target=target), draft, 0, extension_width=12, lookup_ngram=3)
        session = plugin.open("spec-generate", dict(input_ids=[0] * 24, max_new_tokens=19, stop_ids=[]))
        try:
            while "output" not in (reply := plugin.step(session)):
                pass
        finally:
            session.close()
        output = reply["output"]
        self.assertEqual(output["token_ids"], [0] * 19)
        self.assertEqual(output["lookup_rounds"], 0)
        self.assertEqual(output["verification_steps"], 2)
        self.assertGreaterEqual(output["extension_accepted"], 8)
        self.assertEqual(output["extension_accepted"], output["extension_proposed"])

    def test_borrowed_graph_taps_and_predictions_survive_interleaved_requests(self):
        from transformers import DynamicCache

        target = self.target
        width = self.draft.block_size + 1
        shared_predictions = torch.empty((1, width), dtype=torch.long)
        shared_taps = [torch.empty((1, width, target.config.hidden_size)) for _ in range(2)]
        closed = []

        class Slot:
            def __init__(self, layers):
                self.cache = DynamicCache()
                self.layers = layers

            def verify(self, ids):
                self.start = self.cache.get_seq_length()
                if ids.shape[1] != width:
                    raise AssertionError(f"expected {width} verifier inputs, got {ids.shape[1]}")
                result = target(ids, past_key_values=self.cache, use_cache=True, output_hidden_states=True)
                shared_predictions.copy_(result.logits.argmax(-1))
                for dest, layer in zip(shared_taps, self.layers, strict=True):
                    dest.copy_(result.hidden_states[layer + 1])
                return shared_predictions, shared_taps

            def commit(self, consumed, block_width):
                self.cache.crop(self.start + consumed)

            def close(self):
                closed.append(self)

        p = DSpark(SimpleNamespace(speculative_target=target, open_dspark_verifier=lambda layers, w, n: Slot(layers)),
                   self.draft, .3)
        eager = DSpark(SimpleNamespace(speculative_target=target), self.draft, .3)
        payloads = [dict(input_ids=ids, max_new_tokens=11, measure_decode=True) for ids in ([1, 5], [6, 9, 4])]
        sessions = [p.open("spec-generate", row) for row in payloads]
        outputs = [None, None]
        while None in outputs:
            for i, session in enumerate(sessions):
                if outputs[i] is None:
                    outputs[i] = p.step(session).get("output")
        for session, row, result in zip(sessions, payloads, outputs, strict=True):
            session.close()
            ordinary = eager.open("spec-generate", row)
            while "output" not in (reply := eager.step(ordinary)):
                pass
            ordinary.close()
            self.assertEqual(result["token_ids"], reply["output"]["token_ids"])
            self.assertGreater(result["decode_started_ns"], 0)
        self.assertEqual(len(closed), 2)

    def test_chat_formatting_runs_after_verified_decoding(self):
        def prepare(task, payload):
            if task == "chat":
                return {"input_ids": [1, 17, 6], "max_new_tokens": 5}, lambda output: {"decoded": output}
        base = SimpleNamespace(speculative_target=self.target, prepare_speculative_request=prepare)
        decoder = DSpark(base, self.draft, .3, rounds_per_step=3)
        session = decoder.open("chat", {})
        while "output" not in (reply := decoder.step(session)):
            pass
        session.close()
        self.assertEqual(reply["output"]["decoded"]["token_ids"], self.compare(self.target, self.draft, 5, [])["token_ids"])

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
