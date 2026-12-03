"""Greedy autoregressive assistance with an independent model and a shared vocabulary."""
from pathlib import Path

from runtime.linear_speculation import LinearDecoder


class DraftSession:
    def __init__(self, model):
        from transformers import DynamicCache
        from transformers.cache_utils import DynamicLayer
        self.model = model
        self.cache = DynamicCache(config=model.config.get_text_config())
        if not self.cache.layers or any(type(layer) is not DynamicLayer for layer in self.cache.layers):
            raise ValueError("the autoregressive assistant requires fully croppable dense KV state")
        self.committed = []
        self.cached_prefix = 0
        self.provisional = []

    def extend(self, tokens):
        # The final draft candidate has no KV until it is used as an input.
        for candidate, actual in zip(self.provisional, tokens):
            if candidate != actual:
                break
            self.cached_prefix += 1
        self.provisional = []
        self.committed.extend(tokens)

    def propose(self, width, stops):
        import torch
        if not width:
            return []
        # Verification can reject an arbitrary suffix of the draft KV.
        excess = self.cache.get_seq_length() - self.cached_prefix
        if excess > 0:
            self.cache.crop(-excess)
        inputs = torch.tensor([self.committed[self.cached_prefix:]], device=self.model.device)
        self.cached_prefix = len(self.committed)
        candidates = []
        for _ in range(width):
            logits = self.model(inputs, past_key_values=self.cache, use_cache=True, logits_to_keep=1).logits
            inputs = logits[:, -1:].argmax(-1)
            candidates.append(inputs)
            if stops and int(inputs[0, 0]) in stops:
                break
        ids = torch.cat(candidates, dim=1)[0].tolist()
        self.provisional = ids[:-1]
        return ids


class AssistedDecoder(LinearDecoder):
    def __init__(self, target, assistant, options):
        self.assistant = assistant
        super().__init__(target, options, getattr(target, "open_speculative_verifier", None),
                         getattr(target, "prepare_speculative_request", None))

    def new_proposer(self):
        return DraftSession(self.assistant)

    def probe(self, config):
        state = self.open("spec-generate", dict(input_ids=config["input_ids"], max_new_tokens=self.width + 2))
        try:
            while "output" not in self.step(state):
                pass
            if not state.proposed:
                raise ValueError("the assistant failed to propose a token")
            return dict(ready=True, proposed_tokens=state.proposed)
        finally:
            state.close()


def bind(target, context, options):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = target.speculative_target
    draft = Path(context["root"]) / options["draft"]
    tokenizer = AutoTokenizer.from_pretrained(draft, local_files_only=True)
    if tokenizer.get_vocab() != target.speculative_tokenizer.get_vocab():
        raise ValueError("the target and assistant require the same token-to-ID mapping")
    assistant = AutoModelForCausalLM.from_pretrained(
        draft, dtype=model.dtype, attn_implementation="sdpa", local_files_only=True
    ).to(model.device).eval()
    if assistant.config.get_text_config().vocab_size != model.config.get_text_config().vocab_size:
        raise ValueError("incompatible target and assistant output vocabulary sizes")
    return AssistedDecoder(target, assistant, options)
