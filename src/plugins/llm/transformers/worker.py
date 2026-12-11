"""Greedy chat generation for a local Transformers decoder checkpoint.

`prepare_model.py` copies this file into a model package as `model.py`. The worker loads the
package's `checkpoint/` directory on one CUDA device and runs one session at a time: chunked
prefill, then one decode token per step.
"""

from types import SimpleNamespace

# Checkpoint `architectures` that have run end to end with this worker. Keep this a literal:
# the package tool reads it without importing torch.
ARCHITECTURES = (
    "LlamaForCausalLM",
    "Qwen3ForCausalLM",
    "Qwen3_5ForConditionalGeneration",
)
CHAT_FIELDS = {"messages", "tools", "max_tokens", "chat_template_kwargs", "temperature", "do_sample", "return_usage"}


class TextWorker:
    def __init__(self, context):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

        self.torch = torch
        path = context["root"] / "checkpoint"
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        unsupported = set(getattr(config, "architectures", None) or ()) - set(ARCHITECTURES)
        if unsupported:
            raise ValueError(f"unsupported architecture {sorted(unsupported)}")
        loader = (AutoModelForImageTextToText if type(config) in AutoModelForImageTextToText._model_mapping
                  else AutoModelForCausalLM)
        model = loader.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                       attn_implementation="eager")
        self.model = model.eval().to("cuda")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.context = context["plan"]["context"]
        self.chunk = context["plan"]["chunk"]
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.load_report = {"implementation": "transformers", "architectures": list(config.architectures)}

    def open(self, task, data):
        if task != "chat":
            raise ValueError("expected a chat request")
        if set(data) - CHAT_FIELDS or data.get("temperature", 0) != 0 or data.get("do_sample", False):
            raise ValueError("this chat worker supports greedy text generation")
        maximum = data.get("max_tokens", 32)
        encoded = self.tokenizer.apply_chat_template(
            data["messages"], tools=data.get("tools"), add_generation_prompt=True, tokenize=True,
            return_dict=True, **data.get("chat_template_kwargs", {}))
        ids = list(encoded["input_ids"])
        if not ids or type(maximum) is not int or maximum <= 0 or len(ids) + maximum > self.context:
            raise ValueError(f"prompt ({len(ids)} tokens) and max_tokens must fit context {self.context}")
        return self.state(ids, maximum, usage=data.get("return_usage", False))

    @staticmethod
    def state(ids, maximum, usage=False):
        return SimpleNamespace(prompt=ids, offset=0, cache=None, generated=[], maximum=maximum, usage=usage)

    def step(self, state):
        with self.torch.inference_mode():
            return self._step(state)

    def _step(self, state):
        prefill = state.offset < len(state.prompt)
        ids = state.prompt[state.offset:state.offset + self.chunk] if prefill else state.generated[-1:]
        result = self.model(input_ids=self.torch.tensor([ids], device="cuda"), past_key_values=state.cache,
                            use_cache=True, logits_to_keep=1)
        state.cache = result.past_key_values
        if prefill:
            state.offset += len(ids)
        report = dict(phase="prefill" if prefill else "decode", tokens=len(ids))
        if state.offset == len(state.prompt):
            token = int(result.logits[0, -1].argmax())
            state.generated.append(token)
            if token in self.eos or len(state.generated) == state.maximum:
                report["output"] = dict(token_ids=state.generated,
                                        text=self.tokenizer.decode(state.generated, skip_special_tokens=True))
                if state.usage:
                    report["output"].update(
                        usage=dict(input_tokens=len(state.prompt), output_tokens=len(state.generated)),
                        finish_reason="stop" if token in self.eos else "length")
        return report

    def fixed_warmup(self, plan):
        # Run the longest admitted sequence once so the reserved work memory covers it.
        if plan["max_sessions"] != 1:
            raise ValueError("this worker supports one live session")
        state = self.state([1] * (self.context - 1), 2)
        while state.offset < len(state.prompt):
            self.step(state)
        self.step(state)
        return {"context": self.context, "max_sessions": 1}


def build(context):
    return TextWorker(context)
