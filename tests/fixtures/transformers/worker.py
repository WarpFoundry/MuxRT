"""Chat generation for a local Transformers decoder checkpoint.

`prepare_model.py` copies this file into a model package as `model.py`. The worker loads the
package's `checkpoint/` directory on one CUDA device and runs one session at a time: chunked
prefill, then one decode token per step.

Decoding is greedy unless the request sets "temperature" above 0. "top_k", "top_p" and "seed"
then follow muxrt/sampling.hpp exactly, so a native worker given the same logits and seed draws
the same tokens. "stop" lists strings that end generation; the text is cut before the first one.
"""

from itertools import accumulate
import math
import secrets
from types import SimpleNamespace

# Checkpoint `architectures` that have run end to end with this worker. Keep this a literal:
# the package tool reads it without importing torch.
ARCHITECTURES = (
    "LlamaForCausalLM",
    "Qwen3ForCausalLM",
    "Qwen3_5ForConditionalGeneration",
)
CHAT_FIELDS = {"messages", "tools", "max_tokens", "chat_template_kwargs", "return_usage",
               "temperature", "top_k", "top_p", "seed", "stop"}
MASK = (1 << 64) - 1


def number(value):
    return type(value) in (int, float)


class Sampler:
    """The draw muxrt/sampling.hpp defines, over one logits row."""

    def __init__(self, temperature=0, top_k=0, top_p=1, seed=0):
        if not number(temperature) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite number >= 0")
        if type(top_k) is not int or not 0 <= top_k <= 2**31 - 1:
            raise ValueError("top_k must be >= 0")
        if not number(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if type(seed) is not int or not 0 <= seed <= MASK:
            raise ValueError("seed must be an unsigned 64-bit integer")
        self.temperature, self.top_k, self.top_p, self.state = float(temperature), top_k, float(top_p), seed

    @classmethod
    def request(cls, data):
        return cls(data.get("temperature", 0), data.get("top_k", 0), data.get("top_p", 1),
                   data["seed"] if "seed" in data else secrets.randbits(64))

    def next(self):
        self.state = z = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def pick(self, logits):
        """Return the next token for a 1-D float logits tensor."""
        if self.temperature == 0:
            return int(logits.argmax())  # the first maximal index
        row = logits.float().cpu()
        top, n = float(row.max()), row.numel()
        # Python's sum() compensates; accumulate() adds in order like the C++ loop.
        weigh = lambda values: [math.exp((v - top) / self.temperature) for v in values]
        if self.top_k or self.top_p < 1:
            if self.top_k and self.top_k < n:
                floor = float(row.topk(self.top_k).values[-1])
                index = (row >= floor).nonzero().flatten().tolist()
                ranked = sorted(zip(row[index].tolist(), index), key=lambda p: (-p[0], p[1]))[:self.top_k]
                total = list(accumulate(weigh(v for v, _ in sorted(ranked, key=lambda p: p[1]))))[-1]
                values, order = [v for v, _ in ranked], [i for _, i in ranked]
            else:
                values, order = (t.tolist() for t in row.sort(descending=True, stable=True))
                total = list(accumulate(weigh(row.tolist())))[-1]
            weights = weigh(values)
            running = list(accumulate(weights))
            if self.top_p < 1:
                target = self.top_p * total
                cut = next((i + 1 for i, run in enumerate(running) if run >= target), len(running))
                order, weights, running = order[:cut], weights[:cut], running[:cut]
        else:
            order = range(n)
            running = list(accumulate(weigh(row.tolist())))
        u = float(self.next() >> 11) * 2.0 ** -53 * running[-1]
        return next((order[i] for i, run in enumerate(running) if run > u), order[-1])


GREEDY = Sampler()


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
        unknown = set(data) - CHAT_FIELDS
        if unknown:
            raise ValueError("unsupported chat fields: " + ", ".join(sorted(unknown)))
        stop = data.get("stop", [])
        if type(stop) is not list or not all(isinstance(s, str) and s for s in stop):
            raise ValueError("stop must be a list of nonempty strings")
        sampler = Sampler.request(data)
        maximum = data.get("max_tokens", 32)
        encoded = self.tokenizer.apply_chat_template(
            data["messages"], tools=data.get("tools"), add_generation_prompt=True, tokenize=True,
            return_dict=True, **data.get("chat_template_kwargs", {}))
        ids = list(encoded["input_ids"])
        if not ids or type(maximum) is not int or maximum <= 0 or len(ids) + maximum > self.context:
            raise ValueError(f"prompt ({len(ids)} tokens) and max_tokens must fit context {self.context}")
        return self.state(ids, maximum, usage=data.get("return_usage", False), sampler=sampler, stop=stop)

    @staticmethod
    def state(ids, maximum, usage=False, sampler=GREEDY, stop=()):
        return SimpleNamespace(prompt=ids, offset=0, cache=None, generated=[], maximum=maximum, usage=usage,
                               sampler=sampler, stop=stop)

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
            token = state.sampler.pick(result.logits[0, -1])
            state.generated.append(token)
            done = token in self.eos or len(state.generated) == state.maximum
            text = self.tokenizer.decode(state.generated, skip_special_tokens=True) if done or state.stop else ""
            # Earlier steps found no stop string, so the earliest match is the new one.
            found = min(((text.find(s), s) for s in state.stop if s in text), default=None)
            if found or done:
                report["output"] = output = dict(token_ids=state.generated, text=text)
                if found:
                    output.update(text=text[:found[0]], stop_sequence=found[1])
                if state.usage:
                    output.update(usage=dict(input_tokens=len(state.prompt), output_tokens=len(state.generated)),
                                  finish_reason="stop" if found or token in self.eos else "length")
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
