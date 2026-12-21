"""Qwen3-0.6B, 256-token prefill and fixed-length 128-token greedy output."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata
from tempfile import TemporaryDirectory

from paired import measure, native_session, request, run_pair_series

QUESTIONS = (
    ("What is the capital of France? Answer with only the city name.", "paris"),
    ("What is the capital of Japan? Answer with only the city name.", "tokyo"),
    ("What is 2 + 3? Reply with the number only.", "5"),
    ("What is 9 - 4? Reply with the number only.", "5"),
    ("Which planet is known as the Red Planet? Reply with the name only.", "mars"),
)
FACTS = (
    ("What is the capital of Italy? Answer with only the city name.", "rome"),
    ("What is the capital of Germany? Answer with only the city name.", "berlin"),
    ("Which planet is the largest in our solar system? Answer with only its name.", "jupiter"),
    ("What is the chemical symbol for gold? Answer with only the symbol.", "au"),
    ("What is the chemical symbol for oxygen? Answer with only the symbol.", "o"),
)
PREFIX = "Count how many times the following word appears in the list:"
SUFFIX = "\nExplain how you counted and how you would verify the result step by step."


def normalize(answer):
    # Preserve Unicode digits such as the subscript in O₂.
    text = unicodedata.normalize("NFKC", answer).casefold()
    return " ".join(re.findall(r"[^\W_]+", text))


def setup(binary, model):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    profile = json.loads((binary.resolve().parents[1]/"plugins/qk-norm/plugin.json").read_text())

    def render(prompt):
        return profile["prefix"] + prompt + profile["suffix"]

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    stops = [tokenizer.token_to_id(t) for t in profile["stops"]]
    text = render(PREFIX + " apple"*(257-len(encode(render(PREFIX+" apple"+SUFFIX)))) + SUFFIX)
    if len(encode(text))!=256:
        raise ValueError("expected a 256-token prompt")
    return tokenizer, encode, render, stops, text


def run(engine, binary, model, dest, questions, reason_math=False):
    limit = 896 if reason_math else 16
    tok, encode, render, stops, text = setup(binary, model)
    with TemporaryDirectory() as d:
        worker = None
        if engine == "native":
            worker = native_session(binary, model, Path(d), reuse_cache=True)

            def generate(prompt, quality=False):
                payload = dict(input_ids=encode(prompt), max_new_tokens=limit if quality else 128,
                               stop_ids=stops if quality else [])
                ids = request(worker, model, "generate", payload)["token_ids"]
                return ids, tok.decode(ids, skip_special_tokens=True)
        else:
            import vllm
            llm = vllm.LLM(model=str(model), dtype="bfloat16", max_model_len=1024,
                           max_num_seqs=1, enable_prefix_caching=False,
                           gpu_memory_utilization=.80, skip_tokenizer_init=True)
            params = {flag: vllm.SamplingParams(temperature=0, max_tokens=limit if flag else 128,
                                                stop_token_ids=stops if flag else [],
                                                ignore_eos=not flag, detokenize=False)
                      for flag in (True,False)}

            def generate(prompt, quality=False):
                response = llm.generate([{"prompt_token_ids": encode(prompt)}],
                                        params[quality], use_tqdm=False)
                ids = list(response[0].outputs[0].token_ids)
                return ids, tok.decode(ids, skip_special_tokens=True)
        try:
            row, (ids, reply) = measure(lambda: generate(text))
            if len(ids)!=128:
                raise ValueError("expected 128 generated tokens")
            quality = []
            for question, expected in questions:
                expression = re.fullmatch(r"What is ([0-9 +\-]+)\? Reply with the number only.", question)
                thinking = reason_math and expression is not None
                prefill = expression[1] + " =" if expression and not thinking else ""
                prompt = render(question)
                if thinking:
                    prompt = prompt.removesuffix("<think>\n\n</think>\n\n")
                generated, answer = generate(prompt + prefill, True)
                if thinking:
                    # Grade only the final answer. An unclosed reasoning block fails.
                    answer = answer.partition("</think>")[2].strip()
                normalized = normalize(answer)
                quality.append(dict(question=question, thinking=thinking, assistant_prefix=prefill, answer=answer, expected=expected,
                                    generated_tokens=len(generated), match=normalized==expected))
            row.update(units=128, ids=ids, reply=reply, quality=quality)
            dest.write_text(json.dumps(row))
        finally:
            if worker:
                worker.stdin.close()
                worker.wait(timeout=30)
                worker.private_catalog.unlink()
                if worker.returncode:
                    raise RuntimeError("native worker failed")


if __name__ == "__main__":
    binary, model, out = map(Path,sys.argv[1:4])
    args = sys.argv[4:]
    facts = args[:1] == ["--facts"]
    thinking = args[:1] == ["--reason-math"]
    if facts or thinking:
        args = args[1:]
    if args:
        engine, dest = args
        run(engine, binary, model, Path(dest), FACTS if facts else QUESTIONS, thinking)
    else:
        from importlib.metadata import version
        import hashlib
        plugin = binary.resolve().parents[1]/"plugins"
        recipe = json.loads((plugin/"default.json").read_text())
        for name, expected in recipe["files"].items():
            with (model/name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest()!=expected:
                    raise ValueError(f"model file differs: {name}")
        text = setup(binary, model)[-1]
        run_pair_series("vllm", out, lambda e,path:[sys.executable,*sys.argv,e,path],
                        dict(model=model.name, quality_panel="facts" if facts else "reason-math" if thinking else "original", precision="BF16", vllm=version("vllm"), torch=version("torch"),
                             revision=recipe["sources"]["default"], files=recipe["files"], prompt=text, tokens=256,
                             prompt_sha256=sha256(text.encode()).hexdigest(),
                             binary_sha256=sha256(binary.read_bytes()).hexdigest(),
                             sdk_sha256=sha256(binary.read_bytes()).hexdigest(), sdk_entry="stream",
                             plugin_sha256=sha256((plugin/"qk-norm/worker").read_bytes()).hexdigest()))
        for file in out.glob("[1-5]-*.json"):
            if not all(item["match"] for item in json.loads(file.read_text())["quality"]):
                raise SystemExit(f"quality failed: {file}")
