"""External benchmark controller. The native program needs no Python environment."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

PANEL = Path(__file__).resolve().parents[2] / "evidence/dflash-decode/qwen3-4b/ar.jsonl.gz"


def external(model):
    import vllm
    llm = vllm.LLM(model=str(model), dtype="bfloat16", max_model_len=1024,
                    max_num_seqs=2, enable_prefix_caching=False,
                    gpu_memory_utilization=0.80, skip_tokenizer_init=True)
    params = {n: vllm.SamplingParams(temperature=0, max_tokens=n, ignore_eos=True,
                                    detokenize=False) for n in (1, 64)}

    def generate(ids, n):
        reply = llm.generate([{"prompt_token_ids": ids}], params[n], use_tqdm=False)
        return list(reply[0].outputs[0].token_ids)

    return generate, vllm.__version__, None


def native(args, root):
    # Include import, manifest hashing and device discovery in process startup.
    dest = root / "installed"
    subprocess.run([args.muxrt, "import", args.model, dest], check=True)
    catalog = root / "catalog.json"
    raw = subprocess.check_output([args.muxrt, "resolve", dest / "deploy.json"])
    catalog.write_bytes(raw)
    plan, = json.loads(raw)["plans"]
    process = subprocess.Popen([args.sdk, catalog, plan["id"], "--reuse"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def generate(ids, n):
        job = dict(id="sample", model=args.model.name, task="generate",
                   input=dict(input_ids=ids, max_new_tokens=n))
        print(json.dumps(job), file=process.stdin, flush=True)
        return json.loads(process.stdout.readline())["ok"]["token_ids"]

    return generate, plan["options"]["revision"], process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["native", "vllm"])
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--muxrt", default="target/release/muxrt")
    parser.add_argument("--sdk", default="target/release/examples/stream_input")
    parser.add_argument("--retokenize-from", type=Path,
                        help="source tokenizer.json when benchmarking another vocabulary")
    args = parser.parse_args()
    with gzip.open(PANEL, "rt") as f:
        samples = [(r["id"], r["input_ids"][0]) for r in map(json.loads, f) if r["repeat"] == 0]
    if args.retokenize_from:
        from tokenizers import Tokenizer
        source = Tokenizer.from_file(str(args.retokenize_from))
        target = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        samples = [(key, target.encode(source.decode(ids, skip_special_tokens=False),
                                       add_special_tokens=False).ids) for key, ids in samples]
    if len(samples) != 16 or any(not ids or len(ids) + 64 > 1024 for _, ids in samples):
        raise ValueError("invalid prompt panel")
    rows = []
    with TemporaryDirectory() as temp:
        start = perf_counter()
        generate, version, proc = (external(args.model) if args.engine == "vllm"
                                   else native(args, Path(temp)))
        try:
            def run(key, ids, count, repeat):
                before = perf_counter()
                tokens = generate(ids, count)
                elapsed = perf_counter() - before
                if len(tokens) != count:
                    raise RuntimeError(f"short completion for {key}")
                rows.append(dict(id=key, repeat=repeat, seconds=elapsed, tokens=tokens))

            # One complete desktop session with pre-existing files and no running worker.
            for key, ids in samples:
                run(key, ids, 64, -1)
            session = perf_counter() - start
            # Alternate the order of paired one-token probes and full responses.
            for rep in range(3):
                for i, (key, ids) in enumerate(samples):
                    for count in ((1, 64) if (rep+i) % 2 == 0 else (64, 1)):
                        run(key, ids, count, rep)
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait(timeout=30):
                    raise RuntimeError("native worker failed")
    result = dict(engine=args.engine, version=version, model=args.model.name, session=session, rows=rows)
    result["prompts"] = dict(samples)
    args.output.write_text(json.dumps(result) + "\n")
    print(args.engine, version, session)


if __name__ == "__main__":
    main()
