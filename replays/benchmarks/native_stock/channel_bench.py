"""Single outstanding request, same input IDs and identical checkpoint for both engines."""
import argparse
from hashlib import sha256, file_digest
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from dual import fixture
from paired import Monitor


def run(args, temp):
    model = args.model
    panel = json.loads(args.panel.read_bytes())
    files = {}
    for path in sorted(model.iterdir()):
        if path.name.endswith((".json", ".safetensors")):
            with path.open("rb") as f:
                files[path.name] = file_digest(f, "sha256").hexdigest()
    if panel["tokenizer"] != files["tokenizer.json"]:
        raise ValueError("tokenizer mismatch")
    extra = []
    for path in args.extra_panel:
        data = path.read_bytes()
        questions = json.loads(data)
        if questions["tokenizer"] != panel["tokenizer"] or questions["data"] != panel["data"]:
            raise ValueError("inconsistent tokenizer or dataset")
        extra.append((sha256(data).hexdigest(), questions["rows"]))
    if args.engine == "vllm":
        command = [args.executable, Path(__file__).with_name("dual_worker.py"), "chat", model, args.vllm_dtype, str(args.vllm_kv_mib)]
        if args.vllm_block_size:
            command.append(str(args.vllm_block_size))
            if args.vllm_bf16_reduction:
                command.append(args.vllm_bf16_reduction)
    else:
        deploy = temp/"installed"
        subprocess.run([args.executable, "import", model, deploy], check=True, stdout=subprocess.DEVNULL)
        command = [args.executable, "run", deploy/"deploy.json"]
    monitor = Monitor()
    result = dict(engine=args.engine, files=files, panel=sha256(args.panel.read_bytes()).hexdigest(),
                  samples=[], quality=[], model=model.name)
    if args.engine == "native":
        result["version"] = subprocess.check_output([args.executable, "--version"], text=True).strip()
        result["worker"] = sha256((deploy/"package/worker").read_bytes()).hexdigest()
    with subprocess.Popen(command, start_new_session=True, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def call(ids, length):
            job = dict(id="sample", model=model.name, task="generate",
                       input=dict(input_ids=ids, max_new_tokens=length))
            start = perf_counter()
            print(json.dumps(job), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            elapsed = perf_counter()-start
            if args.engine == "vllm":
                result["version"] = reply["versions"]
            tokens = reply["ok"]["token_ids"]
            if len(tokens) != length:
                raise ValueError("incomplete generation")
            return tokens, elapsed

        prompts = fixture("native")
        warm, _ = call(prompts[0][1], 64)
        if args.split:
            result["first"] = []
            for key, ids, _ in prompts:
                tokens, elapsed = call(ids, 1)
                result["first"].append(dict(id=key, token=tokens[0], seconds=elapsed))
        if args.paired:
            result["paired_first"] = []
            call(prompts[0][1], 1)
        for trial in range(args.repeats):
            rows = []
            first = []
            for i, (key, ids, _) in enumerate(prompts):
                if args.paired and (i+trial)%2 == 0:
                    one, latency = call(ids, 1)
                tokens, elapsed = call(ids, 64)
                if args.paired:
                    if (i+trial)%2:
                        one, latency = call(ids, 1)
                    if one != tokens[:1]:
                        raise ValueError("inconsistent first token between lengths")
                    first.append(dict(id=key, token=one[0], seconds=latency))
                if (not rows and tokens != warm) or (trial and tokens != result["samples"][0][len(rows)]["tokens"]):
                    raise ValueError("unstable output")
                rows.append(dict(id=key, tokens=tokens, seconds=elapsed, resident_mib=monitor.sample(proc.pid)/2**20))
            print(args.engine, trial, 1024/sum(r["seconds"] for r in rows), flush=True)
            result["samples"].append(rows)
            if args.paired:
                result["paired_first"].append(first)
        def evaluate(items):
            predictions = []
            for item in items:
                length = 64 if args.sequence else 1
                if len(item["tokens"])+length > 1024:
                    raise ValueError("quality prompt exceeds context")
                tokens, elapsed = call(item["tokens"], length)
                prediction = {"tokens": tokens} if args.sequence else {"token": tokens[0]}
                predictions.append(dict(id=item["id"], **prediction, seconds=elapsed))
            return predictions

        if not args.paired:
            result["quality"] = evaluate(panel["rows"])
        if extra:
            result["extra"] = [dict(panel=digest, quality=evaluate(items)) for digest,items in extra]
        proc.stdin.close()
        if proc.wait(timeout=120):
            raise RuntimeError("worker failed")
    args.out.write_text(json.dumps(result)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["native", "vllm"])
    for key in ("executable", "model", "panel", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    modes = parser.add_mutually_exclusive_group()
    parser.add_argument("--extra-panel", type=Path, action="append", default=[],
                       help="evaluate an additional panel on the same worker, repeatable")
    modes.add_argument("--sequence", action="store_true",
                       help="record 64 generated tokens per question for sequence scoring")
    modes.add_argument("--split", action="store_true")
    modes.add_argument("--paired", action="store_true",
                       help="time paired one- and 64-token requests in alternating order, skip quality")
    parser.add_argument("--vllm-dtype", choices=["bfloat16","float16"])
    parser.add_argument("--vllm-kv-mib", type=int, help="explicit KV cache size in MiB (default 288)")
    parser.add_argument("--vllm-block-size", type=int, help="explicit KV page width in tokens")
    from vllm_runtime import reduction_argument, check_reduction
    reduction_argument(parser)
    args = parser.parse_args()
    check_reduction(parser,args)
    if args.vllm_block_size is not None and (args.engine!="vllm" or args.vllm_block_size<=0):
        parser.error("--vllm-block-size requires vllm and a positive token count")
    if args.vllm_kv_mib is not None and (args.engine != "vllm" or args.vllm_kv_mib <= 0):
        parser.error("--vllm-kv-mib requires vllm and a positive number of MiB")
    args.vllm_kv_mib = args.vllm_kv_mib or 288
    if args.paired and args.extra_panel:
        parser.error("--extra-panel cannot be used with --paired")
    if args.vllm_dtype and args.engine != "vllm":
        parser.error("--vllm-dtype requires the vllm engine")
    args.vllm_dtype = args.vllm_dtype or "bfloat16"
    with TemporaryDirectory() as d:
        run(args, Path(d))
