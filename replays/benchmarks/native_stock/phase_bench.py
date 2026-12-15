"""Measure first-token and subsequent-token intervals within each generation."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def external(model, dtype, kv_mib):
    pipe = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    import vllm
    from vllm.sampling_params import RequestOutputKind
    llm = vllm.LLM(model=str(model), dtype=dtype, max_model_len=1024,
                   max_num_seqs=2, enable_prefix_caching=False,
                   kv_cache_memory_bytes=kv_mib * 2**20, skip_tokenizer_init=True)
    params = vllm.SamplingParams(temperature=0, max_tokens=64, ignore_eos=True,
                                 detokenize=False, output_kind=RequestOutputKind.DELTA)
    for line in sys.stdin:
        job = json.loads(line)
        ids = job["input"]["input_ids"]
        tokens, times = [], []
        start = perf_counter_ns()
        llm.llm_engine.add_request(job["id"], {"prompt_token_ids": ids}, params)
        while llm.llm_engine.has_unfinished_requests():
            for output in llm.llm_engine.step():
                end = perf_counter_ns()
                delta = output.outputs[0].token_ids
                if not delta:
                    continue
                if len(delta) != 1:
                    raise ValueError("expected individual token events")
                tokens.extend(delta)
                times.append((end-start)/1000)
        print(json.dumps(dict(version=vllm.__version__, tokens=tokens, us=times)), file=pipe, flush=True)


def run(args, temp):
    from dual import fixture
    from paired import Monitor
    files = {}
    for path in sorted(args.model.iterdir()):
        if path.name.endswith((".json", ".safetensors")):
            with path.open("rb") as stream:
                files[path.name] = file_digest(stream, "sha256").hexdigest()
    result = dict(engine=args.engine, files=files, trials=[])
    if args.engine == "vllm":
        result["dtype"] = args.vllm_dtype
        result["kv_mib"] = args.vllm_kv_mib
        command = [args.executable, __file__, "external", args.model, args.vllm_dtype, str(args.vllm_kv_mib)]
    else:
        deploy = temp/"installed"
        subprocess.run([args.executable, "import", args.model, deploy], check=True, stdout=subprocess.DEVNULL)
        command = [args.executable, "run", deploy/"deploy.json"]
        result["version"] = subprocess.check_output([args.executable, "--version"], text=True).strip()
        with (deploy/"package/worker").open("rb") as stream:
            result["worker"] = file_digest(stream, "sha256").hexdigest()
    monitor = Monitor()
    prompts = fixture("native")
    with subprocess.Popen(command, start_new_session=True, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def call(index, prompt):
            key, ids, _ = prompt
            job = dict(id=str(index), model=args.model.name, task="generate", trace=True,
                       input=dict(input_ids=ids, max_new_tokens=64))
            start = perf_counter_ns()
            print(json.dumps(job), file=proc.stdin, flush=True)
            raw = proc.stdout.readline()
            wall = (perf_counter_ns()-start)/1000
            reply = json.loads(raw)
            if args.engine == "vllm":
                tokens, times = reply["tokens"], reply["us"]
                result["version"] = reply["version"]
            else:
                tokens = reply["ok"]["token_ids"]
                trace = reply["trace"]
                if [step["phase"] for step in trace[-63:]] != ["decode"]*63:
                    raise ValueError("expected 63 decode steps")
                times = [s["finish_us"]-reply["request_accepted_us"] for s in trace[-64:]]
            if len(times) != 64 or len(tokens) != 64 or not 0 < times[0] < times[-1] <= wall:
                raise ValueError("invalid generation timeline")
            return dict(id=key, inputs=len(ids), tokens=tokens, us=times, wall_us=wall,
                        resident_mib=monitor.sample(proc.pid)/2**20)

        warm = call(0, prompts[0])
        if args.engine == "native" and "MUXRT_CPU_PLACEMENT" in os.environ:
            result["placement"] = dict(mode=os.environ["MUXRT_CPU_PLACEMENT"],
                                       launcher=sorted(os.sched_getaffinity(0)),
                                       service=sorted(os.sched_getaffinity(proc.pid)))
        for trial in range(args.repeats):
            rows = [call(1+trial*len(prompts)+i, p) for i, p in enumerate(prompts)]
            if rows[0]["tokens"] != warm["tokens"]:
                raise ValueError("warmup mismatch")
            result["trials"].append(rows)
            print(args.engine, trial, "first ms", sum(r["us"][0] for r in rows)/16000,
                  "decode tok/s", 1008e6/sum(r["us"][-1]-r["us"][0] for r in rows), flush=True)
        proc.stdin.close()
        if proc.wait(timeout=120):
            raise RuntimeError("worker failed")
    args.out.write_text(json.dumps(result)+"\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["external"]:
        external(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("engine", choices=["native", "vllm"])
        for key in ("executable", "model", "out"):
            parser.add_argument(key, type=Path)
        parser.add_argument("--repeats", type=int, default=3)
        parser.add_argument("--vllm-dtype", choices=["bfloat16","float16"])
        parser.add_argument("--vllm-kv-mib", type=int, help="explicit KV cache size in MiB (default 288)")
        args = parser.parse_args()
        if args.vllm_kv_mib is not None and (args.engine != "vllm" or args.vllm_kv_mib <= 0):
            parser.error("--vllm-kv-mib requires vllm and a positive number of MiB")
        args.vllm_kv_mib = args.vllm_kv_mib or 288
        if args.vllm_dtype and args.engine != "vllm":
            parser.error("--vllm-dtype requires the vllm engine")
        args.vllm_dtype = args.vllm_dtype or "bfloat16"
        with TemporaryDirectory() as d:
            run(args, Path(d))
