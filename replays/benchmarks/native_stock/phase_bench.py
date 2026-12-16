"""Measure first-token and subsequent-token intervals within each generation."""
import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def gpu_fingerprint(row):
    uuid, name, driver = row.split(", ",2)
    return dict(device_sha256=sha256(uuid.encode()).hexdigest(),name=name,driver=driver)


def file_digest_ids(prompts):
    return sha256(json.dumps([(key,ids) for key,ids,_ in prompts],
                             separators=(",",":")).encode()).hexdigest()


def external(model, dtype, kv_mib, audit=False, block_size=None, reduction=None):
    pipe = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    if "--pairs" in sys.argv:
        # Keep the scheduler idle until both requests have been submitted.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import vllm
    from vllm.sampling_params import RequestOutputKind
    from vllm_runtime import engine_options
    options = engine_options(block_size, reduction)
    llm = vllm.LLM(model=str(model), dtype=dtype, max_model_len=1024, **options,
                   max_num_seqs=2, enable_prefix_caching=False,
                   kv_cache_memory_bytes=kv_mib * 2**20, skip_tokenizer_init=True)
    length = 1 if "--first-token" in sys.argv else 64
    params = vllm.SamplingParams(temperature=0, max_tokens=length, ignore_eos=True,
                                 detokenize=False, output_kind=RequestOutputKind.DELTA)
    if audit:
        from vllm_runtime import runtime_settings
        runtime = runtime_settings(llm, params, reduction)
        print(json.dumps(runtime), file=pipe, flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        if isinstance(job, list):
            from pair_events import external_pair
            packet = external_pair(llm, params, job)
            packet["version"] = vllm.__version__
            print(json.dumps(packet), file=pipe, flush=True)
            continue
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
        if args.audit_config:
            # A worker binary can select different layouts from the same weights.
            package = deploy/"package"
            result["plugin_sha256"] = sha256((package/"plugin.json").read_bytes()).hexdigest()
            target = json.loads((package/"muxrt_model.json").read_bytes())["targets"]["cuda"]
            if isinstance(target, list) or target.get("worker_options", {}).get("muxrt_resident_layouts"):
                # Freeze the measured plan so a second discovery cannot change
                # layouts between recording the reservation and activating it.
                raw = subprocess.check_output([args.executable, "resolve", deploy/"deploy.json"])
                plan, = json.loads(raw)["plans"]
                device, = plan["compute"]
                result["device_resident_mib"] = plan["resident_mib"][device]
                result["resident_layout"] = plan["options"].get("muxrt_resident_layout")
                snapshot = deploy/"measured.json"
                snapshot.write_bytes(raw)
                command = [args.executable, "run", snapshot]
                if "profile" in plan:
                    result["profile"] = plan["profile"]
            else:
                result["device_resident_mib"] = target["resident_mib"]["$device"]
    if args.pairs and args.engine == "vllm":
        result["multiprocessing"] = False
        command.append("--pairs")
        if args.first_token:
            command.append("--first-token")
    if args.vllm_block_size:
        command.extend(["--block-size",str(args.vllm_block_size)])
    if args.vllm_bf16_reduction:
        command.extend(["--reduction",args.vllm_bf16_reduction])
    if args.audit_config:
        result["gpu"] = subprocess.check_output(
            ["nvidia-smi","--query-gpu=uuid,name,driver_version","--format=csv,noheader"],
            text=True).strip().splitlines()
        if len(result["gpu"])!=1:
            raise ValueError("single-GPU audit requires one visible device")
        result["gpu"] = [gpu_fingerprint(result["gpu"][0])]
        if args.engine == "vllm":
            command.append("--audit-config")
    monitor = Monitor()
    if args.pair_panel or args.single_panel:
        result["output_length"] = 1 if args.first_token else 64
        raw = (args.pair_panel or args.single_panel).read_bytes()
        panel = json.loads(raw)
        if panel["tokenizer"] != files["tokenizer.json"]:
            raise ValueError("tokenizer mismatch")
        prompts = [(item["id"],item["tokens"],None) for item in panel["rows"]]
        if (not prompts or (args.pairs and len(prompts)%2)
                or any(not 0<len(ids)<=1024-result["output_length"] for _,ids,_ in prompts)
                or len({key for key,_,_ in prompts}) != len(prompts)):
            raise ValueError("expected unique prompts within the 1024-token context and complete pairs when paired")
        if args.single_panel:
            if len(prompts) != 16:
                raise ValueError("single-session timing expects 16 prompts")
            result["concurrency"] = 1
        result["panel"] = sha256(raw).hexdigest()
    else:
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

        if args.audit_config:
            if args.engine == "vllm":
                result["runtime"] = json.loads(proc.stdout.readline())
            result["input_sha256"] = file_digest_ids(prompts)
        if args.pairs:
            from pair_events import run_pairs
            result["concurrency"] = 2
            run_pairs(proc, args, prompts, result)
        else:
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
        block = int(sys.argv[sys.argv.index("--block-size")+1]) if "--block-size" in sys.argv else None
        reduction = sys.argv[sys.argv.index("--reduction")+1] if "--reduction" in sys.argv else None
        external(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), "--audit-config" in sys.argv[5:], block, reduction)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("engine", choices=["native", "vllm"])
        for key in ("executable", "model", "out"):
            parser.add_argument(key, type=Path)
        parser.add_argument("--pairs", action="store_true", help="submit consecutive prompts in pairs")
        parser.add_argument("--first-token", action="store_true", help="record only the first token of each panel item")
        parser.add_argument("--single-panel", type=Path,
                            help="replay a 16-prompt timing panel one request at a time")
        parser.add_argument("--pair-panel", type=Path,
                            help="submit a tokenized sequence panel in pairs instead of the timing fixture")
        parser.add_argument("--repeats", type=int, default=3)
        parser.add_argument("--vllm-dtype", choices=["bfloat16","float16"])
        parser.add_argument("--vllm-kv-mib", type=int, help="explicit KV cache size in MiB (default 288)")
        parser.add_argument("--audit-config", action="store_true",
                            help="record GPU, token inputs and resolved vLLM settings")
        parser.add_argument("--vllm-block-size",type=int, help="KV page width in tokens")
        from vllm_runtime import reduction_argument, check_reduction
        reduction_argument(parser)
        args = parser.parse_args()
        check_reduction(parser,args)
        if args.single_panel and (args.pairs or args.pair_panel or not args.audit_config):
            parser.error("--single-panel requires --audit-config and single-session execution")
        if args.first_token and not args.pair_panel:
            parser.error("--first-token requires --pair-panel")
        if args.pair_panel and not (args.pairs and args.audit_config):
            parser.error("--pair-panel requires --pairs and --audit-config")
        if args.vllm_bf16_reduction and not args.audit_config:
            parser.error("use --audit-config to record the reduction profile")
        if args.vllm_block_size is not None and (args.engine!="vllm" or args.vllm_block_size<=0):
            parser.error("--vllm-block-size requires vllm and a positive token count")
        if args.vllm_kv_mib is not None and (args.engine != "vllm" or args.vllm_kv_mib <= 0):
            parser.error("--vllm-kv-mib requires vllm and a positive number of MiB")
        args.vllm_kv_mib = args.vllm_kv_mib or 288
        if args.vllm_dtype and args.engine != "vllm":
            parser.error("--vllm-dtype requires the vllm engine")
        args.vllm_dtype = args.vllm_dtype or "bfloat16"
        with TemporaryDirectory() as d:
            run(args, Path(d))
