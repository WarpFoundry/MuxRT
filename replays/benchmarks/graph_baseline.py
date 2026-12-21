"""Single-stream GPU comparison at the first-ID and final-ID client boundaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter_ns

from builders.graph.wire import channel, receive
from builders.graph.batch import plan_digest, stream_binding
from builders.graph.device import CudaDevice
from .native_stock.paired import Monitor

LENGTHS = (16, 128, 512)
NEW = 16
CAPACITY = max(LENGTHS)+NEW


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def environment(host, source):
    device = CudaDevice(host)
    queue = hashlib.sha256(device.queue.encode()).hexdigest()
    if Monitor().identity()["device_sha256"] != queue:
        raise ValueError("NVML and host selected different devices")
    identity = digest(host)
    return dict(hardware=device.hardware, device_sha256=queue, host_sha256=identity, sdk_sha256=identity,
                tokenizer_sha256=digest(source/"tokenizer.json"))


def checkpoint_digest(source):
    """Recompute the local weight identity independently of the optimizer."""
    index = source/"model.safetensors.index.json"
    single = source/"model.safetensors"
    if not index.exists():
        return digest(single)
    if single.exists():
        raise ValueError("ambiguous single and sharded checkpoint")
    raw = index.read_bytes()
    mapping = json.loads(raw)["weight_map"]
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("expected nonempty checkpoint index")
    hashes = {index.name: hashlib.sha256(raw).hexdigest()}
    for part in mapping.values():
        if (not isinstance(part, str) or Path(part).name != part or "\x00" in part
                or Path(part).suffix != ".safetensors"):
            raise ValueError("invalid checkpoint shard name")
        if part not in hashes:
            hashes[part] = digest(source/part)
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def bind_stream(args, *identities):
    """Use the published defaults and reject overrides in qualification runs."""
    profile = identities[0].get("direct_stream")
    if any(item.get("direct_stream") != profile for item in identities):
        raise ValueError("different direct stream profiles")
    for key, default in (("turns", 1), ("cpu_placement", "inherit")):
        value = getattr(args, key, None)
        if profile and value is not None and value != profile[key]:
            raise ValueError("qualification cannot override the published stream profile")
        setattr(args, key, value if value is not None else (profile or {}).get(key, default))


def measured_manifest(folder, *, binding=None):
    """Bind the stream launch to the directory whose binary and weights we audit."""
    deploy = json.loads((folder/"deploy.json").read_bytes())
    if binding is not None:
        binding.update(stream_binding(deploy))
    expected = dict(models=[dict(device="gpu", path="package", prewarm=False)])
    if json.dumps(deploy, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("benchmark must launch the audited graph package")
    manifest = json.loads((folder/"package/muxrt_model.json").read_bytes())
    if (manifest["model"] != "graph" or manifest["tasks"] != ["forward"]
            or set(manifest["targets"]) != {"cuda"}
            or manifest["targets"]["cuda"]["native_worker"] != "worker"
            or sorted(manifest["files"]) != ["weights.bin", "worker"]):
        raise ValueError("unexpected measured graph package")
    return manifest


def check_package(source, folder, audit, *, capacity=CAPACITY, profiled=False):
    if "direct_stream" in audit:
        raise ValueError("stream policy belongs to deployment metadata")
    binding = {}
    manifest = measured_manifest(folder, binding=binding if profiled else None)
    target = manifest["targets"]["cuda"]
    graph = target["worker_options"]["graph"]
    ids = dict(checkpoint_sha256=checkpoint_digest(source), config_sha256=digest(source/"config.json"),
               weights_sha256=digest(folder/"package/weights.bin"),
               graph_sha256=hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest())
    if any(audit.get(k) != v for k, v in ids.items()) or not audit.get("verified_parameters"):
        raise ValueError("checkpoint audit does not match package")
    if (graph["nodes"][0]["shape"][0] != capacity or graph["generation"] != "greedy" or
            graph["dtype"] != "bf16" or graph["prefix"]["page_rows"] != 16 or
            graph["prefix"]["fallback"] is not None or target["max_sessions"] != 1 or
            any(s["dtype"] != "bf16" for s in target["state_spec"]["groups"][:-1])):
        raise ValueError("unexpected graph execution policy")
    physical = plan_digest(manifest)
    rows = graph["prefix"].pop("prefill_rows")
    policy = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()
    return dict(**audit, **binding, plan_sha256=physical, manifest_sha256=digest(folder/"package/muxrt_model.json"),
                worker_sha256=digest(folder/"package/worker"),
                prefill_rows=rows, graph_without_prefill_rows_sha256=policy,
                session_mib=target["session_mib"]["$device"])


def check_vllm(settings, *, capacity=CAPACITY, generated=NEW):
    cfg = settings["runtime"]
    required = dict(dtype="torch.bfloat16", head_dtype="torch.bfloat16", kv_dtype="torch.bfloat16",
                    max_len=capacity, block_size=16, prefix=False, speculative=False, quantization=None,
                    sequences=1, tp=1, pp=1, dp=1, temperature=0, ignore_eos=True, max_tokens=generated, eager=False)
    if (any(k not in cfg or cfg[k] != v for k, v in required.items()) or
            cfg["reduction"]["bf16_reduced"] is not False or cfg["blocks"]*16 < capacity):
        raise ValueError(f"unmatched vLLM configuration: {cfg}")


def check_sglang(settings, *, capacity=CAPACITY, generated=NEW):
    cfg = settings["runtime"]
    required = dict(dtype="torch.bfloat16", head_dtype="torch.bfloat16", kv_dtype="torch.bfloat16",
                    max_len=capacity, block_size=16, prefix=False, speculative=False, quantization=None,
                    sequences=1, world_size=1, temperature=0, ignore_eos=True, max_tokens=generated,
                    skip_tokenizer=True, stream_interval=1, bf16_reduced=False, eager=False,
                    capacity=((capacity+15)//16+2)*16)
    if (not settings.get("version") or not cfg.get("attention") or cfg.get("tied_head_equal", True) is not True
            or any(k not in cfg or type(cfg[k]) is not type(v) or cfg[k] != v for k, v in required.items())):
        raise ValueError(f"unmatched SGLang configuration: {cfg}")


def reference_command(engine, source, generated, capacity, env, capture=False):
    stock = Path(__file__).resolve().parent/"native_stock"
    if engine == "sglang":
        if capture:
            raise ValueError("custom capture sizes are specific to vLLM")
        return [sys.executable, stock/"client_sglang.py", source, str(generated), str(capacity)]
    if engine != "vllm":
        raise ValueError("unknown reference")
    env["PYTHONPATH"] = str(stock)
    command = [sys.executable, stock/"client_vllm.py", source, str(generated), str(capacity)]
    if capture:
        command.append(json.dumps([1, *LENGTHS]))
    return command


def request(proc, native, prompt, ident):
    job = dict(id=ident, model="graph", task="forward",
               input=dict(token_ids=prompt, max_new_tokens=1, more_generation=True))
    if not native:
        job = [dict(id=ident, input=dict(input_ids=prompt, max_new_tokens=NEW, stream=True))]
    first = (json.dumps(job, separators=(",", ":"))+"\n").encode()
    resume = (json.dumps(dict(sequence=0, end=True, data=dict(max_new_tokens=NEW-1)))+"\n").encode()
    start = perf_counter_ns()
    proc.stdin.write(first)
    proc.stdin.flush()
    packet, split = receive(proc)
    if native:
        proc.stdin.write(resume)
        proc.stdin.flush()
    reply, end = receive(proc)
    ids = reply["ok"]["token_ids"]
    token = packet["partial"]["token_ids"] if native else [packet["delta"]["token_id"]]
    if (not native and (packet["id"] != ident or reply["id"] != ident or packet["delta"]["index"] != 0)
            or len(ids) != NEW or ids[:1] != token or any(type(i) is not int or i < 0 for i in ids)):
        raise ValueError("invalid response boundaries")
    return dict(first_ms=(split-start)/1e6, remaining_ms=(end-split)/1e6, ids=ids)


def stream_command(host, deploy, turns=1):
    command = [host, "stream", deploy, "--reuse"]
    if turns != 1:
        command.extend(["--turns", str(turns)])
    return command


def placement_state(pid, placement, turns=1):
    launcher = sorted(os.sched_getaffinity(0))
    active = sorted(os.sched_getaffinity(pid))
    if (not set(active).issubset(launcher) or
            len(active) != {"compact": 1, "pair": 2, "inherit": len(launcher)}[placement]):
        raise ValueError("requested SDK CPU placement was not applied")
    settings = dict(cpu_placement=placement, launcher=launcher, active=active)
    if turns != 1:
        settings["stream_turns"] = turns
    return settings


def run(args, engine, cases, cache):
    capacity = getattr(args, "capacity", CAPACITY)
    native = engine == "muxrt"
    env = dict(os.environ, MUXRT_CACHE=cache, VLLM_NO_USAGE_STATS="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    for name in ("CUDA_INJECTION64_PATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS",
                 "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE"):
        env.pop(name, None)
    placement = getattr(args, "cpu_placement", None)
    if native:
        if placement:
            env["MUXRT_CPU_PLACEMENT"] = placement
        env.pop("PYTHONPATH", None)
        deploy = args.folder/"deploy.json"
        turns = getattr(args, "turns", 1)
        command = stream_command(args.host, deploy, turns)
    else:
        command = reference_command(engine, args.source, NEW, capacity, env, args.capture_lengths)
    monitor = Monitor()
    stop = Event()
    peak = [0, 0]
    measured = Event()
    settings = None
    samples = []
    with channel(command, env=env, start_new_session=True, shutdown=60) as proc:
        def watch():
            while not stop.wait(.01):
                used = monitor.sample(proc.pid)
                peak[0] = max(peak[0], used)
                if measured.is_set():
                    peak[1] = max(peak[1], used)
        with ThreadPoolExecutor(max_workers=1) as pool:
            observed = pool.submit(watch)
            try:
                if not native:
                    settings, _ = receive(proc, 600)
                    (check_sglang if engine == "sglang" else check_vllm)(settings, capacity=capacity)
                    if args.capture_lengths and not {1, *LENGTHS}.issubset(settings["runtime"]["capture_sizes"]):
                        raise ValueError("requested CUDA graph sizes were not applied")
                for i, (length, prompt) in enumerate(cases):
                    if i == 2*len(LENGTHS):
                        if native and placement:
                            settings = placement_state(proc.pid, placement, turns)
                        measured.set()
                    result = request(proc, native, prompt, str(i))
                    if measured.is_set():
                        samples.append(dict(case=i, length=length, **result))
            finally:
                stop.set()
            observed.result()
    if not peak[1]:
        raise RuntimeError(f"no tracked GPU process for {engine}")
    return dict(engine=engine, runtime=settings, peak_mib=peak[0]/2**20,
                warm_peak_mib=peak[1]/2**20, samples=samples)


def summarize(runs, reference="vllm"):
    table = {}
    for length in LENGTHS:
        groups = {}
        for name in ("muxrt", reference):
            rows = [s for r in runs if r["engine"] == name for s in r["samples"] if s["length"] == length]
            first = median(s["first_ms"] for s in rows)
            rest = median(s["remaining_ms"] for s in rows)
            groups[name] = dict(first_ms=first, remaining_ms=rest, prompt_ids_per_s=length*1000/first,
                                decode_ids_per_s=(NEW-1)*1000/rest)
        for key in ("prompt_ids_per_s", "decode_ids_per_s"):
            groups["relative_"+key] = groups["muxrt"][key]/groups[reference][key]
        table[length] = groups
    return table


def summarize_orders(runs, reference="vllm"):
    if [r["engine"] for r in runs] != ["muxrt", reference, reference, "muxrt"]:
        raise ValueError("expected both launch orders")
    return {"muxrt_first": summarize(runs[:2], reference), reference+"_first": summarize(runs[2:], reference)}


def panel(source, seed):
    rng = random.Random(seed)
    vocab = json.loads((source/"config.json").read_text())["vocab_size"]
    cases = [(n, [rng.randrange(3, vocab) for _ in range(n)]) for _ in range(10) for n in LENGTHS]
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "folder", "source", "audit"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--capture-lengths", action="store_true",
                        help="include all measured prompt lengths in vLLM CUDA graph sizes")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cpu-placement", choices=("inherit", "pair", "compact"))
    modes.add_argument("--screen-placement", action="store_true",
                       help="compare SDK CPU placement in both orders without launching vLLM")
    modes.add_argument("--screen-worker", type=Path, metavar="CONTROL",
                       help="same host and turns with a second trusted deployment differing only in worker")
    modes.add_argument("--screen-turns", type=int, choices=range(2, 17), metavar="N",
                       help="compare single and grouped stream turns in both process orders")
    parser.add_argument("--turns", type=int, choices=range(1, 17))
    parser.add_argument("--capacity", type=int, default=CAPACITY)
    parser.add_argument("--reference", choices=("vllm", "sglang"), default="vllm")
    args = parser.parse_args()
    if args.screen_worker and (args.capture_lengths or args.reference != "vllm"):
        parser.error("worker screening cannot be combined with reference engine options")
    if (args.screen_turns or args.screen_placement) and (args.turns not in (None, 1) or args.capture_lengths):
        parser.error("use one screening mode without reference options")
    if args.reference == "sglang" and (args.capture_lengths or args.screen_placement or args.screen_turns):
        parser.error("SGLang uses its own capture policy and requires paired measurement")
    if args.capacity < CAPACITY:
        parser.error(f"capacity must be at least {CAPACITY}")
    profiled = not (args.screen_worker or args.screen_turns or args.screen_placement)
    identity = check_package(args.source, args.folder, json.loads(args.audit.read_text()),
                             capacity=args.capacity, profiled=profiled)
    bind_stream(args, identity)
    env = environment(args.host, args.source)
    seed = 2901
    cases = panel(args.source, seed)
    runs = []
    if args.screen_placement or args.screen_turns or args.screen_worker:
        if args.screen_worker:
            control = check_package(args.source, args.screen_worker, json.loads(args.audit.read_text()),
                                    capacity=args.capacity)
            if control == identity or dict(control, worker_sha256=identity["worker_sha256"]) != identity:
                raise ValueError("expected the same deployment with different workers")
            env["control"] = control
            trials = [(folder, args.cpu_placement, args.turns, item["worker_sha256"])
                      for folder, item in ((args.screen_worker, control), (args.folder, identity))]
        else:
            settings = ([("inherit", 1), ("inherit", args.screen_turns)] if args.screen_turns else
                        [(mode, 1) for mode in ("inherit", "pair", "compact")])
            trials = [(args.folder, mode, limit, None) for mode, limit in settings]
        for args.folder, args.cpu_placement, args.turns, worker in trials + trials[::-1]:
            with tempfile.TemporaryDirectory() as cache:
                record = run(args, "muxrt", cases, cache)
            if worker:
                record["worker_sha256"] = worker
            if runs and [s["ids"] for s in runs[0]["samples"]] != [s["ids"] for s in record["samples"]]:
                raise ValueError("stream settings changed generation")
            runs.append(record)
        print(json.dumps(dict(identity=identity, **env, seed=seed, capacity=args.capacity,
                              prompts_sha256=hashlib.sha256(json.dumps(cases).encode()).hexdigest(),
                              generated=NEW, nvml_poll_ms=10, runs=runs)))
        return
    reference = args.reference
    for name in ("muxrt", reference, reference, "muxrt"):
        with tempfile.TemporaryDirectory() as cache:
            record = run(args, name, cases, cache)
        runs.append(record)
        print(name, record["peak_mib"], "MiB", file=sys.stderr, flush=True)
    if (environment(args.host, args.source) != env or
            check_package(args.source, args.folder, json.loads(args.audit.read_text()), capacity=args.capacity, profiled=True) != identity):
        raise ValueError("deployment or environment changed during measurement")
    for a, b in ((0, 3), (1, 2)):
        if [x["ids"] for x in runs[a]["samples"]] != [x["ids"] for x in runs[b]["samples"]]:
            raise ValueError("unstable repeated generation")
    mismatch = [a["case"] for a, b in zip(runs[0]["samples"], runs[1]["samples"], strict=True)
                if a["ids"] != b["ids"]]
    print(json.dumps(dict(identity=identity, **env, seed=seed, capacity=args.capacity,
                          prompts_sha256=hashlib.sha256(json.dumps(cases).encode()).hexdigest(),
                          generated=NEW, nvml_poll_ms=10, mismatched_cases=mismatch,
                          reference_engine=reference, medians=summarize(runs, reference),
                          by_order=summarize_orders(runs, reference), runs=runs), indent=2))


if __name__ == "__main__":
    main()
