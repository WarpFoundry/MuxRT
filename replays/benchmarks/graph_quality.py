"""Replay frozen single-token questions with matching BF16 graph and reference settings."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .graph_baseline import check_package, check_vllm, digest, environment, placement_state, receive

LABELS = Path(__file__).resolve().parents[1]/"evidence/agent-mix/channel/labels.json.gz"
CAPACITY = 640


def questions(path, source):
    with gzip.open(LABELS) as f:
        labels = json.load(f)
    if digest(path) != labels["prefix"] or digest(source/"tokenizer.json") != labels["tokenizer"]:
        raise ValueError("expected the frozen prefixed panel and matching tokenizer")
    rows = json.loads(path.read_bytes())["rows"]
    prompts = [row.pop("tokens") for row in rows]
    if rows != labels["rows"] or any(not 0 < len(p) < CAPACITY for p in prompts):
        raise ValueError("changed question order, labels or capacity")
    return prompts


def packages(args):
    identities, graphs = {}, []
    for name in ("plain", "fused"):
        folder = getattr(args, name)
        audit = json.loads(getattr(args, name+"_audit").read_bytes())
        identities[name] = check_package(args.source, folder, audit, capacity=CAPACITY)
        manifest = json.loads((folder/"package/muxrt_model.json").read_bytes())
        graph = manifest["targets"]["cuda"]["worker_options"]["graph"]
        for key in ("silu_mul", "paired_gates", "rms_rotary"):
            if bool(graph["prefix"].pop(key, None)) != (name == "fused"):
                raise ValueError("unexpected fusion policy")
        graphs.append(graph)
    if graphs[0] != graphs[1] or any(identities["plain"][k] != identities["fused"][k]
                                      for k in ("weights_sha256", "worker_sha256")):
        raise ValueError("different logical graphs, weights or workers")
    return identities


def run(args, name, prompts, cache):
    env = dict(os.environ, MUXRT_CACHE=cache, VLLM_NO_USAGE_STATS="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    for key in ("PYTHONPATH", "CUDA_INJECTION64_PATH", "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE",
                "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    native = name != "vllm"
    if native:
        env["MUXRT_CPU_PLACEMENT"] = args.cpu_placement
        deploy = getattr(args, name)/"deploy.json"
        plan, = json.loads(subprocess.check_output([args.host, "resolve", deploy], env=env))["plans"]
        command = [args.host.parent/"examples/stream_input", deploy, plan["id"], "--reuse"]
    else:
        stock = Path(__file__).resolve().parent/"native_stock"
        env["PYTHONPATH"] = str(stock)
        command = [sys.executable, stock/"client_vllm.py", args.source, "1", str(CAPACITY), "[1,16,128,512]"]
    settings = None
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        try:
            if not native:
                settings, _ = receive(proc, 600)
                check_vllm(settings, capacity=CAPACITY, generated=1)
            def query(i):
                job = dict(id=str(i), model="graph", task="forward",
                           input=dict(token_ids=prompts[i], max_new_tokens=1))
                if not native:
                    job = [dict(id=str(i), input=dict(input_ids=prompts[i], max_new_tokens=1))]
                proc.stdin.write((json.dumps(job)+"\n").encode())
                proc.stdin.flush()
                result, _ = receive(proc)
                token, = result["ok"]["token_ids"]
                if (not native and result["id"] != str(i)) or type(token) is not int or token < 0:
                    raise ValueError("invalid answer")
                return token
            answers = [query(i) for i in range(len(prompts))]
            if native:
                settings = placement_state(proc.pid, args.cpu_placement)
            for i in reversed(range(len(prompts))):
                if query(i) != answers[i]:
                    raise ValueError(f"unstable answer for {i} on {name}")
        finally:
            proc.stdin.close()
            proc.wait(timeout=60)
    if proc.returncode:
        raise RuntimeError(f"{name} failed")
    return answers, settings


def capture(args):
    prompts = questions(args.panel, args.source)
    identities = packages(args)
    env = environment(args.host, args.source)
    answers, placements = {}, {}
    for name in ("plain", "fused", "vllm"):
        with tempfile.TemporaryDirectory() as cache:
            answers[name], settings = run(args, name, prompts, cache)
        if name != "vllm":
            placements[name] = settings
        print(name, "verified in both orders", file=sys.stderr, flush=True)
    return dict(panel_sha256=digest(args.panel), **env, capacity=CAPACITY, identities=identities,
                placements=placements, reference=settings, orders=["forward", "reverse"], answers=answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "source", "panel", "plain", "plain_audit", "fused", "fused_audit"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cpu-placement", choices=("inherit", "pair", "compact"), default="inherit")
    print(json.dumps(capture(parser.parse_args())))
