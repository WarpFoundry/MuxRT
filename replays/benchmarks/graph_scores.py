"""Replay a captured-length BF16 comparison and retain scores at the first differing ID."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .graph_baseline import CAPACITY, LENGTHS, NEW, check_package, check_vllm, digest, panel, receive


def token_scores(host, folder, prompt, count, cache, case=0):
    """Collect the top eight scores at each sampled position with production shapes."""
    return score_trace(host, folder, prompt, count, cache, case)[:2]


def score_trace(host, folder, prompt, count, cache, case=0, *, prefill_rows=None):
    n = len(prompt)
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    for key in ("CUDA_INJECTION64_PATH", "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "PYTHONPATH"):
        env.pop(key, None)
    job = dict(id=str(case), model="graph", task="forward", trace=True,
               input=dict(token_ids=prompt, max_new_tokens=count, trace_top_scores=True))
    if prefill_rows is not None:
        job["input"]["prefill_rows"] = prefill_rows
    result = json.loads(subprocess.check_output(
        [host, "run", folder/"deploy.json"], input=json.dumps(job)+"\n", text=True,
        env=dict(env, MUXRT_CACHE=cache, MUXRT_MEASURE_WORKER_STEPS="bindings"), timeout=120))
    records = [op for step in result["trace"] for op in step["resources"]["operators"]
               if "top_scores" in op and op["position"] >= n-1]
    ids = result["ok"]["token_ids"]
    if (len(ids) != count or [op["position"] for op in records] != list(range(n-1, n-1+count))
            or any(len(op["top_scores"]) != 8 or op["top_scores"][0][0] != token
                   for token, op in zip(ids, records, strict=True))):
        raise ValueError("incomplete or inconsistent score trace")
    blocks = []
    if prefill_rows is not None:
        blocks = [step["resources"]["operators"][0]["rows"] for step in result["trace"]
                  if step["phase"] == "prefill"]
        if (sum(blocks) != n or [step["phase"] for step in result["trace"]] !=
                ["prefill"]*len(blocks)+["decode"]*(count-1)):
            raise ValueError("incomplete prompt block trace")
    return ids, records, blocks


def capture(args):
    reference = json.loads(args.reference.read_text())
    cases = panel(args.source, reference["seed"])
    identity = check_package(args.source, args.folder, json.loads(args.audit.read_text()))
    if (any(v != reference["identity"][k] for k, v in identity.items() if k != "worker_sha256")
            or hashlib.sha256(json.dumps(cases).encode()).hexdigest() != reference["prompts_sha256"]
            or reference["generated"] != NEW or reference["capacity"] != CAPACITY):
        raise ValueError("different deployment, generation budget or inputs")
    first, second = reference["runs"][:2]
    if [first["engine"], second["engine"]] != ["muxrt", "vllm"]:
        raise ValueError("unexpected reference order")
    rows = []
    for i, (a, b) in enumerate(zip(first["samples"], second["samples"], strict=True), 2*len(LENGTHS)):
        n, prompt = cases[i]
        if any(s["case"] != i or s["length"] != n or len(s["ids"]) != NEW for s in (a, b)):
            raise ValueError("different case order or size")
        if a["ids"] == b["ids"]:
            continue
        step = next(j for j, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y)
        rows.append(dict(case=i, length=n, step=step, prefix=a["ids"][:step],
                         muxrt=dict(ids=a["ids"]), vllm=dict(ids=b["ids"])))
    if len(first["samples"]) != len(cases)-2*len(LENGTHS):
        raise ValueError("incomplete reference panel")
    if [r["case"] for r in rows] != reference["mismatched_cases"]:
        raise ValueError("inconsistent mismatch list")
    hardware, = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                        text=True).splitlines()
    if hardware != reference["hardware"]:
        raise ValueError("different GPU or driver")
    env = dict(os.environ, VLLM_NO_USAGE_STATS="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    for key in ("CUDA_INJECTION64_PATH", "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "PYTHONPATH"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory() as cache:
        for row in rows:
            n, prompt = cases[row["case"]]
            ids, records = token_scores(args.host, args.folder, prompt, NEW, cache, row["case"])
            if ids != row["muxrt"]["ids"]:
                raise ValueError("native diagnostic changed output or skipped positions")
            row["muxrt"]["scores"] = records[row["step"]]["top_scores"]
    stock = Path(__file__).resolve().parent/"native_stock"
    command = [sys.executable, stock/"client_vllm.py", args.source, str(NEW), str(CAPACITY),
               json.dumps([1, *LENGTHS]), "--raw-scores"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(env, PYTHONPATH=str(stock))) as proc:
        try:
            settings, _ = receive(proc, 600)
            check_vllm(settings)
            if settings != second["runtime"]:
                raise ValueError("vLLM configuration changed")
            for row in rows:
                job = dict(id=str(row["case"]), input=dict(input_ids=cases[row["case"]][1], max_new_tokens=NEW))
                proc.stdin.write((json.dumps([job])+"\n").encode())
                proc.stdin.flush()
                result, _ = receive(proc)
                if (result["id"] != job["id"] or result["ok"]["token_ids"] != row["vllm"]["ids"]
                        or len(result["ok"]["top_scores"]) != NEW):
                    raise ValueError("reference diagnostic changed output or skipped positions")
                row["vllm"]["scores"] = result["ok"]["top_scores"][row["step"]]
        finally:
            proc.stdin.close()
            proc.wait(timeout=60)
    if proc.returncode:
        raise RuntimeError("reference process failed")
    return dict(reference_sha256=digest(args.reference), identity=identity, host_sha256=digest(args.host),
                prompts_sha256=reference["prompts_sha256"], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("host", "folder", "source", "audit", "reference"):
        parser.add_argument(field, type=Path)
    print(json.dumps(capture(parser.parse_args()), indent=2, allow_nan=False))
