"""Verify short causal inputs, unmodified decode controls and greedy continuations."""
from hashlib import sha256
import json
from statistics import median

from check_recipe_pairs import ANCHORS, measure, read
from phase_bench import file_digest_ids
from tail_replay import short_prompts

ROOT = ANCHORS.parent / "bf16-short"
BASE = "7e565d35b5b58ab04f9583257c83444767daee4309aa05318c556e8a532a9e1f"
WORKER = "c78b3a533670f33b7a72b9f84058beda8f3d2dc1fdf1fcc56a505798306289cf"


def warm():
    runs = read(ROOT, "short")
    shapes = [list(map(len, p)) for p in short_prompts(None)]
    reference = [r[1] for r in runs[0]["trials"][0]]
    times = {1: [[], []], 2: [[], []]}
    for run, worker in zip(runs, (BASE, WORKER, WORKER, BASE), strict=True):
        if run["worker"] != worker or run["layout"] != "gate-cache-36" or len(run["trials"]) != 7:
            raise ValueError("unexpected worker, layout or trial count")
        for i, trial in enumerate(run["trials"]):
            for (shape, ids, us), expected, tokens in zip(trial, shapes, reference, strict=True):
                if shape != expected or ids != tokens or len(ids) != len(shape) or us <= 0:
                    raise ValueError("changed batch, token or timing")
            if i:
                for width, samples in times.items():
                    samples[worker == WORKER].append(sum(
                        us for shape, _, us in trial if len(shape) == width and width < sum(shape) <= 16))
    return {width: list(map(median, samples)) for width, samples in times.items()}


def check():
    anchor = read(ANCHORS.parent/"bf16-pair-cache", "bf16-vllm-group")
    runtime = dict(anchor["runtime"])
    runtime.pop("reduction")  # No optional PyTorch policy probe in these runs.
    raw = (ROOT/"panel.json").read_bytes()
    panel = json.loads(raw)
    prompts = [(r["id"], r["tokens"], None) for r in panel["rows"]]
    if (panel["tokenizer"] != anchor["files"]["tokenizer.json"] or len(prompts) != 32
            or [len(p) for _, p, _ in prompts] != [k for n in range(2, 18) for k in (n//2, n-n//2)]):
        raise ValueError("unexpected short inputs")
    control, = read(ROOT, "vllm")["trials"]
    rates = {}
    for name, worker in (("vllm", None), ("flash", None), ("old", BASE), ("new", WORKER)):
        run = read(ROOT, name)
        engine = "native" if worker else "vllm"
        if (any(run[k] != anchor[k] for k in ("files", "gpu", "concurrency"))
                or run["panel"] != sha256(raw).hexdigest() or run["input_sha256"] != file_digest_ids(prompts)
                or run["output_length"] != 64 or run["engine"] != engine):
            raise ValueError("mismatched workload")
        if worker:
            if (run["worker"] != worker or run["resident_layout"] != "gate-cache-36"
                    or run["device_resident_mib"] != 11293 or run["version"] != "MuxRT 0.2.0-rc41"):
                raise ValueError("changed native plan")
        elif run["runtime"] != runtime or run["version"] != anchor["version"] or run["multiprocessing"]:
            raise ValueError("changed vLLM configuration")
        trial, = run["trials"]
        rates[name] = measure(trial, prompts, control, engine, run["version"])
    return dict(warm_us=warm(), rates=rates)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
