"""Check mixed-length paired generation against matched vLLM and the previous release."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from check_grouped_phases import measure, read
from check_recipe_pairs import ANCHORS, WORKER
from length_panel import prepare
from phase_bench import file_digest_ids

CANDIDATE = "def26724e658b1d733f46bdf651930a017511fbca6c8a5ddd3af4a69c1b618e0"


def check(root, mode, *, candidate=None):
    anchors = ANCHORS.parent / "recipe-pairs"
    baseline = read(anchors, mode + "-native-group")
    ref = read(anchors / "flashinfer", mode + "-vllm-group")
    panel = prepare(baseline["files"]["tokenizer.json"])
    prompts = [(r["id"], r["tokens"], None) for r in panel["rows"]]
    digest = sha256((json.dumps(panel)+"\n").encode()).hexdigest()
    # One block is reserved by vLLM. The two 1024-token sequences
    # require all 128 writable pages in the last pair.
    runtime = dict(ref["runtime"], kv_bytes=291*2**20, blocks=129)
    folder, version, worker = candidate or (root, baseline["version"], CANDIDATE)
    result = {}
    for name in ("vllm", "previous", "native"):
        run = read(folder if name == "native" else root, f"{mode}-{name}-lengths")
        anchor = ref if name == "vllm" else baseline
        if name == "native":
            anchor = dict(anchor, version=version)
        if (any(run[k] != anchor[k] for k in ("engine", "version", "files", "gpu", "concurrency"))
                or run["panel"] != digest or run["output_length"] != 64
                or len(run["trials"]) != 3 or run["input_sha256"] != file_digest_ids(prompts)):
            raise ValueError("engine or workload changed")
        if name == "vllm":
            if run["runtime"] != runtime or run["multiprocessing"] is not False:
                raise ValueError("unexpected vLLM configuration")
            reference = run["trials"][0]
        elif run["worker"] != (WORKER if name == "previous" else worker):
            raise ValueError("unexpected native worker")

        first = run["trials"][0]
        rates = [measure(t, prompts, first, run["engine"], run["version"]) for t in run["trials"]]
        changes = {}
        for pair, control in zip(first, reference, strict=True):
            for row, expected in zip(pair["rows"], control["rows"], strict=True):
                if row["tokens"] != expected["tokens"]:
                    changes[row["id"]] = next(i for i, (a,b) in enumerate(
                        zip(row["tokens"], expected["tokens"], strict=True), 1) if a != b)
        result[name] = {k: median(t[k] for t in rates) for k in rates[0]}
        result[name]["first_difference"] = changes
    result["change_pct"] = {k: 100*(result["native"][k]/result["vllm"][k]-1)
                            for k in ("prefill", "decode")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-gains", action="store_true")
    args = parser.parse_args()
    stats = {mode: check(args.root, mode) for mode in ("bf16", "nvfp4")}
    print(json.dumps(stats, indent=2))
    if any(r["native"]["first_difference"] for r in stats.values()):
        raise SystemExit("candidate continuations differ")
    if args.require_gains and any(min(r["change_pct"].values()) <= 0 for r in stats.values()):
        raise SystemExit("expected both stages to improve")
