"""Isolate the two checkpoint sites with attainable NVFP4 midpoint differences."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from struct import unpack

from tokenizers import Tokenizer

from check_direct_pack import ROOT, WORKER, scales
from check_wide_rms import DATA, RESULT, WORKERS, GRANTS, audit, controls, identity, quality_rows, read, schedule, score

SITES = {
    "gate": "adc4f1a97859f96fb312fc8c9854cf66bd11fc19e744a6af8d73910e48cd422f",
    "down": "c0f2b6763236a4325606cc165188f2e763d3d5867fb1e54df58568a1d47538dc",
}


def verify_sites(values):
    expected = {"model.layers.24.mlp.down_proj.input_global_scale": 64.,
                "model.layers.8.mlp.gate_proj.input_global_scale": 224.,
                "model.layers.8.mlp.up_proj.input_global_scale": 224.}
    if {k: v for k, v in values.items() if v in (64., 224.)} != expected:
        raise ValueError("scale is missing or shared with another projection")


def verify_checkpoint(model):
    if identity(model)["files"] != read(RESULT, "nvfp4-quality-final")["files"]:
        raise ValueError("different checkpoint")
    weights, = model.glob("*.safetensors")
    values = {}
    with weights.open("rb") as f:
        meta = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()
        for name, entry in meta.items():
            if name.endswith(".input_global_scale"):
                start, end = entry["data_offsets"]
                if entry["dtype"] != "F32" or entry["shape"] != [1] or end-start != 4:
                    raise ValueError("unexpected scale format")
                f.seek(base+start)
                values[name], = unpack("<f", f.read(4))
    if values != scales():
        raise ValueError("scale table changed")
    verify_sites(values)


def transitions(arms):
    # Each bit describes one request in release, gate, down, both order.
    keys = set().union(*arms)
    return {key: "".join(str(int(key in arm)) for arm in arms) for key in keys}


def divergence(ids, baseline, stops):
    for k, (a, b) in enumerate(zip(ids, baseline, strict=True)):
        if a != b:
            return "later" if k else "first"
        if a in stops:
            return "after_stop" if ids[k+1:] != baseline[k+1:] else None
    return None


def site_runs(path, panel):
    for key, worker in (("release", WORKERS["release"]), *SITES.items(), ("both", WORKER)):
        folder = (DATA/"release" if key == "release" else ROOT if key == "both" else ROOT/key)/path
        if key != "release":
            counts = json.loads((folder/"counts.json").read_text())
            if len(counts) != 3 or min(counts[:2]) <= 0 or counts[2] != 0:
                raise ValueError("unexpected site differences")
            print("potential changes at down, gate and other sites", counts)
        yield key, worker, folder


def inspect(model, held, runs=site_runs):
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = {tok.token_to_id(token) for token in ("<|im_end|>", "<|endoftext|>")}
    if len(stops) != 2 or None in stops:
        raise ValueError("missing chat stop tokens")
    panel = schedule(model, True, holdout=held)
    tasks = quality_rows(model, holdout=held)
    path = Path("holdout") if held else Path()

    def passed(pairs):
        grades, _ = score(tok, *tasks, pairs)
        return {(j, i) for j, column in enumerate(grades) for i, ok in enumerate(column) if ok}

    def names(keys):
        return sorted({tasks[j][i]["id"] for j, i in keys})

    required = set().union(*(passed(ref) for _, _, ref in controls(panel, held)))
    grades = []
    previous = read(RESULT/path, "nvfp4-quality-final")
    for key, worker, folder in runs(path, panel):
        run = read(folder, "nvfp4-quality-final")
        if (run["version"] != "MuxRT math-preview"
                or any(run[k] != v for k, v in previous.items() if k not in ("trials", "worker", "version"))):
            raise ValueError("different deployment")
        _, pairs = audit("nvfp4", "quality-final", panel, candidate=folder,
                         worker=worker, resident=GRANTS["nvfp4"])
        if not grades:
            baseline = [[r["tokens"] for r in trial] for trial in previous["trials"]]
            if pairs != baseline:
                raise ValueError("control tokens changed")
        solved = passed(pairs)
        grades.append(solved)
        changed = Counter()
        for i, pair in enumerate(pairs):
            for j, ids in enumerate(pair):
                stage = divergence(ids, baseline[i][j], stops)
                if stage:
                    changed[stage] += 1
        print(key, "correct", len(solved), "changed streams", dict(changed),
              "misses", names(required-solved), "lost", names(grades[0]-solved), "gained", names(solved-grades[0]))
    patterns = transitions(grades)
    print("missed by every arm", names(required-set(patterns)))
    for pattern in sorted(set(patterns.values())-{"1"*len(grades)}):
        print(pattern, names(k for k, v in patterns.items() if v == pattern))
    return [(required | grades[0])-arm for arm in grades[1:]]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    verify_checkpoint(args.model)
    results = []
    for held in (False, True):
        print("independent" if held else "original")
        results.append(inspect(args.model, held))
    failed = [site for i, site in enumerate(SITES) if any(row[i] for row in results)]
    if failed:
        raise SystemExit("Failed retention: "+", ".join(failed))
