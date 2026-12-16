"""Compare post-attention RMS orders on a disjoint 14-subject first-token panel."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from channel_panel import SUBJECTS, prepare
from check_client_burst import read, verify
from check_matched_bf16 import checkpoint
from check_subject_sweep import changed, measure
from staggered_panel import identity, schedule_digest
from subject_sweep import HELD, PROFILE, SOURCE, capture
from vllm_runtime import bf16_kv_bytes

ROOT = Path(__file__).resolve().parents[2]/"evidence/agent-mix"
LABELS = "2da98b9665922a97ce5f02ca674afe3f99b09005bd92602a3cabc0b16e561920"


def panel(data, model):
    excluded = set()
    for folder, name in [("channel", "labels"), ("half", "held-labels"),
                         ("layer-trace", "fresh-labels"), ("joint-client", "labels"),
                         ("bf16-matrix/unseen-subjects", "labels"),
                         ("bf16-matrix/unseen-subjects/prefix", "labels")]:
        prior = read(ROOT/folder, name)
        if prior["data"] != SOURCE:
            raise ValueError("unexpected prior dataset")
        excluded.update(r["id"] for r in prior["rows"])
    subjects = SUBJECTS + HELD
    labels = prepare(data, model, PROFILE, prefill=True, subjects=subjects, exclude=excluded)
    rows = labels["rows"]
    labels["rows"] = [rows[64*j+i] for i in range(64) for j in range(len(subjects))]
    cases = [(r.pop("tokens"), 1) for r in labels["rows"]]
    labels["schedule"] = schedule_digest(cases)
    ids = {row["id"] for row in rows}
    if (len(excluded) != 2048 or excluded & ids or len(ids) != 896
            or len({tuple(t) for t, _ in cases}) != 896):
        raise ValueError("missing or repeated question")
    raw = (ROOT/"bf16-matrix/next-subjects/labels.json").read_bytes()
    if sha256(raw).hexdigest() != LABELS or labels != json.loads(raw):
        raise ValueError("question IDs, data or schedule changed")
    return labels, cases


def check(model, folder, labels, cases, required):
    machine = identity(model)
    checkpoint(model, machine["files"])
    config = json.loads((model/"config.json").read_text())
    expected = dict(machine, schedule=labels["schedule"])
    results = {}
    worker = None
    for name in ("vllm", "striped", "grouped"):
        run = read(folder, name)
        engine = "vllm" if name == "vllm" else "muxrt"
        verify(run, expected, engine, "bf16", bf16_kv_bytes(config, 4), max_tokens=1)
        if run["widths"] != [4] or set(run["trials"]) != {"4"}:
            raise ValueError("expected four simultaneous requests")
        if engine == "muxrt":
            if (run.get("bf16_post_norm", "grouped") != name
                    or run["layout"] != "projection-cache-36" or "bf16_opening_limit" in run):
                raise ValueError("unexpected native configuration")
            if name == "striped":
                worker = run["worker"]
            elif run["worker"] != worker:
                raise ValueError("different native workers")
        result = measure(labels, run["trials"]["4"], 4, config["vocab_size"])
        results[name] = result
        print(name, "correct", len(result["correct"]), "invalid", result["invalid"],
              "input/s", round(sum(len(t) for t, _ in cases)*1e9/result["ns"], 2))
        if engine == "muxrt":
            base = results["vllm"]
            print("changed", changed(result, base), "lost", sorted(base["correct"] - result["correct"]),
                  "gained", sorted(result["correct"] - base["correct"]))
    return results["vllm"]["correct"] <= results[required]["correct"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("data", "model", "folder"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--capture", choices=("vllm", "striped", "grouped"))
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--require-retention", choices=("grouped", "striped"), default="grouped")
    parser.add_argument("--reference-batch", type=int, help="export a zero-based vLLM batch to stdout")
    args = parser.parse_args()
    labels, cases = panel(args.data, args.model)
    if args.reference_batch is not None:
        index = args.reference_batch
        if args.capture or args.binary or not 0 <= index < len(cases)//4:
            parser.error("select a valid reference batch without capture options")
        config = json.loads((args.model/"config.json").read_text())
        base = read(args.folder, "vllm")
        expected = dict(identity(args.model), schedule=labels["schedule"])
        verify(base, expected, "vllm", "bf16", bf16_kv_bytes(config, 4), max_tokens=1)
        trials = base["trials"]["4"]
        measure(labels, trials, 4, config["vocab_size"])
        print(json.dumps([
            dict(task="generate", input=dict(input_ids=ids, max_new_tokens=count),
                 expected_output=dict(token_ids=row["tokens"]))
            for (ids, count), row in zip(cases[index*4:index*4+4], trials[index], strict=True)
        ]))
    elif args.capture:
        if bool(args.binary) != (args.capture != "vllm"):
            parser.error("provide a binary only for native runs")
        capture(args.model, cases, args.binary, [4], args.folder/(args.capture+".json"))
    else:
        if args.binary:
            parser.error("binary requires capture mode")
        if not check(args.model, args.folder, labels, cases, args.require_retention):
            raise SystemExit(1)
