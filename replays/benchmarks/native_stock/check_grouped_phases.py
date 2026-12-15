"""Verify paired admissions, output parity and per-phase throughput at concurrency two."""
import argparse
from math import isfinite
import json
from pathlib import Path
from statistics import median

from check_layer_trace import read, fixture
from check_phases import measure as single_trial
from check_vector_decode import tokens, check as check_anchor
from phase_bench import file_digest_ids


def measure(pairs, prompts, control, engine, version):
    first = last = wall = 0
    ids = iter(prompts)
    if len(pairs)*2 != len(prompts):
        raise ValueError("incomplete trial")
    for pair, baseline in zip(pairs, control, strict=True):
        if len(pair["rows"]) != 2 or not isfinite(pair["wall_us"]):
            raise ValueError("invalid pair")
        if engine == "vllm" and pair["version"] != version:
            raise ValueError("reference version changed")
        for row, ref in zip(pair["rows"], baseline["rows"], strict=True):
            key, prompt, _ = next(ids)
            if row["id"] != key or row["inputs"] != len(prompt) or tokens(row) != tokens(ref):
                raise ValueError(f"input or continuation changed at {key}")
            times = row["us"]
            if (row["widths"] != [2]*64 or len(times) != 64 or not all(map(isfinite,times))
                    or not 0 < times[0] < times[-1] <= pair["wall_us"]
                    or any(a >= b for a,b in zip(times,times[1:]))):
                raise ValueError("invalid width or timeline")
        first += max(r["us"][0] for r in pair["rows"])
        last += max(r["us"][-1] for r in pair["rows"])
        wall += pair["wall_us"]
    return dict(prefill=sum(len(p) for _,p,_ in prompts)*1e6/first,
                decode=len(prompts)*63e6/(last-first), wall=len(prompts)*64e6/wall)


def quality(root, anchors, mode, native):
    """Preserve the single-session choice and task answers checked against vLLM."""
    for suffix, field, expected in (("panel","token",3072), ("sequence","tokens",32)):
        key = mode+"-"+suffix
        data, target = read(root, key), read(anchors, key)
        if (data["engine"] != "native" or data["worker"] != native["worker"]
                or data["version"] != native["version"] or data["files"] != native["files"]):
            raise ValueError("quality run changed worker or weights")

        def responses(run):
            return [(panel["panel"], row["id"], row[field])
                    for panel in [run]+run.get("extra", []) for row in panel["quality"]]

        actual = responses(data)
        if len(actual) != expected or actual != responses(target):
            raise ValueError(f"single-request regression in {key}")


def single_session(root, mode, native, anchor, prompts):
    current = read(root, mode+"-native-single")
    if (any(current[k] != native[k] for k in ("engine","version","worker","gpu","files","input_sha256"))
            or len(current["trials"]) != 2 or current.get("concurrency",1) != 1):
        raise ValueError("single-session control changed")
    results = {}
    for engine, run in (("native",current), ("archived_vllm",anchor)):
        trials = [single_trial(rows, anchor["trials"][0], prompts) for rows in run["trials"]]
        results[engine] = {key:median(t[key] for t in trials) for key in trials[0]}
    return results


def check(root):
    prompts = fixture("native")
    anchors = Path(__file__).resolve().parents[2]/"evidence/agent-mix/vector-decode"
    check_anchor(anchors)
    summary = {}
    worker = None
    for mode in ("bf16","nvfp4"):
        anchor = read(anchors, mode+"-vllm-phase")
        ref = read(root, mode+"-vllm-group")
        native = read(root, mode+"-native-group")
        worker = worker or native["worker"]
        if (worker != "46f1f7aa2d1f69e964e5069cdc07329e3e1cf4dc41e99919e871b086598bac7b"
                or native["version"] != "MuxRT 0.2.0-rc33"
                or worker != native["worker"] or ref["multiprocessing"] is not False
                or ref["runtime"] != anchor["runtime"] or ref["version"] != anchor["version"]):
            raise ValueError("engine or precision settings changed")
        quality(root, anchors, mode, native)
        rates = {}
        for name, run in (("vllm", ref), ("native", native)):
            if (run["engine"] != name or run["concurrency"] != 2 or len(run["trials"]) != 3
                    or run["gpu"] != anchor["gpu"] or run["files"] != anchor["files"]
                    or run["input_sha256"] != file_digest_ids(prompts)):
                raise ValueError("device, model or input mismatch")
            trials = [measure(t, prompts, ref["trials"][0], name, run["version"]) for t in run["trials"]]
            rates[name] = {k:median(t[k] for t in trials) for k in trials[0]}
        rates["change_pct"] = {k:100*(rates["native"][k]/r-1) for k,r in rates["vllm"].items()}
        rates["single_session"] = single_session(root, mode, native, anchor, prompts)
        summary[mode] = rates
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-gains", action="store_true")
    args = parser.parse_args()
    result = check(args.root)
    print(json.dumps(result, indent=2))
    if args.require_gains and any(r["change_pct"][p] <= 0 for r in result.values()
                                 for p in ("prefill","decode")):
        raise SystemExit("both stages must improve at each precision")
