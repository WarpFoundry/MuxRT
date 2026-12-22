"""Reproduce the selection and compare adjacent controls at matched observations."""
import hashlib
import json
from pathlib import Path
from statistics import median

from axonmill.compilers import select_regions
from axonmill.compilers.restore_decoder import read


ROWS = (("original", "contiguous", "seed_graph", "seed_graph_reserved"),
        ("combined", "combined_contiguous", "combined_graph", "combined_graph_reserved"))
SWITCHES = ("contiguous_history", "decode_graph", "reserved_session")


def controls(plans):
    if set(plans) != set(sum(ROWS, ())):
        raise ValueError("incomplete control matrix")
    for row in ROWS:
        if any(k in plans[row[0]] for k in SWITCHES):
            raise ValueError("unexpected direct control")
        for before, after, field in zip(row[:-1], row[1:], SWITCHES, strict=True):
            if plans[after] != {**plans[before], field: True}:
                raise ValueError(f"{after} changed more than {field}")
    plain, fused = plans["original"], plans["combined"]
    delta = {k for k in plain.keys() | fused.keys() if k not in plain or k not in fused or plain[k] != fused[k]}
    if not delta or delta - {"paired_gates", "parallel_linear", "residual_rms", "scratch_slots",
                              "rms_rotary", "diagnostic_rows"}:
        raise ValueError("unexpected cross-node changes")


def compare(runs, left, right):
    result = {}
    for phase in ("first_ns", "next15_ns"):
        values = []
        for report in runs:
            pair = [[r for r in report["runs"] if r["name"] == key] for key in (left, right)]
            for a, b in zip(*pair, strict=True):
                values.extend(median(x)/median(y) for x, y in zip(a[phase], b[phase], strict=True))
        result[phase] = dict(minimum=min(values), median=median(values), maximum=max(values),
                             improved=sum(x > 1 for x in values), count=len(values))
    return result


def audit(folder):
    receipt = json.loads(read(folder, "sources"))
    files = json.loads(read(folder, "runtime"))["files"]
    weights = json.loads(read(folder, "weight-audit"))
    if (files["sources.json"] != hashlib.sha256(read(folder, "sources")).hexdigest()
            or files["bin/muxrt"] != receipt["host_sha256"]
            or files["deploy.json"] != receipt["files"]["deploy.json"]
            or weights["weights_sha256"] != receipt["checked"]["weights_sha256"]
            or weights["verified_parameters"] <= 0):
        raise ValueError("unrelated runtime or weight audit")
    raw = [read(folder, f"run-{i}") for i in range(2)]
    policy = select_regions.replay_policy(raw[0], raw[1:], 128, selector=select_regions.decode_first,
                                          min_speedup=1., require_top_scores=True)
    if (policy != json.loads(read(folder, "policy")) or policy["selected"] != receipt["tuning"]["selected"]
            or policy["artifact"]["graph_sha256"] != receipt["physical_plan_sha256"]
            or policy["screened"] != receipt["tuning"]["screened"]
            or policy["host_sha256"] != receipt["host_sha256"] or receipt["capture_attention"] != "sdpa"):
        raise ValueError("unrelated selection")
    plans = json.loads(read(folder, "trials"))["plans"]
    controls(plans)
    original = plans["original"]
    if (receipt["planned_from"] != "onnx" or set(receipt["sources"]) != {"pt2", "onnx"}
            or receipt["checked"] != dict(schema="graph-source-v1", format="pt2",
                                          graph_sha256=original["graph_sha256"],
                                          weights_sha256=original["weights_sha256"])):
        raise ValueError("unmatched Torch and ONNX imports")
    runs = list(map(json.loads, raw))
    report = runs[0]
    if (report["prompt_lengths"] != [16, 128, 512] or report["generated"] != 16
            or plans.keys() != report["artifacts"].keys()
            or any(a["weights_sha256"] != plans[name]["weights_sha256"] or
                   a["worker_sha256"] != policy["artifact"]["worker_sha256"]
                   for name, a in report["artifacts"].items())):
        raise ValueError("unexpected comparison")
    summary = {}
    for name in plans:
        scores = [panel[name] for panel in policy["scores"].values()]
        summary[name] = dict(first=min(s["first_speedup"] for s in scores),
                             decode=min(s["decode_speedup"] for s in scores),
                             failures=sorted({f for s in scores for f in s["failures"]}))
    edges = [(a, b) for row in ROWS for a, b in zip(row, row[1:])] + list(zip(*ROWS))
    return dict(screened=policy["screened"], selected=policy["selected"], scores=summary,
                contrasts={f"{a} -> {b}": compare(runs, a, b) for a, b in edges})


if __name__ == "__main__":
    print(json.dumps({m: audit(Path(__file__).parent/m) for m in ("smol", "qwen")}, indent=2))
