"""Compare logits from two execution paths and read execution-model metrics from receipts.

The regression gate for the execution-model roadmap: run the same input through the old
and the new path, dump one logits row per position, and compare. Each dump is JSON, either
a list of rows or ``{"logits": [[...], ...]}``; log-probabilities work as well, since the
comparison normalizes every row first. The tool holds no runtime state and needs no
device library.

    python3 src/products/muxrt/tools/logits_diff.py base.json new.json --top-k 5 \
        --max-kl 1e-3 --min-top-k 0.99

``metrics`` sums pool, prefix, graph and speculation figures from receipt JSON lines.
"""

import argparse
import json
import math
import sys


def log_softmax(row):
    if not row:
        raise ValueError("empty logits row")
    peak = max(row)
    if not math.isfinite(peak):
        raise ValueError("logits row has no finite maximum")
    log_total = peak + math.log(sum(math.exp(x - peak) for x in row))
    return [x - log_total for x in row]


def kl(base, new):
    """KL(base || new) in nats for one position."""
    if len(base) != len(new):
        raise ValueError(f"vocabulary sizes differ: {len(base)} != {len(new)}")
    p, q = log_softmax(base), log_softmax(new)
    total = 0.0
    for lp, lq in zip(p, q):
        if lp == -math.inf:
            continue
        if lq == -math.inf:
            return math.inf
        total += math.exp(lp) * (lp - lq)
    return max(total, 0.0)


def top_k(row, k):
    """Indices of the ``k`` largest values; ties go to the lower index."""
    return sorted(range(len(row)), key=lambda i: (-row[i], i))[:k]


def top_k_agreement(base, new, k):
    """Fraction of the base top-``k`` that the new path also ranks in its top-``k``."""
    if k <= 0:
        raise ValueError("k must be positive")
    want = top_k(base, k)
    return len(set(want) & set(top_k(new, k))) / len(want)


def compare(base_rows, new_rows, k=5):
    """Per-position KL, top-1 match and top-``k`` agreement, plus their summary."""
    if len(base_rows) != len(new_rows):
        raise ValueError(f"position counts differ: {len(base_rows)} != {len(new_rows)}")
    if not base_rows:
        raise ValueError("no positions to compare")
    rows = []
    for base, new in zip(base_rows, new_rows):
        rows.append({
            "kl": kl(base, new),
            "top1": top_k(base, 1) == top_k(new, 1),
            "top_k": top_k_agreement(base, new, k),
        })
    n = len(rows)
    return {
        "positions": n,
        "k": k,
        "mean_kl": sum(r["kl"] for r in rows) / n,
        "max_kl": max(r["kl"] for r in rows),
        "top1_match": sum(r["top1"] for r in rows) / n,
        "top_k_agreement": sum(r["top_k"] for r in rows) / n,
        "first_top1_mismatch": next((i for i, r in enumerate(rows) if not r["top1"]), None),
        "rows": rows,
    }


def gate(report, max_kl=None, min_top_k=None, min_top1=None):
    """Reasons the report fails the given thresholds; empty when it passes."""
    failures = []
    if max_kl is not None and report["max_kl"] > max_kl:
        failures.append(f"max_kl {report['max_kl']:.3g} > {max_kl:g}")
    if min_top_k is not None and report["top_k_agreement"] < min_top_k:
        failures.append(f"top-{report['k']} agreement {report['top_k_agreement']:.4f} < {min_top_k:g}")
    if min_top1 is not None and report["top1_match"] < min_top1:
        failures.append(f"top-1 match {report['top1_match']:.4f} < {min_top1:g}")
    return failures


def read_rows(path):
    with open(path) as f:
        data = json.load(f)
    rows = data["logits"] if isinstance(data, dict) else data
    if rows and not isinstance(rows[0], list):
        rows = [rows]
    return [[float(x) for x in row] for row in rows]


# Receipt fields summed by ``metrics``: pool receipts, prefix restore receipts, graph
# receipts and speculation receipts as the roadmap defines them. Missing fields count 0.
METRIC_FIELDS = {
    "pool": ("granted_mib", "used_mib", "revocable_mib"),
    "prefix": ("prefix_hit_tokens", "hit_pages", "cow_pages"),
    "graph": ("graph_hits", "graph_misses"),
    "speculation": ("proposed", "accepted"),
}


def metrics(receipts):
    """Totals per receipt group, plus prefix, graph and speculation rates."""
    totals = {group: dict.fromkeys(fields, 0) for group, fields in METRIC_FIELDS.items()}
    for receipt in receipts:
        for group, fields in METRIC_FIELDS.items():
            for field in fields:
                value = receipt.get(field)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    totals[group][field] += value
    graph = totals["graph"]
    looked_up = graph["graph_hits"] + graph["graph_misses"]
    graph["hit_rate"] = graph["graph_hits"] / looked_up if looked_up else None
    spec = totals["speculation"]
    spec["acceptance"] = spec["accepted"] / spec["proposed"] if spec["proposed"] else None
    return totals


def read_receipts(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command")
    diff = sub.add_parser("diff", help="compare two logits dumps")
    diff.add_argument("base")
    diff.add_argument("new")
    diff.add_argument("--top-k", type=int, default=5)
    diff.add_argument("--max-kl", type=float)
    diff.add_argument("--min-top-k", type=float)
    diff.add_argument("--min-top1", type=float)
    diff.add_argument("--rows", action="store_true", help="include per-position rows")
    read = sub.add_parser("metrics", help="sum execution-model receipts (JSON lines)")
    read.add_argument("receipts")
    args = parser.parse_args(argv if argv is None or argv[:1] in (["diff"], ["metrics"])
                             else ["diff", *argv])
    if args.command == "metrics":
        print(json.dumps(metrics(read_receipts(args.receipts)), indent=2))
        return 0
    report = compare(read_rows(args.base), read_rows(args.new), args.top_k)
    failures = gate(report, args.max_kl, args.min_top_k, args.min_top1)
    if not args.rows:
        report.pop("rows")
    report["failures"] = failures
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
