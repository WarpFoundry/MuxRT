"""Compare one greedy plan with its terminal suffix optimization disabled."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from builders.graph.ir import apply_plan
from .graph_batch import jobs, outputs


def replay(args, plan, nodes):
    lengths = list(range(1, 17))
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        dest = Path(tmp)/"deployment"
        apply_plan(args.base, dest, args.worker, plan=plan, batch_size=4)
        raw = subprocess.check_output([args.host.resolve(), "run", dest/"deploy.json"],
            input=jobs(lengths, 17, trace=True), timeout=120,
            env=dict(os.environ, PATH="/nonexistent", MUXRT_CACHE=str(Path(tmp)/"cache"),
                     MUXRT_MEASURE_WORKER_STEPS="bindings", MUXRT_POLICY="round-robin"))
        rows = list(map(json.loads, raw.splitlines()))
        result = outputs(rows, len(lengths), 17)
        work = {name: 0 for name in nodes}
        for row in rows:
            for step in row["trace"]:
                if step["phase"] != "prefill":
                    continue
                ops = step["resources"]["operators"]
                counts = {op["node"]: op["rows"] for op in ops if "node" in op and "rows" in op}
                expected = 1 if "last_rows" in plan else counts[0]
                for name in nodes:
                    actual = counts[int(name[1:])]
                    if actual != expected:
                        raise ValueError(f"unexpected row count for {name}")
                    work[name] += actual
        return result, work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "worker", "base", "plan"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--source", choices=("pt2", "onnx"), required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    control = dict(plan)
    nodes = control.pop("last_rows")
    original, before = replay(args, control, nodes)
    digest, after = replay(args, plan, nodes)
    if digest != original or not nodes or any(after[n] <= 0 or after[n] >= before[n] for n in nodes):
        raise ValueError("changed output or no reduction in terminal rows")
    print(json.dumps(dict(source=args.source, graph_sha256=plan["graph_sha256"],
        weights_sha256=plan["weights_sha256"], output_sha256=digest,
        prefill_rows_before=before, prefill_rows_after=after)))


if __name__ == "__main__":
    main()
