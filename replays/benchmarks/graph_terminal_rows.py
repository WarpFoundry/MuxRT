"""Compare one greedy plan with its terminal suffix optimization disabled."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from builders.graph.ir import apply_plan
from builders.graph.batch import digest as fingerprint
from .graph_batch import jobs, outputs


def replay(args, plan, nodes):
    lengths = list(range(1, 17))
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        dest = Path(tmp)/"deployment"
        apply_plan(args.base, dest, args.worker, plan=plan, batch_size=4)
        target = json.loads((dest/"package/muxrt_model.json").read_bytes())["targets"]["cuda"]
        phase = target["execution_plan"]["tasks"]["forward"]["phases"]["prefill"]
        live = {node["id"] for node in phase["nodes"]}
        # A fused gate may have fewer physical operators than logical nodes.
        nodes = [name for name in nodes if name in live]
        requests = list(map(json.loads, jobs(lengths, 17, trace=True).splitlines()))
        for request in requests:
            request["input"]["trace_top_scores"] = True
        wire = "".join(json.dumps(req)+"\n" for req in requests).encode()
        raw = subprocess.check_output([args.host.resolve(), "run", dest/"deploy.json"],
            input=wire, timeout=120,
            env=dict(os.environ, PATH="/nonexistent", MUXRT_CACHE=str(Path(tmp)/"cache"),
                     MUXRT_MEASURE_WORKER_STEPS="bindings", MUXRT_POLICY="round-robin"))
        rows = list(map(json.loads, raw.splitlines()))
        result = outputs(rows, len(lengths), 17)
        work = {name: 0 for name in nodes}
        scores = {}
        for row in rows:
            samples = [op for step in row["trace"] for op in step["resources"]["operators"]
                       if "top_scores" in op]
            start = lengths[int(row["id"])]-1
            samples = [op for op in samples if op["position"] >= start]
            if (len(samples) != 17
                    or any(op["position"] != start+i or len(op["top_scores"]) != 8
                           or op["top_scores"][0][0] != row["ok"]["token_ids"][i]
                           for i, op in enumerate(samples))):
                raise ValueError("inconsistent score trace")
            scores[row["id"]] = samples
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
        return result, work, scores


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
    original, before, reference = replay(args, control, nodes)
    digest, after, scores = replay(args, plan, nodes)
    if (digest != original or not before or before.keys() != after.keys()
            or any(after[n] <= 0 or after[n] >= before[n] for n in before)):
        raise ValueError("changed output or no reduction in terminal rows")
    print(json.dumps(dict(source=args.source, graph_sha256=plan["graph_sha256"],
        weights_sha256=plan["weights_sha256"], output_sha256=digest,
        top_scores_before=fingerprint(reference), top_scores_after=fingerprint(scores),
        changed_steps=sum(a != b for k in scores for a, b in zip(reference[k], scores[k], strict=True)),
        steps=sum(map(len, scores.values())), prefill_rows_before=before, prefill_rows_after=after)))


if __name__ == "__main__":
    main()
