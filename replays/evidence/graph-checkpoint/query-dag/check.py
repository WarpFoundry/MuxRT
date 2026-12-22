"""Replay the measured plans with prompt splits, full history and slot reuse."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from builders.graph.frontends import LOADERS
from builders.graph.batch import sha
from replays.benchmarks.graph_sessions import exercise

LENGTHS = (1, 15, 16, 17, 31, 32, 33, 47, 48)


def run(host, folder, block, nodes, history, narrow):
    env = dict(os.environ, MUXRT_CACHE=str(folder/"cache"), MUXRT_MEASURE_WORKER_STEPS="bindings")
    jobs = [dict(id=str(n), model="graph", task="forward", trace=True,
                 input=dict(token_ids=list(range(n)), max_new_tokens=16, prefill_rows=block))
            for n in LENGTHS]
    data = "".join(json.dumps(job)+"\n" for job in jobs)
    raw = subprocess.check_output([host, "run", folder/"deploy.json"], env=env, input=data, text=True, timeout=60)
    replies = {int(r["id"]): r for r in map(json.loads, raw.splitlines())}
    assert set(replies) == set(LENGTHS)
    rows, tokens = {}, {}
    for n, reply in replies.items():
        tokens[n] = reply["ok"]["token_ids"]
        assert len(tokens[n]) == 16
        consumed = 0
        rows[n] = 0
        for step in reply["trace"]:
            if step["phase"] != "prefill":
                continue
            ops = {op["node"]: op for op in step["resources"]["operators"] if "node" in op}
            count = min(block, n-consumed)
            consumed += count
            for writer in history:
                assert ops[int(writer[1:])]["rows"] == count
            for i in nodes:
                assert ops[i]["rows"] == (1 if narrow else count)
                assert ops[i]["rhs_pages"] == (consumed+15)//16
                rows[n] += ops[i]["rows"]
        assert consumed == n
    return tokens, rows


def audit(host, worker, root):
    trials = json.loads((root/"race/competition/trials.json").read_bytes())
    plans = trials["plans"]
    output = {}
    for ext in (".pt2", ".onnx"):
        graph = LOADERS[ext](root/("decoder"+ext))
        readers = [i for i, node in enumerate(graph.nodes) if node["op"] == "causal_sdpa"]
        assert len(readers) >= 2
        with TemporaryDirectory() as tmp:
            results = {}
            for key in ("original", "terminal_query_dag"):
                plan = plans[key]
                folder = Path(tmp)/key
                graph.package(folder, worker, plan=plan)
                for block in (16, 64):
                    ids, rows = run(host, folder, block, readers, plan["history"], key != "original")
                    if results:
                        assert ids == results["ids"]
                    results.update(ids=ids)
                    results[f"{key}_{block}"] = rows
                multi = Path(tmp)/(key+"-multi")
                graph.package(multi, worker, plan=plan, batch_size=2, max_sessions=3)
                service = exercise(host, multi)
                if "sessions" in results:
                    assert results["sessions"] == service["isolated_ids"]
                results["sessions"] = service["isolated_ids"]
            if output:
                assert results == output[".pt2"]
            output[ext] = results
    return output


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    host, worker = root/"bin/muxrt", root/"libexec/muxrt-graph/worker"
    report = dict(host=sha(host), worker=sha(worker))
    for name in ("SharedHistory", "ForkJoin"):
        report[name] = audit(host, worker, root/name)
    print(json.dumps(report))
