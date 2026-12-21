"""Measure the same two decoder requests on one host with one or two CUDA workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Barrier
from time import perf_counter_ns

from builders.graph.batch import hardware, plan_digest, sha
from .graph_group import call, serving


def cuda_processes():
    rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                    "--format=csv,noheader,nounits"], text=True)
    return {int(pid): mib for pid, mib in (row.split(",") for row in rows.splitlines())}


def memory(proc, expected):
    result = {}
    for pid, mib in cuda_processes().items():
        try:
            if os.getpgid(pid) == proc.pid:
                result[pid] = int(mib)
        except ProcessLookupError:
            continue
    if len(result) != expected:
        raise RuntimeError(f"found {len(result)} of {expected} live CUDA workers")
    return result


def prepare(host, group, sources, root):
    package = group/"package"
    manifest = json.loads((package/"muxrt_model.json").read_bytes())
    tasks = manifest["tasks"]
    models = []
    graphs = {}
    for i, (source, task) in enumerate(zip(sources, tasks, strict=True)):
        folder = root/str(i)
        folder.mkdir()
        desc = json.loads((source/"package/muxrt_model.json").read_bytes())
        target = desc["targets"]["cuda"]
        item = dict(task=task, graph=target["worker_options"]["graph"],
                    execution_plan=target["execution_plan"], state_spec=target["state_spec"])
        if item != manifest["targets"]["cuda"]["worker_options"]["resident_graphs"][i]:
            raise ValueError("different grouped decoder")
        graphs[task] = plan_digest(desc)
        desc["model"] = task
        (folder/"muxrt_model.json").write_text(json.dumps(desc, sort_keys=True))
        shutil.copy2(package/"worker", folder/"worker")
        (folder/"weights.bin").symlink_to((source/"package/weights.bin").resolve())
        models.append(dict(path=str(folder), device="gpu", prewarm=False))
    separate = root/"deploy.json"
    separate.write_text(json.dumps(dict(models=models)))
    deployments = [separate, group/"deploy.json"]
    binding = []
    for deploy in deployments:
        plans = json.loads(subprocess.check_output([host, "resolve", deploy]))["plans"]
        rows = {}
        for plan in plans:
            device, = plan["compute"]
            peak = sum(plan[k+"_mib"][device] for k in ("resident", "work"))
            peak += plan["session_mib"][device]*plan["max_sessions"]
            rows[plan["model"]] = dict(reserved_mib=peak, sessions=plan["max_sessions"],
                                       files={k: v["sha256"] for k, v in plan["release"].items()})
        binding.append(rows)
    return tasks, deployments, binding, graphs


def trial(host, deploy, tasks, shared, length, count):
    with serving(host, deploy) as (sock, proc), ThreadPoolExecutor(2) as pool:
        def pair(i):
            barrier = Barrier(2, timeout=10)

            def request(task):
                req = dict(id=f"{task}-{i}", model="graph-group" if shared else task,
                           task=task if shared else "forward", trace=True,
                           input=dict(token_ids=list(range(1024, 1024+length)), max_new_tokens=17))
                barrier.wait()
                begin = perf_counter_ns()
                r = call(sock, req)
                end = perf_counter_ns()
                if "ok" not in r:
                    raise ValueError(str(r)[:250])
                return begin, end, dict(ids=r["ok"]["token_ids"], elapsed_ns=end-begin,
                                       steps=[[s["turn"], s["dispatch_us"], s["finish_us"]] for s in r["trace"]])
            order = tasks[::-1] if i % 2 else tasks
            results = list(pool.map(request, order))
            duration = max(r[1] for r in results)-min(r[0] for r in results)
            return dict(elapsed_ns=duration, responses={t: r[2] for t, r in zip(order, results, strict=True)})

        for i in range(-4, 0):
            pair(i)
        before = memory(proc, 1 if shared else 2)
        samples = [pair(i) for i in range(count)]
        after = memory(proc, len(before))
        if before.keys() != after.keys():
            raise RuntimeError("CUDA worker restarted")
        return dict(shared=shared, before_mib=sorted(before.values()), after_mib=sorted(after.values()),
                    samples=samples)


def run(host, group, sources, length, count):
    if count < 32 or count % 2:
        raise ValueError("use at least 32 pairs and an even request order split")
    with tempfile.TemporaryDirectory() as tmp:
        tasks, deployments, plans, graphs = prepare(host, group, sources, Path(tmp))
        trials = [trial(host, deployments[shared], tasks, shared, length, count)
                  for shared in (False, True, True, False)]
        return dict(hardware=hardware(), host_sha256=sha(host), length=length, token_start=1024,
                    tasks=tasks, plans=plans, graphs=graphs, trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("group", type=Path)
    parser.add_argument("sources", nargs=2, type=Path)
    parser.add_argument("--length", type=int, choices=(32, 64), required=True)
    parser.add_argument("--pairs", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(run(args.host, args.group, args.sources, args.length, args.pairs), separators=(",", ":")))
