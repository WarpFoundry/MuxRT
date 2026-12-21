"""Alternate independent CUDA graph sessions under one or two fixed worker processes."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import select
import subprocess
from time import perf_counter_ns

from builders.graph.batch import inspect_decoder, sha
from builders.graph.device import hardware


def resolve(host, folder, length, decode):
    width, info, manifest = inspect_decoder(folder, length)
    graph = manifest["targets"]["cuda"]["worker_options"]["graph"]
    if width != 1 or length > graph["prefix"]["prefill_rows"] or 1024+length > graph["nodes"][-1]["shape"][1]:
        raise ValueError("expected a single-block prompt on a serial decoder")
    deploy = folder/"deploy.json"
    plan, = json.loads(subprocess.check_output([host, "resolve", deploy]))["plans"]
    domain, = plan["compute"]
    plan["options"]["entry"] = str((folder/"package/muxrt_model.json").resolve())
    if plan["release"]["weights.bin"]["sha256"] != info["weights_sha256"]:
        raise ValueError("weight mismatch")
    prompt = list(range(1024, 1024+length))
    request = dict(id="ref", model="graph", task="forward", input=dict(token_ids=prompt, max_new_tokens=decode+1))
    ids = json.loads(subprocess.check_output([host, "run", deploy], input=json.dumps(request).encode()))["ok"]["token_ids"]
    # Restrict context sharing to the fixed graph builder budget. It
    # includes one 192 MiB CUDA context allowance per serial deployment.
    weight_mib = ((folder/"package/weights.bin").stat().st_size + (1 << 20)-1) >> 20
    if (plan["resident_mib"][domain] != weight_mib+448 or plan["fixed_memory"]["outside_pool_mib"] != 192
            or any(plan.get(k) for k in ("load_work_mib", "batch_work_mib", "cache_growth_mib", "batch_resident_mib"))):
        raise ValueError("expected the fixed graph memory policy")
    peak = sum(plan[key][domain] for key in ("resident_mib", "session_mib", "work_mib"))
    return plan, dict(**info, peak_mib=peak, outside_mib=plan["fixed_memory"]["outside_pool_mib"],
                      manifest_sha256=sha(folder/"package/muxrt_model.json"), vocab=graph["nodes"][-1]["shape"][1], ids=ids)


class Worker:
    def __init__(self, stack, binary, plans, identities, credit):
        self.proc = stack.enter_context(subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE))
        self.domain, = next(iter(plans.values()))["compute"]
        self.peak = sum(identities[key]["peak_mib"] for key in plans) - credit
        outside = sum(identities[key]["outside_mib"] for key in plans)
        self.call(op="prepare_fixed_pool", domain=self.domain, peak_mib=self.peak, outside_pool_mib=outside)
        self.call(op="load", plan=dict(options=dict(entry="resident", children=plans)))

    def call(self, **cmd):
        self.proc.stdin.write((json.dumps(cmd)+"\n").encode())
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout], [], [], 60)[0]:
            self.proc.kill()
            raise TimeoutError("native worker")
        reply = json.loads(self.proc.stdout.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["ok"]

    def receipt(self):
        return self.call(op="fixed_ready", peak_mib={self.domain: self.peak})


def run_pair(workers, identities, length, decode, order, cancel=False):
    inputs = dict(token_ids=list(range(1024, 1024+length)), max_new_tokens=decode+1)
    outputs = {}
    samples = {key: [] for key in order}
    start = perf_counter_ns()
    for step in range(decode+1):
        for key in order:
            if cancel and step and key == order[0]:
                continue
            begin = perf_counter_ns()
            if step == 0:
                progress = workers[key].call(op="open_tick", request=dict(task=key, id=key, input=inputs))
            else:
                progress = workers[key].call(op="tick", id=key)
            samples[key].append(perf_counter_ns()-begin)
            if progress["phase"] != ("decode" if step else "prefill"):
                raise ValueError("unexpected phase")
            if (step == decode) != ("output" in progress):
                raise ValueError("unexpected completion")
            if step == decode:
                outputs[key] = progress["output"]["token_ids"]
                if outputs[key] != identities[key]["ids"]:
                    raise ValueError("interleaving changed generation")
        if cancel and step == 0:
            key = order[0]
            try:
                workers[key].call(op="open", request=dict(task=key, id="other", input=inputs))
            except RuntimeError as exc:
                if str(exc) != "resident slot busy":
                    raise
            else:
                raise ValueError("slot admitted a second session")
            workers[key].call(op="cancel", id=key)
    return dict(order=order, steps_ns=samples, elapsed_ns=perf_counter_ns()-start, ids=outputs)


def trial(binary, plans, identities, length, decode, shared, pairs, credit):
    with ExitStack() as stack:
        groups = [plans] if shared else [{key: plan} for key, plan in plans.items()]
        handles, workers = [], {}
        for group in groups:
            handle = Worker(stack, binary, group, identities, credit if shared else 0)
            handles.append(handle)
            workers.update(dict.fromkeys(group, handle))
        survivors = {order[0]: run_pair(workers, identities, length, decode, order, cancel=True)["ids"]
                     for order in ("ab", "ba")}
        rows = []
        for i in range(-4, pairs):
            row = run_pair(workers, identities, length, decode, "ba" if i % 2 else "ab")
            if i >= 0:
                rows.append(row)
        receipts = [handle.receipt() for handle in handles]
        for handle in handles:
            handle.call(op="unload")
        return dict(shared=shared, samples=rows, receipts=receipts, survivors=survivors)


def capture(host, binary, folders, length, decode, pairs, share_context):
    if not 1 <= decode <= 16 or length < 1 or pairs < 4 or pairs % 2:
        raise ValueError("invalid trial size")
    plans, identities = {}, {}
    for key, folder in zip("ab", folders, strict=True):
        plans[key], identities[key] = resolve(host, folder, length, decode)
    if (plans["a"]["compute"] != plans["b"]["compute"] or
            identities["a"]["weights_sha256"] == identities["b"]["weights_sha256"]):
        raise ValueError("expected distinct models on one GPU")
    credit = 192 if share_context else 0
    trials = [trial(binary, plans, identities, length, decode, shared, pairs, credit)
              for shared in (False, True, True, False)]
    return dict(task="resident-graph-abba", hardware=hardware(host), host_sha256=sha(host),
                probe_sha256=sha(binary), models=identities, length=length, token_start=1024,
                decode=decode, trials=trials, credit_mib=credit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folders", type=Path, nargs=2)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--decode", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--share-context", action="store_true",
                        help="charge the graph context allowance once in the shared process")
    args = parser.parse_args()
    for key in ("MUXRT_MEASURE_WORKER_STEPS", "CUDA_INJECTION64_PATH", "MUXRT_GRAPH_TUNING_SCOPE"):
        os.environ.pop(key, None)
    os.environ["MUXRT_GRAPH_TUNING"] = "off"
    print(json.dumps(capture(**vars(args)), indent=2, allow_nan=False))
