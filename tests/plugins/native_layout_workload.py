"""Compare cold-order and workload-calibrated layouts with both models resident."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from native_layout_contention import pressure


def workload(scale):
    return dict(batches=[
        dict(count=scale, jobs=[dict(task="generate", input=dict(
            input_ids=[1, 2, 3, 4]*128, max_new_tokens=4))]),
        dict(count=2*scale, jobs=[dict(task="generate", input=dict(
            input_ids=[1, 2, 3, i], max_new_tokens=32)) for i in (4, 5)]),
    ])


def replay(binary, snapshot, models, reference):
    times = []
    with subprocess.Popen([binary, "run", snapshot], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        seq = 0

        def issue(model, index):
            nonlocal seq
            batch = workload(1)["batches"][index]
            jobs = []
            for job in batch["jobs"]:
                jobs.append(dict(job, model=model, trace=True, id=str(seq)))
                seq += 1
            start = perf_counter_ns()
            print(json.dumps(jobs), file=proc.stdin, flush=True)
            rows = [json.loads(proc.stdout.readline()) for _ in jobs]
            elapsed = (perf_counter_ns()-start)//1000
            rows.sort(key=lambda r: int(r["id"]))
            for job, row in zip(jobs, rows, strict=True):
                if job["id"] != row["id"] or len(row["ok"]["token_ids"]) != job["input"]["max_new_tokens"]:
                    raise ValueError("invalid generation")
            outputs = [r["ok"] for r in rows]
            if reference.setdefault((model, index), outputs) != outputs:
                raise ValueError("output changed")
            accepted = min(r["request_accepted_us"] for r in rows)
            ready = max(next(t["finish_us"] for t in r["trace"] if t["tokens"]) for r in rows)
            finish = max(r["trace"][-1]["finish_us"] for r in rows)
            return [elapsed, ready-accepted, finish-ready]

        for model in models:
            for index in (0, 1):
                issue(model, index)
        for _ in range(3):
            times.append([issue(model, i) for model, count in zip(models, (1, 8), strict=True)
                          for _ in range(count) for i in (0, 1, 1)])
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("service failed")
    return times


def verify(binary, large, small, root):
    path = root/"deploy.json"
    batch = root/"batches.json"
    rows, samples = [], {}
    os.environ["MUXRT_CACHE"] = str(root/"cache")
    for key, model, count in (("large", large, 1), ("small", small, 8)):
        subprocess.run([binary, "import", model, root/key], check=True, stdout=subprocess.DEVNULL)
        rows.append(dict(path=key+"/package", device="gpu", prewarm=False))
        path.write_text(json.dumps(dict(models=rows[-1:])))
        batch.write_text(json.dumps(workload(count)))
        measured = json.loads(subprocess.check_output([binary, "tune", path, batch]))["samples"]
        for sample in measured:
            long, short = sample["batches"]
            if [long["batch_width"], short["batch_width"]] != [1, 2]:
                raise ValueError("wrong batch widths")
            for k in ("first_output_us", "remaining_us"):
                if sample[k] != count*(long[k]+2*short[k]):
                    raise ValueError("wrong weighted service time")
        samples[model.name] = measured
    path.write_text(json.dumps(dict(models=rows)))
    reference = {}
    result = dict(samples=samples, runs=[])
    partial = samples[large.name][1]["layout"] == "gate-cache-16"
    # The tighter budget reproduces the previous two competing allocations.
    # Execute every snapshot with identical physical pressure.
    variants = [(False, False), (True, False)]
    if partial:
        variants.append((True, True))
    for tuned, shared in variants + variants[::-1]:
        os.environ["MUXRT_CACHE"] = str(root/("cache" if tuned else "empty"))
        with pressure(12000 if partial and not shared else 12500) as grant:
            cat = json.loads(subprocess.check_output([binary, "resolve", path]))
        selected = {}
        for p in cat["plans"]:
            opts = p["options"]
            model = p["model"]
            layout = opts.get("muxrt_resident_layout")
            selected[model] = layout
            target = next(s for s in samples[model] if s["layout"] == layout)
            if opts["muxrt_resolution"].get("layout_timing") != (target if tuned else None):
                raise ValueError("unexpected calibration record")
        expected = ([None, "row-cache-28"] if tuned else ["gate-cache-18", None])
        if shared:
            expected = ["gate-cache-16", "row-cache-28"]
        if [selected[large.name], selected[small.name]] != expected:
            raise ValueError(f"unexpected layouts under {grant} MiB: {selected}")
        snapshot = root/"resolved.json"
        snapshot.write_text(json.dumps(cat))
        with pressure() as free:
            times = replay(binary, snapshot, (large.name, small.name), reference)
        result["runs"].append(dict(tuned=tuned, selected=selected, times_us=times,
                                   resolve_free_mib=grant, run_free_mib=free))
    result["outputs"] = {f"{m}/{i}": sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
                         for (m, i), v in reference.items()}
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("binary", "large", "small"):
        parser.add_argument(name, type=Path)
    with TemporaryDirectory() as folder:
        print(json.dumps(verify(**vars(parser.parse_args()), root=Path(folder)), indent=2))
