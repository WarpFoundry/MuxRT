"""Compare cold-order and workload-calibrated layouts with both models resident."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import shutil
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


def replay(binary, snapshot, models, reference, counts=(1, 8)):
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
            times.append([issue(model, i) for model, count in zip(models, counts, strict=True)
                          for _ in range(count) for i in (0, 1, 1)])
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("service failed")
    return times


def expected_tiers(large_samples, small_samples, grant, tuned):
    # Independent enumeration for the 16 GiB SM120 fixture. Both base peaks
    # include workspace. The default host leaves 128 MiB outside the pool.
    budget = grant - 128 - 8584 - 1883
    costs = {None: 0, "gate-cache-18": 1296, "gate-cache-30": 2160,
             "gate-cache-36": 2592, "projection-cache-36": 5252, "row-cache-28": 636}
    if not tuned:
        # One upgrade each, followed by the deepest remaining gate tier.
        gates = [r["layout"] for r in large_samples if costs[r["layout"]] + 636 <= budget]
        return [gates[-1], "row-cache-28"]

    def overrun(sample):
        return sum(b["count"] * max(0, b["first_output_us"] + b["remaining_us"] - b["completion_target_us"])
                   for b in sample["batches"] if "completion_target_us" in b)

    pairs = [(overrun(a) + overrun(b), a["total_us"] + b["total_us"],
              costs[a["layout"]] + costs[b["layout"]], [a["layout"], b["layout"]])
             for a, b in product(large_samples, small_samples)]
    return min((p for p in pairs if p[2] <= budget), key=lambda p: p[:3])[3]


def verify(binary, large, small, root, all_tiers=False, small_target_us=None):
    if small_target_us is not None and (not all_tiers or small_target_us <= 0):
        raise ValueError("target requires --all-tiers and a positive duration")
    counts = (2, 1) if all_tiers else (1, 8)
    path = root/"deploy.json"
    batch = root/"batches.json"
    rows, samples = [], {}
    os.environ["MUXRT_CACHE"] = str(root/"cache")
    for key, model, count in (("large", large, counts[0]), ("small", small, counts[1])):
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
    if small_target_us:
        shutil.copytree(root/"cache/layout-timings", root/"target/layout-timings")
        os.environ["MUXRT_CACHE"] = str(root/"target")
        work = workload(counts[1])
        work["batches"][1]["completion_target_us"] = small_target_us
        batch.write_text(json.dumps(work))
        protected = json.loads(subprocess.check_output([binary, "tune", path, batch]))["samples"]
        for sample in protected:
            if sample["batches"][1].get("completion_target_us") != small_target_us:
                raise ValueError("missing calibration target")
    path.write_text(json.dumps(dict(models=rows)))
    reference = {}
    result = dict(samples=samples, runs=[])
    if small_target_us:
        result["target_samples"] = protected
    partial = samples[large.name][1]["layout"] == "gate-cache-16"
    # The tighter budget reproduces the previous two competing allocations.
    # Execute every snapshot with identical physical pressure.
    variants = [("empty", False), ("cache", False)]
    if small_target_us:
        variants = [("cache", False), ("target", False)]
    elif partial and not all_tiers:
        variants.append(("cache", True))
    for cache, shared in variants + variants[::-1]:
        tuned = cache != "empty"
        active = {**samples, small.name: protected} if cache == "target" else samples
        os.environ["MUXRT_CACHE"] = str(root/cache)
        target = 13400 if all_tiers else (12000 if partial and not shared else 12500)
        with pressure(target) as grant:
            cat = json.loads(subprocess.check_output([binary, "resolve", path]))
        selected = {}
        for p in cat["plans"]:
            opts = p["options"]
            model = p["model"]
            layout = opts.get("muxrt_resident_layout")
            selected[model] = layout
            target = next(s for s in active[model] if s["layout"] == layout) if tuned else None
            if opts["muxrt_resolution"].get("layout_timing") != target:
                raise ValueError("unexpected calibration record")
        expected = ([None, "row-cache-28"] if tuned else ["gate-cache-18", None])
        if shared:
            expected = ["gate-cache-16", "row-cache-28"]
        if all_tiers:
            expected = expected_tiers(active[large.name], active[small.name], grant, tuned)
        if not tuned and not partial and not all_tiers:
            depth = (grant - 128 - 8584 - 1883) // 72
            assert 18 <= depth < 36
            expected = [f"gate-cache-{depth}", None]
        if [selected[large.name], selected[small.name]] != expected:
            raise ValueError(f"unexpected layouts under {grant} MiB: {selected}")
        snapshot = root/"resolved.json"
        snapshot.write_text(json.dumps(cat))
        with pressure(13400 if all_tiers else 12500) as free:
            times = replay(binary, snapshot, (large.name, small.name), reference, counts)
        result["runs"].append(dict(tuned=tuned, target_enabled=cache == "target", selected=selected, times_us=times,
                                   resolve_free_mib=grant, run_free_mib=free))
    result["outputs"] = {f"{m}/{i}": sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
                         for (m, i), v in reference.items()}
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("binary", "large", "small"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--all-tiers", action="store_true")
    parser.add_argument("--small-target-us", type=int)
    with TemporaryDirectory() as folder:
        print(json.dumps(verify(**vars(parser.parse_args()), root=Path(folder)), indent=2))
