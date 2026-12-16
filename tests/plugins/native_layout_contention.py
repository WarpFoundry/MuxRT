"""Exercise two calibrated BF16 packages under real SM120 memory pressure."""
from argparse import ArgumentParser
from contextlib import contextmanager
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from native_auto_layout import run


def check(status):
    if status:
        raise RuntimeError(f"CUDA runtime error {status}")


@contextmanager
def pressure(target=12500):
    cuda = c.CDLL("libcudart.so.13")
    free, total, ptr = c.c_size_t(), c.c_size_t(), c.c_void_p()

    def available():
        check(cuda.cudaMemGetInfo(c.byref(free), c.byref(total)))
        return free.value // 2**20

    # A service can exit before its CUDA worker has released the device.
    deadline = monotonic() + 10
    previous = available()
    while True:
        sleep(0.3)
        idle = available()
        if idle >= 14500 and idle == previous:
            break
        if monotonic() >= deadline:
            raise RuntimeError(f"expected stable idle device memory, got {idle} MiB")
        previous = idle
    alloc = idle - target
    if not 0 < alloc < 4500:
        raise RuntimeError("expected an idle 16 GiB card")
    check(cuda.cudaMalloc(c.byref(ptr), c.c_size_t(alloc * 2**20)))
    try:
        yield available()
    finally:
        check(cuda.cudaFree(ptr))


def verify(binary, large, small, root):
    os.environ["MUXRT_CACHE"] = str(root/"cache")
    batch = root/"batch.json"
    batch.write_text(json.dumps([
        dict(task="generate", input=dict(input_ids=[1, 2, 3, i], max_new_tokens=32))
        for i in (4, 5)
    ]))
    rows, samples, savings = [], {}, []
    path = root/"test.json"
    for key, model in (("bf", large), ("small", small)):
        subprocess.run([binary, "import", model, root/key], check=True, stdout=subprocess.DEVNULL)
        rows.append(dict(path=key+"/package", device="gpu", prewarm=False))
        path.write_text(json.dumps(dict(models=rows[-1:])))
        measured = json.loads(subprocess.check_output([binary, "tune", path, batch]))["samples"]
        samples[key] = measured
        savings.append(measured[0]["total_us"] - measured[1]["total_us"])
    if min(savings) <= 0:
        raise RuntimeError("both first upgrades must improve calibration to exercise contention")

    # Keep the original one-upgrade test when a cheaper tier becomes available.
    partial = samples["bf"][1]["layout"] == "gate-cache-16"
    with pressure(12000 if partial else 12500) as free:
        result = dict(samples=samples, free_mib=free, runs=[])
        a, b = large.name, small.name
        reference = None
        for calibrated, reverse in ((False, True), (True, True), (True, False)):
            os.environ["MUXRT_CACHE"] = str(root/("cache" if calibrated else "empty"))
            path.write_text(json.dumps(dict(models=rows[::-1] if reverse else rows)))
            large_wins = calibrated and savings[0] > savings[1]
            large_layout = ("gate-cache-18", 9864, 16)
            if partial and samples["bf"][2]["total_us"] >= samples["bf"][1]["total_us"]:
                large_layout = ("gate-cache-16", 9720, 16)
            expected = ({a: large_layout, b: (None, 1867, 16)} if large_wins
                        else {a: (None, 8568, 16), b: ("row-cache-28", 2503, 16)})
            if not calibrated and not partial:
                depth = (free - 128 - 8584 - 2519) // 72
                assert 0 < depth < 18
                expected[a] = (f"gate-cache-{depth}", 8568 + depth*72, 16)
            tokens = run(binary, path, expected, [a, b, a, b])
            snapshot = json.loads(path.with_suffix(".resolved.json").read_text())
            selected = {}
            for plan in snapshot["plans"]:
                opts = plan["options"]
                layout = opts.get("muxrt_resident_layout")
                selected[plan["model"]] = layout
                timing = opts["muxrt_resolution"].get("layout_timing")
                key = "bf" if plan["model"] == a else "small"
                target = next(row for row in samples[key] if row["layout"] == layout) if calibrated else None
                if timing != target:
                    raise ValueError("unexpected calibration record")
            if reference is None:
                reference = tokens
            if tokens != reference or tokens[:2] != tokens[2:]:
                raise ValueError("co-resident outputs changed")
            result["runs"].append(dict(calibrated=calibrated, small_first=reverse,
                                       selected=selected, tokens=tokens))
        return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("binary", "large", "small"):
        parser.add_argument(name, type=Path)
    with TemporaryDirectory() as folder:
        print(json.dumps(verify(**vars(parser.parse_args()), root=Path(folder)), indent=2))
