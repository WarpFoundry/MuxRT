"""Check exact layer boundaries and two BF16 workers in one CUDA pool."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from native_auto_layout import run


def verify(binary, large, small, root):
    os.environ["MUXRT_CACHE"] = str(root/"cache")
    for folder, model in (("bf", large), ("small", small)):
        subprocess.run([binary, "import", model, root/folder], check=True, stdout=subprocess.DEVNULL)
    path = root/"joint.json"
    rows = [dict(path=f+"/package", device="gpu", prewarm=False) for f in ("bf", "small")]
    path.write_text(json.dumps(dict(models=rows)))
    catalog = json.loads(subprocess.check_output([binary, "resolve", path]))
    domain, = {catalog["compute_devices"][plan["compute"][0]]["pool_domain"]
               for plan in catalog["plans"]}
    # Placement must account for both workspace and weights before
    # optional upgrades. The same package must return to the normal
    # profile when its exact base peak fits again.
    base, single = json.loads((root/"small/package/muxrt_model.json").read_text())["targets"]["cuda"]
    assert (base["profile"], single["profile"]) == ("resident", "single-copy")
    low = single["resident_mib"]["$device"]
    assert low < 1867
    for budget, profile, resident in [(low+16, "single-copy", low), (1882, "single-copy", low),
                                       (1883, "resident", 1867)]:
        path.write_text(json.dumps(dict(models=rows[1:], memory_limits_mib={domain: budget})))
        selected, = json.loads(subprocess.check_output([binary, "resolve", path]))["plans"]
        assert selected["profile"] == profile
        answers = run(binary, path, {small.name: (None, resident, 16)}, [small.name])
        if budget == low+16:
            baseline = answers
        assert answers == baseline
    path.write_text(json.dumps(dict(models=rows[1:], memory_limits_mib={domain: low+15})))
    failed = subprocess.run([binary, "resolve", path], text=True, capture_output=True)
    assert failed.returncode and f"requires {low+16} MiB" in failed.stderr, failed

    # Each resident plan fits alone. The two together need the smaller
    # profile even with every optional cache disabled.
    for models in (rows, rows[::-1]):
        limit = 8584 + low + 16
        path.write_text(json.dumps(dict(models=models, memory_limits_mib={domain: limit})))
        expected = {large.name: (None, 8568, 16), small.name: (None, low, 16)}
        answers = run(binary, path, expected, [small.name, large.name, small.name])
        assert answers[0] == answers[2] == baseline[0]

    # A one-MiB shortfall must keep the base or last affordable row
    # cache. Compare partial caches with the full-cache reduction order.
    cached = None
    for available, depth, charged in [(317, 0, 0), (318, 14, 318), (635, 27, 613), (636, 28, 636)]:
        path.write_text(json.dumps(dict(models=rows[1:], memory_limits_mib={domain: 1867+16+available})))
        layout = f"row-cache-{depth}" if depth else None
        outputs = run(binary, path, {small.name: (layout, 1867+charged, 16)}, [small.name])
        if depth:
            if cached is not None and outputs != cached:
                raise ValueError("row cache depth changed generated tokens")
            cached = outputs

    # Base peaks include workspaces. The second model's regular cache takes
    # priority over intermediate tiers, independent of declaration order.
    committed = 8568 + 16 + 1867 + 16 + 636
    order = [large.name, small.name]*2
    reference = None
    for depth, extra, models in [(8, 8*72, rows), (7, 8*72-1, rows), (7, 8*72-1, rows[::-1])]:
        limit = committed + extra
        path.write_text(json.dumps(dict(models=models, memory_limits_mib={domain: limit})))
        expected = {large.name: (f"gate-cache-{depth}", 8568 + depth*72, 16),
                    small.name: ("row-cache-28", 2503, 16)}
        outputs = run(binary, path, expected, order)
        if outputs[:2] != outputs[2:] or (reference is not None and outputs != reference):
            raise ValueError("budget changed generated tokens")
        reference = outputs
        print(limit, expected, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("binary", "large", "small"):
        parser.add_argument(name, type=Path)
    with TemporaryDirectory() as folder:
        verify(**vars(parser.parse_args()), root=Path(folder))
