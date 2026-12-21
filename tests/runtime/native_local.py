"""A local native release must resolve without a catalog adapter or GPU driver."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from tests.harness import binaries


def trial(root):
    inventory = root / "inventory"
    queue = dict(provider="fixture", device_class="gpu", ready=True,
                 features=[], memory_domains=["test:0", "cpu:0"])
    report = dict(devices={"test:0": 2048, "cpu:0": 4096}, compute_devices={"test:0": queue})
    inventory.write_text(f"#!/bin/sh\necho '{json.dumps(report)}'\n")
    inventory.chmod(0o755)
    (root / "timeout").symlink_to(shutil.which("timeout"))
    env = dict(PATH=str(root), MUXRT_DEVICE_INVENTORY=str(inventory), MUXRT_CACHE=str(root / "cache"))
    folder = root / "model"
    folder.mkdir()
    (folder / "worker").write_bytes(b"unexecuted fixture")
    target = dict(native_worker="worker", resident_mib={"$device": 1}, work_mib={}, session_mib={})
    manifest = dict(abi=1, model="local", tasks=["read"], files=["worker"], targets={"fixture": target})
    (folder / "muxrt_model.json").write_text(json.dumps(manifest))
    deployment = root / "deployment.json"

    def resolve(**fields):
        row = dict(path="model", prewarm=False, **fields)
        deployment.write_text(json.dumps(dict(models=[row], step_slice_ms=12)))
        return subprocess.run([binaries.muxrt(), "resolve", deployment], env=env, text=True,
                              capture_output=True, timeout=10)

    initial = resolve()
    assert not initial.returncode, initial.stderr
    catalog = json.loads(initial.stdout)
    plan, = catalog["plans"]
    assert catalog["step_slice_ms"] == 12 and not catalog.get("prewarm")
    original = json.loads(deployment.read_bytes())
    for turns in (1, 16, 17, False, 0):
        profile = dict(turns=turns, cpu_placement="compact")
        deployment.write_text(json.dumps(dict(original, direct_stream=profile)))
        result = subprocess.run([binaries.muxrt(), "resolve", deployment], env=env, text=True,
                                capture_output=True, timeout=10)
        if type(turns) is int and turns in (1, 16):
            assert not result.returncode and json.loads(result.stdout)["direct_stream"] == profile
        else:
            assert result.returncode
    deployment.write_text(json.dumps(original))
    assert plan["model"] == "local" and plan["resident_mib"] == {"test:0": 1}
    assert catalog["plugins"][plan["plugin"]]["program"] == "@release/worker"
    assert plan["release"]["worker"]["executable"]
    revision = plan["options"]["revision"]
    (folder / "worker").write_bytes(b"replacement")
    stale = resolve(revision=revision)
    assert stale.returncode and "no compatible optimized release" in stale.stderr, stale
    assert json.loads(resolve().stdout)["plans"][0]["options"]["revision"] != revision
    assert "model name differs" in resolve(model="other").stderr
    assert resolve(release_index="https://example.invalid/index").returncode
    # A worker may charge host memory as well as the accelerator pool.
    # Capacity on either domain can rule out the lowest-latency plan.
    fast = dict(target, profile="fast", step_ms=1, resident_mib={"cpu:0": 4097})
    compact = dict(target, profile="compact", step_ms=2)
    manifest["targets"]["fixture"] = [fast, compact]
    (folder / "muxrt_model.json").write_text(json.dumps(manifest))
    assert json.loads(resolve().stdout)["plans"][0]["profile"] == "compact"
    pinned = resolve(profile="fast")
    assert pinned.returncode and "4097 MiB on cpu:0" in pinned.stderr, pinned
    fallback = root / "fallback"
    shutil.copytree(folder, fallback)
    manifest["targets"]["fixture"] = [fast]
    (folder / "muxrt_model.json").write_text(json.dumps(manifest))
    result = resolve(fallback_package="fallback")
    assert not result.returncode, result.stderr
    fallback_plan, = json.loads(result.stdout)["plans"]
    assert fallback_plan["profile"] == "compact"
    assert fallback_plan["options"]["muxrt_resolution"]["route"] == "fallback"
    # The explicit adapter still owns deployments when configured.
    env["MUXRT_CATALOG_TOOL"] = str(root / "no-adapter")
    assert "start local catalog adapter" in resolve().stderr


def joint(root):
    # Both fast profiles fit individually. Keeping the second saves more
    # latency. A greedy choice for the first leaves no room for the second.
    packages = []
    for name, compact_cost, compact_time in (("a", 700, 3), ("b", 900, 10)):
        folder = root / name
        folder.mkdir()
        (folder / "worker").write_bytes(b"fixture")

        def target(profile, resident, step):
            return dict(profile=profile, native_worker="worker", step_ms=step,
                        resident_mib={"test:0": resident}, work_mib={}, session_mib={})

        targets = [target("fast", 1300, 1), target("compact", compact_cost, compact_time)]
        manifest = dict(abi=1, model=name, tasks=["read"], files=["worker"], targets={"fixture": targets})
        (folder / "muxrt_model.json").write_text(json.dumps(manifest))
        packages.append(dict(path=name))

    def profiles(rows, evict=False):
        deployment = root / "joint.json"
        deployment.write_text(json.dumps(dict(models=rows, evict_idle_fixed=evict)))
        env = dict(PATH=str(root), MUXRT_DEVICE_INVENTORY=str(root / "inventory"), MUXRT_CACHE=str(root / "cache"))
        result = json.loads(subprocess.check_output([binaries.muxrt(), "resolve", deployment], env=env))
        assert [plan["model"] for plan in result["plans"]] == [row["path"] for row in rows]
        assert result["prewarm"] == [p["id"] for p, row in zip(result["plans"], rows) if row.get("prewarm", True)]
        for plan, row in zip(result["plans"], rows):
            joint = plan["options"]["muxrt_resolution"].get("joint_selection")
            if plan["profile"] == "compact" and "profile" not in row:
                assert joint["independent_peak_mib"]["test:0"] == 1300
                assert joint["selected_peak_mib"]["test:0"] == plan["resident_mib"]["test:0"]
            else:
                assert joint is None
        return {p["model"]: p["profile"] for p in result["plans"]}

    a, b = packages
    expected = {"a": "compact", "b": "fast"}
    assert profiles(packages) == profiles([b, a]) == expected
    assert profiles([a, dict(b, prewarm=False)]) == expected
    assert profiles(packages, evict=True) == expected
    assert profiles([a, dict(b, prewarm=False)], evict=True) == {"a": "fast", "b": "fast"}
    assert profiles([a, dict(b, profile="compact")]) == {"a": "compact", "b": "compact"}
    # Preserve existing admission behavior if the pins cannot coexist.
    assert profiles([dict(a, profile="fast"), b]) == {"a": "fast", "b": "fast"}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp))
        joint(Path(tmp))
