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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp))
