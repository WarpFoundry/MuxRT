"""Check SM120 paired BF16 projection cache budgets without creating a device context."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def verify(worker, bf16, nvfp4):
    profile = json.loads(worker.with_name("plugin.json").read_text())
    profile.pop("bf16_pair_layers", None)
    profile.pop("bf16_gate_cache_layers", None)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"plugin.json"

        def inspect(model, count=None, invalid=False, depths=None):
            cfg = profile if count is None else dict(profile, bf16_pair_layers=count)
            if depths is not None:
                cfg = dict(cfg, bf16_gate_cache_layers=depths)
            path.write_text(json.dumps(cfg))
            result = subprocess.run([worker, "--inspect", model, path], capture_output=True, text=True)
            if invalid:
                if not result.returncode or not any(msg in result.stderr for msg in (
                        "invalid model dimension", "bf16_gate_cache_layers", "cannot combine pinned")):
                    raise ValueError("invalid cache layer count accepted or unexpected error")
                return
            result.check_returncode()
            return json.loads(result.stdout)["target"]

        baseline = inspect(bf16, "off")
        default = inspect(bf16)
        offers = default["worker_options"]["muxrt_resident_layouts"]
        if default["worker_options"].get("bf16_reduction") == "full":
            assert len(offers) == 37
            for n, item in enumerate(offers[:-1], 1):
                manual = inspect(bf16, n)
                expected = manual["resident_mib"]["$device"] - baseline["resident_mib"]["$device"]
                assert item["extra_mib"] == expected and item["id"] == f"gate-cache-{n}"
                assert item.get("intermediate", False) == (n not in (18, 36))
                assert item["requires"] == ["sm_120"]
            offers[:] = [item for item in offers if not item.get("intermediate")]
        if default != inspect(bf16, depths=[18, 36]):
            raise ValueError("default layout policy changed")
        auto = inspect(bf16, depths=[16, 18, 36])
        offered = auto["worker_options"].pop("muxrt_resident_layouts")
        if auto["worker_options"].get("bf16_reduction") == "full":
            extended = offered.pop()
            if extended != dict(id="projection-cache-36", extra_mib=5252, requires=["sm_120"]):
                raise ValueError("incorrect full projection cache budget")
        if not auto["worker_options"]:
            del auto["worker_options"]
        if auto != baseline or [item["id"] for item in offered] != [
                "gate-cache-16", "gate-cache-18", "gate-cache-36"]:
            raise ValueError("automatic profile changed base limits or layout order")
        for n, item in zip((16, 18, 36), offered, strict=True):
            manual = inspect(bf16, n)
            expected = manual["resident_mib"]["$device"] - baseline["resident_mib"]["$device"]
            if item["extra_mib"] != expected or item["requires"] != ["sm_120"]:
                raise ValueError("incorrect layout budget or requirements")
        if baseline["chunk"] != 1024 or baseline["resident_mib"]["$device"] != 8568:
            raise ValueError("expected a full-window BF16 worker")
        for count in (1, 16, 18, 36):
            cached = inspect(bf16, count)
            increase = cached["resident_mib"]["$device"] - baseline["resident_mib"]["$device"]
            # The total grant is rounded up to MiB, including the unchanged workspace.
            size = count*19456*2560//256*388
            if increase not in (size//2**20, (size+2**20-1)//2**20):
                raise ValueError(f"unexpected cache reservation for {count} layers")
            cached["resident_mib"]["$device"] -= increase
            if cached != baseline:
                raise ValueError("cache changed deployment limits")
        for count in (0, -1, 37, True, 1.5, "36"):
            inspect(bf16, count, invalid=True)
        for bad in ([], [0], [-1], [37], [True], [1.5], ["16"], [3, 3], [8, 4], 18, {}, [1]*37):
            inspect(bf16, depths=bad, invalid=True)
        for pin in ("off", 16):
            inspect(bf16, pin, depths=[16], invalid=True)
        limited = inspect(bf16, depths=[1, 7])["worker_options"]["muxrt_resident_layouts"]
        if [item["id"] for item in limited] != ["gate-cache-1", "gate-cache-7"]:
            raise ValueError("unexpected layout above descriptor limit")
        fp = inspect(nvfp4)
        if fp != inspect(nvfp4, depths=[16, 18, 36]):
            raise ValueError("gate profile changed NVFP4 offers")
        if fp["worker_options"]["muxrt_resident_layouts"] != [
                dict(id="fp4-qkv", extra_mib=304, requires=["sm_120"]),
                dict(id="fp4-qkv-striped", extra_mib=987, requires=["sm_120"]),
                dict(id="fp4-qkv-gate", extra_mib=1266, requires=["sm_120"]),
                dict(id="fp4-all", extra_mib=1949, requires=["sm_120"])]:
            raise ValueError("incorrect NVFP4 layout offers")
        if fp["resident_mib"]["$device"] != 4323 or fp != inspect(nvfp4, 36):
            raise ValueError("NVFP4 cache reservation changed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("worker", "bf16", "nvfp4"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    verify(args.worker, args.bf16, args.nvfp4)
