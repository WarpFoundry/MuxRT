"""Check the exit status of a fixed-pool graph worker after EOF and explicit unload."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tests.integration.service import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "worker", "binary", "input", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--peak-mib", required=True, type=int)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        env = dict(os.environ, MUXRT_MODEL_PYTHON=str(args.worker.resolve()),
                   MUXRT_CACHE=str(root/"cache"), MUXRT_CATALOG_TOOL=str(ROOT / "products/muxrt/tools/catalog.py"),
                   OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
        deployment = root/"deployment.json"
        deployment.write_text(json.dumps(dict(models=[dict(path=str(args.package.resolve()), outside_pool_mib=192)])))
        binary = args.binary.resolve()
        catalog = json.loads(subprocess.check_output([binary, "resolve", deployment], env=env))
        plan, = catalog["plans"]
        materialize = dict(plan=plan, worker=catalog["plugins"][plan["plugin"]], root=str(root))
        ready = json.loads(subprocess.check_output([binary, "materialize-worker"], env=env,
                                                   input=json.dumps(materialize).encode()))
        plugin = ready["worker"]
        plan["options"] = ready["options"]
        stages = plan.pop("stage_composition")["stages"]
        plan["stage_bindings"] = {stage: {k: v["provider"] for k,v in slots.items()} for stage,slots in stages.items()}
        device, = plan["compute"]
        commands = [dict(op="hello"), dict(op="prepare_fixed_pool", domain=device, peak_mib=args.peak_mib,
                    outside_pool_mib=plan["fixed_memory"]["outside_pool_mib"]), dict(op="load", plan=plan),
                    dict(op="fixed_ready", peak_mib={device:args.peak_mib}),
                    dict(op="open", request=dict(id="embed", task="embedding", input=json.loads(args.input.read_bytes()))),
                    dict(op="tick", id="embed")]
        reports = []
        for how in ("eof", "unload"):
            frames = commands + ([dict(op="unload")] if how == "unload" else [])
            child = subprocess.run([plugin["program"], *plugin["args"]], env=env | plugin.get("env", {}),
                                   cwd=root, input="".join(json.dumps(f)+"\n" for f in frames), text=True,
                                   capture_output=True, timeout=90)
            replies = [json.loads(line) for line in child.stdout.splitlines()]
            assert len(replies) == len(frames) and all("ok" in r for r in replies), replies[:4]
            assert replies[2]["ok"]["stage_bindings"] == plan["stage_bindings"]
            assert replies[3]["ok"]["peak_mib"] == args.peak_mib
            result = replies[5]["ok"]["output"]
            reports.append(dict(shutdown=how, status=child.returncode,
                                allocator_warning="uncaptured free" in child.stderr,
                                accelerator_error="CUDA error" in child.stderr, usage=result["usage"],
                                output_sha256=sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()))
        args.output.write_text(json.dumps(dict(plan=plan["id"], bindings=plan["stage_bindings"], exits=reports),
                                          indent=2)+"\n")
        assert all(r["status"]==0 and not r["accelerator_error"] for r in reports), reports


if __name__ == "__main__":
    main()
