"""Check a fixed GPU selects the compatible Qwen prefill release through the service and SDK."""

import argparse
import functools
import gzip
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from replays.integration.release_index import QuietHandler
from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


def qualify(args, root):
    registry = root / "registry"
    subprocess.run([sys.executable, ROOT / "src/products/muxrt/tools/publish_index.py", registry,
                    args.guarded, args.suffix], check=True)
    candidates = {}
    for label, row in zip(("guarded", "suffix"), json.loads((registry / "index.json").read_bytes())["releases"],
                          strict=True):
        manifest = json.loads(row["manifest"])
        target = manifest["targets"]["cuda"]
        stages = target["stage_composition"]
        slot = stages["stages"]["prefill"]["forward"]["provider"]
        backing, = stages["providers"][slot]["memory_backings"]
        candidates[label] = dict(slot=slot, backing=backing, estimated_step_ms=target["step_ms"],
                                 revision=row["revision"])
    assert candidates["guarded"]["estimated_step_ms"] < candidates["suffix"]["estimated_step_ms"]
    with ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=registry)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            row = dict(model=manifest["model"], release_index=f"http://127.0.0.1:{server.server_port}/index.json",
                       worker_python=str(args.worker.absolute()), worker_cpus=list(range(8)),
                       outside_pool_mib=1280, prewarm=False)
            dep = root / "deployment.json"
            env = dict(os.environ, MUXRT_CACHE=str(root / "cache"), MUXRT_BIN=str(args.binary.resolve()),
                       MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"))
            dep.write_text(json.dumps(dict(models=[dict(row, revision=candidates["guarded"]["revision"])])))
            failed = subprocess.run([env["MUXRT_BIN"], "resolve", dep], env=env, capture_output=True, text=True)
            assert failed.returncode and "cuda-async-pool" in failed.stderr and "prefill.forward" in failed.stderr
            deployment = dict(models=[row])
            dep.write_text(json.dumps(deployment))
            with gzip.open(args.reference, "rt") as stream:
                ref = next(r for r in map(json.loads, stream) if len(r["input_ids"][0]) == 93)
            request = dict(id="prefill", model=manifest["model"], task="rsi-generate",
                           input=dict(input_ids=ref["input_ids"], output_tokens=12))
            with measured_service(root, deployment, env, binary=args.binary.resolve()) as (sock, digest):
                plan, = call(sock, {"models": True})["plans"]
                assert candidates["suffix"]["revision"] in plan, plan
                service = call(sock, request)["ok"]["token_ids"][0]
                receipt = call(sock, {"instances": True})["instances"][plan]["load_report"]
            output = subprocess.check_output([args.sdk.resolve(), dep, plan], env=env,
                                             input=json.dumps(request) + "\n", text=True)
            sdk = json.loads(output)["ok"]["token_ids"][0]
            assert sdk == service == ref["token_ids"][0][:12]
            assert receipt["stage_bindings"]["prefill"]["forward"] == candidates["suffix"]["slot"]
            return dict(controller_sha256=digest, candidates=candidates, pinned_error=failed.stderr.strip(),
                        selected_plan=plan, bindings=receipt["stage_bindings"], fixed=receipt["fixed_memory"],
                        frozen_id=ref["id"], input_tokens=len(ref["input_ids"][0]), sdk=sdk, service=service)
        finally:
            server.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("guarded", "suffix", "worker", "binary", "sdk", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.output.resolve().parent) as directory:
        result = qualify(args, Path(directory))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
