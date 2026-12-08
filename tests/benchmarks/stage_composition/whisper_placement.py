"""Replay an unchanged Whisper worker with one eligible and one incompatible profile."""

import argparse
from copy import deepcopy
from functools import partial
import gzip
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


def trial(package, wav, worker, binary):
    with gzip.open(ROOT / "tests/evidence/stage-composition/mixed/coincident/current.json.gz", "rt") as ref:
        frozen = json.load(ref)[0]
    baseline = json.loads((EVIDENCE / "reference.json").read_text())
    _, speech, _, _ = requests(wav, baseline)
    with TemporaryDirectory(dir=package.parent) as directory:
        root = Path(directory)
        fallback = root / "local"
        shutil.copytree(package, fallback, copy_function=os.link)
        manifest = fallback / "muxrt_model.json"
        spec = json.loads(manifest.read_text())
        target = spec["targets"]["cuda"]
        wrong = deepcopy(target)
        composition = wrong["stage_composition"]
        slot = composition["stages"]["encode"]["forward"]
        composition["providers"][slot["provider"]]["offers"]["version"] += 1
        spec["targets"]["cuda"] = [dict(wrong, profile="wrong"), dict(target, profile="healthy")]
        # The copy uses hard links for immutable weights and worker files.
        manifest.unlink()
        manifest.write_text(json.dumps(spec))
        remote = root / "remote"
        remote.mkdir()
        (remote / "run").write_text("incompatible provider")
        stub = dict(abi=1, model=spec["model"], tasks=["asr"], files=["run"], targets={
            "cuda": dict(native_worker="run", stage_composition=composition,
                         resident_mib={}, work_mib={}, session_mib={})})
        (remote / "muxrt_model.json").write_text(json.dumps(stub))
        index = root / "index"
        subprocess.run([sys.executable, ROOT / "products/muxrt/tools/publish_index.py", index, remote], check=True)
        paths = []

        class Handler(SimpleHTTPRequestHandler):
            def do_GET(self):
                paths.append(self.path)
                super().do_GET()

            def log_message(self, *args):
                pass

        env = dict(os.environ, MUXRT_BIN=str(binary), MUXRT_MODEL_PYTHON=str(worker),
                   MUXRT_CATALOG_TOOL=str(ROOT / "products/muxrt/tools/catalog.py"), MUXRT_CACHE=str(root / "cache"))
        rows = {}
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=index)) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/index.json"
                for mode, row in [
                    ("local", dict(path=str(fallback))),
                    ("cloud", dict(model=spec["model"], release_index=url,
                                   fallback_package=str(fallback), fallback_python=str(worker))),
                ]:
                    config = dict(models=[dict(row, outside_pool_mib=192, prewarm=False)])
                    dep = root / "deployment.json"
                    dep.write_text(json.dumps(config))
                    catalog = json.loads(subprocess.check_output([binary, "resolve", dep], env=env))
                    plan, = catalog["plans"]
                    assert plan["profile"] == "healthy"
                    if mode == "cloud":
                        assert plan["options"]["muxrt_resolution"]["route"] == "fallback"
                    with serve(root, config, env, binary=binary) as sock:
                        reply = call(sock, speech)["ok"]
                        state = call(sock, {"instances": True})["instances"][plan["id"]]
                        selected = state["load_report"]["stage_bindings"]
                        assert selected == next(v for v in frozen["stage_bindings"].values() if "decode" in v)
                        assert reply["token_ids"] == frozen["final_tokens"]
                        assert reply["text"] == frozen["transcript"]
                        assert "error" not in call(sock, {"stop_model": plan["id"]})
                        wait_for_state(sock, plan["id"], lambda r: r["state"] == "unloaded")
                    rows[mode] = dict(plan=plan["id"], profile=plan["profile"], stages=selected,
                                      resolution=plan["options"].get("muxrt_resolution"),
                                      fixed_memory=plan["fixed_memory"], token_ids=reply["token_ids"],
                                      transcript=reply["text"])
            finally:
                server.shutdown()
                thread.join()
        assert paths and set(paths) == {"/index.json"}, paths
        return dict(runs=rows, remote_requests=paths, audio_sha256=baseline["asr"]["audio_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "wav", "worker", "binary", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    result = trial(args.package.resolve(), args.wav.resolve(), args.worker.absolute(), args.binary.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
