"""Replace a cloud Whisper release under unchanged deployment intent and fixed grants."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


def replay(args):
    _, speech, _, _ = requests(args.wav, json.loads((EVIDENCE / "reference.json").read_text()))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        index = root / "index"
        index.mkdir()
        class Handler(SimpleHTTPRequestHandler):
            def log_message(self, *args):
                pass
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=index)) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                config = dict(models=[dict(model="whisper-tiny", release_index=f"http://127.0.0.1:{server.server_port}/index.json",
                                           prewarm=False)])
                deployment = root / "deployment.json"
                deployment.write_text(json.dumps(config))
                env = dict(os.environ, MUXRT_CATALOG_TOOL=str(ROOT / "products/muxrt/tools/catalog.py"), MUXRT_CACHE=str(root / "cache"),
                           MUXRT_MODEL_PYTHON=str(args.worker.absolute()), MUXRT_BIN=str(args.binary.resolve()),
                           HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4")
                rows = []
                for package in (args.whole, args.split):
                    declaration = json.loads((package / "muxrt_model.json").read_text())
                    expected = declaration["targets"]["cuda"].get("outside_pool_mib", 192)
                    subprocess.run([sys.executable, ROOT / "products/muxrt/tools/publish_index.py", index, package.resolve()], check=True)
                    retained = None
                    if rows:
                        # The selector prefers a complete cached release when neither publishes a cost.
                        before = json.loads(subprocess.check_output([args.binary, "resolve", deployment], env=env))
                        retained = before["plans"][0]["id"]
                        assert retained == rows[0]["plan"]
                        revision = json.loads((index / "index.json").read_text())["releases"][0]["revision"]
                        preload = dict(models=[dict(config["models"][0], revision=revision)])
                        with serve(root, preload, env, binary=args.binary.resolve()) as sock:
                            loaded = call(sock, speech)
                            assert loaded["ok"] == rows[0]["output"]
                    cfg = json.loads(subprocess.check_output([args.binary, "resolve", deployment], env=env))
                    plan, = cfg["plans"]
                    assert plan["fixed_memory"]["outside_pool_mib"] == expected, plan
                    with serve(root, config, env, binary=args.binary.resolve()) as sock:
                        call(sock, {"start_model": plan["id"]})
                        wait_for_state(sock, plan["id"], lambda v: v["state"] == "ready")
                        instance = call(sock, {"instances": True})["instances"][plan["id"]]
                        report = instance["load_report"]
                        reply = call(sock, speech)
                        assert reply["plan"] == plan["id"]
                        rows.append(dict(plan=plan["id"], selected_before_preload=retained, headroom_mib=expected, fixed=report["fixed_memory"],
                                         bindings=report["stage_bindings"], output=reply["ok"]))
                assert rows[0]["plan"] != rows[1]["plan"]
                assert rows[0]["output"] == rows[1]["output"]
                assert rows[0]["fixed"]["reserved_mib"] == rows[1]["fixed"]["reserved_mib"]
                return rows
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("whole", "split", "wav", "worker", "binary", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args), indent=2) + "\n")
