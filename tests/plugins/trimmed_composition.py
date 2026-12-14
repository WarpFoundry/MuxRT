"""A removed installed decoder must not start a worker or displace a live ordinary model."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from tests.harness import binaries
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


MODEL = """
import os
from pathlib import Path

class Counter:
    def __call__(self, task, data):
        return [7] * data["max_new_tokens"]

    def open_lookup_verifier(self):
        return self

    def verify(self, pending, proposals):
        return [7] * (len(proposals) + 1)

    def discard(self, count):
        pass

def load(context):
    with Path(os.environ["STARTS"]).open("a") as log:
        log.write("loaded\\n")
    return Counter()
"""


def trial(root):
    package = root / "model"
    package.mkdir()
    (package / "model.py").write_text(MODEL)
    base = dict(resident_mib={"cpu:0": 8}, session_mib={}, work_mib={})
    inputs = dict(input_ids=[7, 7, 7, 7], max_new_tokens=4)
    profiles = [
        dict(base, profile="plain", tasks=["generate"]),
        dict(base, profile="verify", tasks=["spec-generate"],
             plugin_warmups={"speculative_decoding": inputs},
             speculative_decoding={"source": "installed",
                                   "entrypoint": "plugins.llm.decoding.prompt_lookup:bind"}),
    ]
    manifest = dict(abi=1, model="counter", tasks=["generate", "spec-generate"],
                    files=["model.py"], entrypoint="model:load", targets={"linux-host": profiles})
    (package / "muxrt_model.json").write_text(json.dumps(manifest))
    catalog = json.loads(subprocess.check_output([
        sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package, "--device", "cpu:0",
        "--legacy-elastic"]))
    plans = {p["profile"]: p["id"] for p in catalog["plans"]}
    starts = root / "starts"
    env = dict(os.environ, STARTS=str(starts), MUXRT_CACHE=str(root / "cache"))
    plain = dict(id="ordinary", task="generate", plan=plans["plain"], input=inputs)
    verify = dict(id="lookup", task="spec-generate", plan=plans["verify"], input=inputs)
    with serve(root, catalog, env) as sock:
        active = call(sock, verify)
        assert active.get("ok", {}).get("token_ids") == [7] * 4, active

    # Even when the module remains importable, the product declaration controls availability.
    product = root / "src/products/muxrt"
    (product / "tools").mkdir(parents=True)
    (product / "tools/catalog.py").touch()
    composition = json.loads((ROOT / "src/products/muxrt/composition.json").read_text())
    composition["plugins"].remove("llm.decoding")
    (product / "composition.json").write_text(json.dumps(composition))
    unit = Path("src/plugins/llm/decoding")
    shutil.copytree(ROOT / unit, root / unit, ignore=shutil.ignore_patterns("__pycache__"))
    binary = root / "muxrt"
    shutil.copy(binaries.muxrt(), binary)
    starts.unlink()
    with serve(root, catalog, env, binary=binary) as sock:
        assert call(sock, plain)["ok"] == [7] * 4

        def pid():
            return call(sock, {"instances": True})["instances"][plans["plain"]]["host_cpu"]["pid"]

        before = pid()
        denied = call(sock, verify)
        assert "plugins.llm.decoding.prompt_lookup" in denied.get("error", ""), denied
        assert "does not ship llm.decoding" in denied["error"], denied
        assert call(sock, dict(plain, id="again"))["ok"] == [7] * 4
        assert pid() == before and starts.read_text() == "loaded\n"


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        trial(Path(tmp))
