"""Compare one-source builds to the audited bundle hashes in results.json."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
reference = json.loads(Path(__file__).with_name("results.json").read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


for key, name in (("smol", "SmolLM2-135M-Instruct"), ("qwen", "Qwen3-0.6B")):
    for fmt in ("onnx", "pt2"):
        folder = root/(name+"-"+fmt)
        receipt = json.loads((folder/"sources.json").read_bytes())
        assert receipt["schema"] == "decoder-source-only-v1"
        assert receipt["sources"] == {fmt: digest(root/name/("decoder."+fmt))}
        assert receipt["planned_from"] == receipt["checked"]["format"] == fmt
        expected = reference[key]["primary"][fmt]
        for field in ("weights_sha256", "graph_sha256"):
            assert receipt["checked"][field] == expected["checked"][field]
        for file, sha in reference[key]["files"].items():
            assert digest(folder/file) == sha, (name, fmt, file)
        for options in ([], ["--stream"]):
            command = [folder/"bin/muxrt", "generate", *options, folder, "The capital of France is", "12"]
            assert subprocess.check_output(command).decode() == expected["completion"]
        print(name, fmt, receipt["planner_sha256"], "OK")
