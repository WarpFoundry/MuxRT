"""Run installed media and scheduling regressions for a graph-tested release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from whisper_reference import JFK

HERE = Path(__file__).resolve().parent


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bind(archive, graph):
    version = graph["version"]
    name = f"muxrt-{version}-linux-x86_64.tar.gz"
    if archive.name != name or checksum(archive) != graph["archives"][name]:
        raise ValueError("archive differs from graph replay")
    return version


def run(archive, graph, models, wav, reference):
    version = bind(archive, graph)
    if checksum(wav) != JFK:
        raise ValueError("wrong speech fixture")
    with tempfile.TemporaryDirectory(prefix="native-suite-") as tmp:
        work = Path(tmp)
        env = dict(os.environ, TMPDIR=tmp, XDG_CACHE_HOME=str(work/"cache"),
                   MUXRT_CACHE=str(work/"stage"), CUDA_CACHE_PATH=str(work/"cuda"),
                   PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
        for key in ("MUXRT_MODEL_PLUGINS", "PYTHONPATH", "PYTHONOPTIMIZE"):
            env.pop(key, None)
        with tarfile.open(archive) as files:
            files.extractall(work, filter="data")
        host = work/archive.name.removesuffix(".tar.gz")/"bin/muxrt"
        if (checksum(host) != graph["decoder"]["host_sha256"]
                or subprocess.check_output([host, "--version"], text=True, env=env).strip() != f"MuxRT {version}"):
            raise ValueError("different native host")

        plugins = host.parents[1]/"plugins"
        workers = {task: checksum(plugins/name/"worker") for task, name in
                   (("text", "qk-norm"), ("asr", "whisper"))}
        recipe = json.loads((plugins/"default.json").read_bytes())

        def check(script, *args):
            print(f"Checking {script}", file=sys.stderr, flush=True)
            return json.loads(subprocess.check_output([sys.executable, "-B", HERE/script, *args],
                              env=env, cwd=work, timeout=900, text=True))

        media = check("file_inputs.py", host, models, wav)
        images = check("sd15_quality.py", models/"stable-diffusion-v1-5", reference, work/"images", "--muxrt", host)
        isolated = work/"isolated.json"
        isolated.write_text(json.dumps(images, allow_nan=False))
        panels = check("mixed_modal.py", host, models, wav, reference, isolated)
        return dict(version=version, archive_sha256=graph["archives"][archive.name],
                    host_sha256=checksum(host), wav_sha256=JFK, files=media, images=images, panels=panels,
                    workers=workers, text_revision=recipe["sources"]["default"], text_files=recipe["files"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "graph_report", "models", "wav", "reference"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = run(args.archive.resolve(), json.loads(args.graph_report.read_bytes()),
                 args.models.resolve(), args.wav.resolve(), args.reference.resolve())
    print(json.dumps(dict(result, graph_report_sha256=checksum(args.graph_report)), indent=2, allow_nan=False))
