"""Run two encoder profiles from one Whisper release with independent instance grants."""

import argparse
from contextlib import ExitStack
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Thread
from tempfile import TemporaryDirectory
import wave

from tests.integration.audio_input import open_voice, piece
from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import measured_service


def publish_profiles(padded, compact, package):
    # The compact implementation supports both entrypoints. Only the first
    # stage and its import differ. The release has a single set of weights.
    shutil.copytree(compact, package, copy_function=os.link, ignore=shutil.ignore_patterns("__pycache__"))
    manifest = package / "muxrt_model.json"
    spec = json.loads(manifest.read_bytes())
    control = json.loads((padded / manifest.name).read_bytes())
    old, new = control["targets"]["cuda"], spec["targets"]["cuda"]
    for field in ("worker_options", "python_worker", "outside_pool_mib"):
        assert old[field] == new[field], field
    spec["targets"]["cuda"] = [dict(old, profile="padded", max_sessions=2),
                            dict(new, profile="compact", max_sessions=2)]
    manifest.unlink()
    manifest.write_text(json.dumps(spec, indent=2) + "\n")


def replay(padded, compact, worker, binary, wav, indexed, sdk=None):
    ref = json.loads((EVIDENCE / "reference.json").read_bytes())
    _, speech, _, _ = requests(wav, ref)
    with wave.open(str(wav)) as audio:
        pcm = audio.readframes(audio.getnframes())
    with TemporaryDirectory(dir=compact.parent) as root, ExitStack() as stack:
        root = Path(root)
        package = root / "package"
        publish_profiles(padded, compact, package)
        source = {"path": str(package)}
        if indexed:
            index = root / "index"
            subprocess.run([sys.executable, ROOT / "products/muxrt/tools/publish_index.py", index, package], check=True)
            server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0),
                                         partial(SimpleHTTPRequestHandler, directory=str(index))))
            thread = Thread(target=server.serve_forever)
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
            source = dict(model="whisper-tiny", release_index=f"http://127.0.0.1:{server.server_port}/index.json")
        deployment = dict(models=[dict(source, profile=name, max_sessions=limit, prewarm=False)
                                  for name, limit in (("padded", 1), ("compact", 2))])
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"), MUXRT_MODEL_PYTHON=str(worker),
                   MUXRT_CATALOG_TOOL=str(ROOT / "products/muxrt/tools/catalog.py"))
        # Keep the Unix socket path independent of the package directory length.
        with TemporaryDirectory() as ipc, measured_service(Path(ipc), deployment, env, binary=binary) as (sock, digest):
            plans = call(sock, {"models": True})["plans"]
            ids = {p["profile"]: key for key, p in plans.items()}
            assert set(ids) == {"padded", "compact"} and len(plans) == 2
            revisions = {p["revision"] for p in plans.values()}
            assert len(revisions) == 1
            config = root / "deployment.json"
            config.write_text(json.dumps(deployment))
            resolved = json.loads(subprocess.check_output([binary, "resolve", config], env=env))
            assert {p["profile"]: p["max_sessions"] for p in resolved["plans"]} == {"padded": 1, "compact": 2}
            same = deployment["models"][0]
            queue, = resolved["plans"][0]["compute"]
            for extra, error in ((same, "duplicate model deployment"), (dict(same, device=queue), "duplicate plan ID")):
                invalid = root / "invalid.json"
                invalid.write_text(json.dumps(dict(models=[same, extra])))
                failure = subprocess.run([binary, "resolve", invalid], env=env, capture_output=True, text=True)
                assert failure.returncode and error in failure.stderr, failure.stderr
            outputs, instances, bindings = {}, {}, {}
            for name, ident in ids.items():
                outputs[name] = call(sock, dict(speech, id=name, plan=ident))["ok"]
                info = call(sock, {"instances": True})["instances"][ident]
                bindings[name] = info["load_report"]["stage_bindings"]
                assert bindings[name] == plans[ident]["stage_bindings"]
                instances[name] = dict(pid=info["host_cpu"]["pid"], grant=info["load_report"]["fixed_memory"]["reserved_mib"])
            assert outputs["padded"] == outputs["compact"]
            assert outputs["compact"]["text"] == ref["asr"]["transcript"]
            assert instances["padded"]["pid"] != instances["compact"]["pid"]
            # The only capacity difference is the compact profile's second session.
            session_mib = resolved["plans"][0]["session_mib"]
            first_grant = instances["padded"]["grant"]
            assert instances["compact"]["grant"] == {
                device: peak + session_mib.get(device, 0) for device, peak in first_grant.items()
            }
            assert bindings["padded"]["decode"] == bindings["compact"]["decode"]
            assert bindings["compact"]["encode"] == {"forward": "whisper.waveform.compact-window"}
            assert bindings["padded"]["encode"] == {"forward": "whisper.waveform.split-graph"}

            def owners():
                return {row["plan"]: row["reserved_mib"] for row in call(sock, {"resources": True})["owners"]
                        if row["kind"] == "resident"}

            both = owners()
            assert both == {ident: instances[name]["grant"] for name, ident in ids.items()}
            assert call(sock, dict(open_voice("hold-padded"), plan=ids["padded"]))["await_input"]
            on_compact = call(sock, dict(speech, id="model-only-a"))
            assert on_compact["plan"] == ids["compact"] and on_compact["ok"] == outputs["compact"]
            completed = call(sock, piece("hold-padded", 0, 0, pcm, True))["ok"]
            assert completed["token_ids"] == outputs["padded"]["token_ids"]
            assert call(sock, dict(open_voice("stream"), plan=ids["compact"]))["await_input"]
            assert call(sock, dict(open_voice("other"), plan=ids["compact"]))["await_input"]
            on_padded = call(sock, dict(speech, id="model-only-b"))
            assert on_padded["plan"] == ids["padded"] and on_padded["ok"] == outputs["padded"]
            cut = 2 * 16000
            assert call(sock, piece("other", 0, 0, bytes(cut), False))["next_sequence"] == 1
            assert call(sock, piece("stream", 0, 0, pcm[:cut], False))["next_sequence"] == 1
            call(sock, {"stop_model": ids["padded"]})
            wait_for_state(sock, ids["padded"], lambda r: r["state"] == "unloaded")
            surviving = owners()
            assert surviving == {ids["compact"]: instances["compact"]["grant"]}
            cancelled = call(sock, {"cancel": "other"})
            assert cancelled.get("cancel_requested"), cancelled
            final = call(sock, piece("stream", 1, cut // 2, pcm[cut:], True))["ok"]
            assert final["token_ids"] == outputs["compact"]["token_ids"]
            survivor = call(sock, {"instances": True})["instances"][ids["compact"]]
            assert survivor["host_cpu"]["pid"] == instances["compact"]["pid"]
            call(sock, {"stop_model": ids["compact"]})
            wait_for_state(sock, ids["compact"], lambda r: r["state"] == "unloaded")
            assert not owners()
            receipt = dict(controller_sha256=digest, source="index" if indexed else "directory",
                        revision=revisions.pop(), plans=ids, bindings=bindings,
                        instances=instances, both_grants=both, surviving_grant=surviving,
                        routed_while_full={"padded": on_compact["plan"], "compact": on_padded["plan"]},
                        final_grants={}, token_ids=final["token_ids"])
        if sdk:
            for name, ident in ids.items():
                output = subprocess.check_output(
                    [sdk, config, ident], env=env, input=json.dumps(speech) + "\n", text=True
                )
                assert json.loads(output)["ok"] == outputs[name], name
            receipt["sdk"] = dict(binary_sha256=hashlib.sha256(sdk.read_bytes()).hexdigest(),
                                  matched_profiles=sorted(ids))
        return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("padded", "compact", "worker", "binary", "wav", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--index", action="store_true", help="publish and fetch the same release over loopback HTTP")
    cli.add_argument("--sdk", type=Path, help="path to the standalone stream_input SDK example")
    args = cli.parse_args()
    value = replay(args.padded.resolve(), args.compact.resolve(), args.worker.absolute(), args.binary.resolve(),
                   args.wav, args.index, args.sdk.resolve() if args.sdk else None)
    args.output.write_text(json.dumps(value, indent=2) + "\n")
