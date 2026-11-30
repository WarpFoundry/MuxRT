"""Replay selective warmup and loss of a live GPU worker while another model holds audio."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import wave

from tests.integration.audio_input import open_voice, piece
from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.integration.service import ROOT, call


def wait_for_state(sock, plan_id, condition):
    until = time.monotonic() + 60
    while time.monotonic() < until:
        row = call(sock, {"instances": True})["instances"][plan_id]
        if condition(row):
            return row
        time.sleep(0.02)
    raise TimeoutError(f"{plan_id}: {row}")


def qwen_child(server):
    # Only inspect children of this test's private service. No other text plan has been started.
    children = {int(pid) for file in Path(f"/proc/{server.pid}/task").glob("*/children")
                for pid in file.read_text().split()}
    workers = [pid for pid in children if b"src/plugins/models/qwen/runner.py" in Path(f"/proc/{pid}/cmdline").read_bytes()]
    worker, = workers
    return worker


def replay(catalog, wav):
    conf = json.loads(catalog.read_text())
    plan = {p["model"]: p for p in conf["plans"]}
    embedding, speech, qwen = (plan[key] for key in ["bge-small-zh-v1.5","whisper-tiny","Qwen3.5-0.8B"])
    gpu, = qwen["compute"]
    assert embedding["compute"] == speech["compute"] == [gpu] and gpu.startswith("cuda:")
    embedding["warmup"] = {"texts": ["预热编码器"]}
    embedding["load_work_mib"] = embedding["work_mib"]
    broken = dict(embedding, id="invalid-encoder-warmup", warmup={"texts":[]})
    conf["plans"].append(broken)
    conf["prewarm"] = [embedding["id"],broken["id"],speech["id"]]
    conf["restart"] = {"backoff_ms":[1500], "cooldown_ms":10000}
    reference = json.loads((EVIDENCE/"reference.json").read_text())
    generate, offline, embed, _ = requests(wav,reference)
    with wave.open(str(wav)) as audio:
        pcm = audio.readframes(audio.getnframes())
    with tempfile.TemporaryDirectory() as temp, tempfile.NamedTemporaryFile(mode="w+",dir=catalog.parent) as manifest:
        json.dump(conf,manifest)
        manifest.flush()
        sock = Path(temp)/"muxrt.sock"
        server = subprocess.Popen([ROOT/"target/release/muxrt","serve",manifest.name,sock],start_new_session=True)
        try:
            for _ in range(500):
                if sock.exists() or server.poll() is not None:
                    break
                time.sleep(0.01)
            wait_for_state(sock,speech["id"],lambda r:r["state"]=="ready")
            initial = call(sock,{"instances":True})["instances"]
            warm = initial[embedding["id"]]["lifecycle"]["prewarm"]
            assert warm["status"] == "ready" and warm["report"]["result"]["texts"] == 1
            failed = initial[broken["id"]]["lifecycle"]["prewarm"]
            assert failed["status"] == "failed" and "warmup failed" in failed["error"]
            assert initial[qwen["id"]]["state"] == "unloaded"
            enc = call(sock,dict(embed,plan=embedding["id"]))["ok"]
            control = call(sock,offline)["ok"]
            assert call(sock,open_voice("mic"))["next_sequence"] == 0
            partial = call(sock,piece("mic",0,0,pcm[:128000],False))
            assert partial["next_sequence"] == 1 and partial["partial"]["accepted_samples"] == 64000
            with ThreadPoolExecutor(1) as client:
                future = client.submit(call,sock,generate)
                wait_for_state(sock,qwen["id"],lambda row:row["state"]=="busy")
                os.kill(qwen_child(server),signal.SIGKILL)
                lost = future.result()
            assert lost["id"] == generate["id"] and "timed out" not in lost["error"] and "worker" in lost["error"]
            state = call(sock,{"instances":True})["instances"][qwen["id"]]
            assert state["state"] == "backoff" and state["recovery"]["consecutive_failures"] == 1
            fast = call(sock,dict(generate,id="too-soon"))
            assert "restart backoff" in fast["error"]
            completed = call(sock,piece("mic",1,64000,pcm[128000:],True))
            assert completed["ok"]["token_ids"] == control["token_ids"]
            assert call(sock,dict(embed,id="after",plan=embedding["id"]))["ok"] == enc
            wait_for_state(sock,qwen["id"],lambda row:row["recovery"]["retry_after_ms"] == 0)
            recovered = call(sock,dict(generate,id="new-request"))
            assert recovered["ok"] == json.loads((EVIDENCE/"coexist.json").read_text())["background"]["ok"]
            final = call(sock,{"instances":True})["instances"]
            assert final[qwen["id"]]["recovery"] is None
            for peer in [embedding,speech]:
                assert final[peer["id"]]["lifecycle"]["last_load_ms"] == initial[peer["id"]]["lifecycle"]["last_load_ms"]
            return dict(device=gpu,prewarm=conf["prewarm"],encoder_warmup=warm,failed_warmup=failed,
                        load_ms={p["model"]:initial[p["id"]]["lifecycle"]["last_load_ms"] for p in [embedding,speech]},
                        started_on_demand=qwen["id"],failed_request=lost,error_while_cooling=fast,
                        backoff_on_exit=state["recovery"],audio_samples_before_loss=64000,
                        final_audio_samples=completed["ok"]["audio_samples"],audio_tokens_match_standalone=True,
                        embedding_matches_before_loss=True,healthy_instances_reloaded=False,
                        recovered_generation_tokens=len(recovered["ok"]["token_ids"]),
                        recovered_generation_matches_standalone=True)
        finally:
            if server.poll() is None:
                os.killpg(server.pid,signal.SIGTERM)
            server.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["catalog","wav","report"]:
        p.add_argument(key,type=Path)
    args = p.parse_args()
    args.report.write_text(json.dumps(replay(args.catalog,args.wav),ensure_ascii=False,indent=2)+"\n")
