"""Replay a paced microphone and timed decision, embedding and generation requests on one GPU."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import wave

from tests.integration.audio_input import open_voice, piece
from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.integration.service import ROOT, call as service_call, comparison_env


def percentile95(values):
    return sorted(values)[math.ceil(0.95*len(values))-1]


def replay(catalog, wav, clips, policy, engine, pressure=None):
    def call(path, request):
        return service_call(path, request, timeout=900 if pressure else 240)

    ref = json.loads((EVIDENCE/"reference.json").read_text())
    generate, speech, embed, decision = requests(wav, ref)
    if pressure:
        generate["input"]["messages"][0]["content"] += " red blue green gold" * 32
    with wave.open(str(wav)) as audio:
        frames = audio.getnframes()
        pcm = audio.readframes(frames)
    seconds = frames/16000
    config = json.loads(catalog.read_text())
    devices = {tuple(p["compute"]) for p in config["plans"]}
    gpu, = devices.pop()
    assert not devices and gpu.startswith("cuda:")
    with tempfile.TemporaryDirectory() as temp:
        sock = Path(temp)/"muxrt.sock"
        server = subprocess.Popen([engine, "serve", catalog, sock],
                                  env=comparison_env({**os.environ, "MUXRT_POLICY":policy, **(pressure.env if pressure else {})}), start_new_session=True)
        sampler = None
        samples = Path(temp)/"used-mib"
        try:
            # A concurrent build may replace the deployment path while this server is running.
            running_engine = Path(f"/proc/{server.pid}/exe")
            engine_sha256 = hashlib.sha256(running_engine.read_bytes()).hexdigest()
            for _ in range(500):
                if sock.exists() or server.poll() is not None:
                    break
                time.sleep(0.01)
            controls = {}
            for j in [generate,speech,embed,decision]:
                warm = call(sock,dict(j,id="warm-"+j["id"]))
                controls[j["id"]] = warm["ok"]
            with samples.open("w") as samples_fd:
                sampler = subprocess.Popen(["nvidia-smi","-i",gpu.split(":",1)[1],"--query-gpu=memory.used",
                                            "--format=csv,noheader,nounits","-lms","100"],stdout=samples_fd)
            # Anchor client arrivals to the service's own monotonic tick timestamps with a warm request.
            anchor = call(sock,dict(decision,id="clock-anchor"))
            origin_us = anchor["trace"][-1]["finish_us"]
            assert controls["speech"]["text"] == ref["asr"]["transcript"]
            begin = time.perf_counter()
            if pressure:
                pressure.start(sock, begin, clips*seconds, decision, controls["decision"], server.pid)
            def now():
                return (time.perf_counter()-begin)*1000
            def wait_until(at):
                time.sleep(max(0,at-now())/1000)
            window_us = origin_us + clips*seconds*1e6
            def issue(job, seq, at):
                start = now()
                reply = call(sock, dict(job,id=f'{job["id"]}-{seq}'))
                finish = now()
                expected = controls[job["id"]]
                if reply.get("ok") != expected:
                    detail = reply.get("error")
                    if detail is None:
                        detail = {"expected": expected, "actual": reply.get("ok"),
                                  "steps": [(t["phase"], t["tokens"]) for t in reply["trace"]]}
                    raise AssertionError((job["id"], seq, detail))
                steps = [(t["dispatch_us"],t["batch_width"],t["ms"],t["estimated_step_ms"])
                         for t in reply["trace"] if job["id"] == "generate" and
                         t["phase"] in ("decode","decode_batch") and t.get("estimated_step_ms") is not None]
                return dict(timed_steps=steps, scheduled_ms=at, submitted_ms=start, finished_ms=finish, response_ms=finish-start, offered_response_ms=finish-at,
                            first_dispatch_ms=reply["first_dispatch_ms"], first_turn=reply["trace"][0]["turn"],
                            last_turn=reply["trace"][-1]["turn"],
                            max_batch=max((t["resources"] or {}).get("batch_requests",1) for t in reply["trace"]),
                            generated_in_window=sum(t["tokens"] for t in reply["trace"] if
                                t["finish_us"] <= window_us and t["phase"] in ("decode","decode_batch","verify")))
            def microphone():
                clips_out = []
                for clip in range(clips):
                    at = clip*seconds*1000
                    wait_until(at)
                    ident = f"audio-{clip}"
                    assert call(sock,dict(open_voice(ident),priority=4))["next_sequence"] == 0
                    updates = []
                    for sequence, offset in enumerate(range(0,frames,32000)):
                        end = min(frames, offset+32000)
                        ready_at = at+end/16
                        wait_until(ready_at)
                        sent = now()
                        reply = call(sock,piece(ident,sequence,offset,pcm[2*offset:2*end],end==frames))
                        received = now()
                        update = reply["ok"] if end==frames else reply["partial"]
                        updates.append(dict(through_sample=end,available_ms=ready_at,submitted_ms=sent,
                                            returned_ms=received,text=update["text"]))
                    assert reply["ok"]["token_ids"] == controls["speech"]["token_ids"]
                    trace = reply["trace"]
                    clips_out.append(dict(updates=updates, first_text_ms=next(u["returned_ms"] for u in updates if u["text"])-at,
                                          final_lag_ms=updates[-1]["returned_ms"]-updates[-1]["available_ms"],
                                          execution_rtf=reply["work_ms"]/(seconds*1000),
                                          turns=[t["turn"] for t in trace], matches_independent=True))
                return clips_out
            arrivals = []
            duration = clips*seconds
            for job, period, delay in [(generate,1.5,0.05),(decision,0.7,0.25),(embed,1.1,0.40)]:
                for seq in range(math.ceil(duration/period)):
                    at = delay+seq*period
                    if at < duration:
                        if pressure and job["id"] in ("decision", "generate"):
                            at = delay + (seq // 3) * (3 * period) + (seq % 3) * 0.025
                        arrivals.append((at,seq,job))
            # Keep producing arrivals by wall clock even if earlier requests are still blocked.
            with ThreadPoolExecutor(max_workers=len(arrivals)+1) as clients:
                voice = clients.submit(microphone)
                pending = []
                for at, seq, job in sorted(arrivals, key=lambda v:v[0]):
                    wait_until(at*1000)
                    pending.append((job["id"], clients.submit(issue, job, seq, at*1000)))
                clips_out = voice.result()
                rows = {k:[] for k in ("generate","decision","embed")}
                for key, future in pending:
                    rows[key].append(future.result())
            by_width = {}
            timed = {tick: (width,ms,estimate) for group in rows.values() for row in group
                     for tick,width,ms,estimate in row.pop("timed_steps")}
            for width in sorted({w for w,_,_ in timed.values()}):
                costs = [(ms,estimate) for w,ms,estimate in timed.values() if w == width]
                by_width[width] = dict(dispatches=len(costs), actual_p95_ms=percentile95([ms for ms,_ in costs]),
                                       estimated_p95_ms=percentile95([est for _,est in costs]))
            summary = {key:dict(requests=len(results), offered_response_p95_ms=percentile95([r["offered_response_ms"] for r in results]), response_p95_ms=percentile95([r["response_ms"] for r in results]),
                                first_dispatch_p95_ms=percentile95([r["first_dispatch_ms"] for r in results]))
                       for key, results in rows.items()}
            prompt_window = duration*1000
            background_tokens = len(controls["generate"]["token_ids"])*sum(r["finished_ms"]<=prompt_window for r in rows["generate"])
            sampler.terminate()
            sampler.wait(timeout=5)
            gpu_mib = [int(v) for v in samples.read_text().splitlines() if v.strip().isdigit()]
            assert gpu_mib
            for c in clips_out:
                c["interleaved_decisions"] = sum(c["turns"][0] < r["first_turn"] < c["turns"][-1] for r in rows["decision"])
            observed = {}
            if pressure:
                observed = pressure.finish()
                observed["reference_sha256"] = {
                    key:hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
                    for key,value in controls.items()}
                observed["drained_ms"] = max(row["finished_ms"] for group in rows.values() for row in group)
                observed["drained_ms"] = max(observed["drained_ms"], clips_out[-1]["updates"][-1]["returned_ms"])
            return dict(**observed, device=gpu, policy=policy, engine_sha256=engine_sha256, batch_slice_ms=config.get("batch_slice_ms"), timed_decode_by_width=by_width, audio_sha256=ref["asr"]["audio_sha256"], clips=clips_out,
                        audio_s_per_clip=seconds, offered_window_s=duration, background_tokens_from_finished_requests=background_tokens,
                        background_generated_tokens_in_window=sum(r["generated_in_window"] for r in rows["generate"]),
                        device_used_mib=dict(sample_count=len(gpu_mib), peak=max(gpu_mib), minimum=min(gpu_mib)),
                        latency=summary, requests=rows, max_client_lateness_ms=max(r["submitted_ms"]-r["scheduled_ms"]
                                                                                  for group in rows.values() for r in group))
        finally:
            if pressure:
                pressure.stop()
            if sampler is not None and sampler.poll() is None:
                sampler.terminate()
                sampler.wait(timeout=5)
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog","wav","report"):
        p.add_argument(key,type=Path)
    p.add_argument("--clips",type=int,default=2)
    p.add_argument("--policy",choices=["interactive","round-robin"],default="interactive")
    p.add_argument("--engine",type=Path,default=ROOT/"target/release/muxrt")
    args = p.parse_args()
    args.report.write_text(json.dumps(replay(args.catalog,args.wav,args.clips,args.policy,args.engine.resolve()),indent=2)+"\n")
