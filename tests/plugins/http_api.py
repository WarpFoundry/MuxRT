"""Exercise two official clients, native incremental input, and cancellation over loopback HTTP."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from importlib.metadata import version

from anthropic import Anthropic, DefaultHttpxClient as AnthropicTransport
from openai import OpenAI, DefaultHttpxClient as OpenAITransport

from tests.integration.audio_input import open_voice, piece
from tests.integration.four_gpu_tasks import requests, EVIDENCE
from tests.integration.service import ROOT, call


def trial(catalog, wav):
    raw_client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "service.sock"
        with socket.socket() as port_probe:
            port_probe.bind(("127.0.0.1", 0))
            port = port_probe.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        def http(url, body=None):
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(base+url,data=data,headers={"Content-Type":"application/json"})
            try:
                with raw_client.open(req,timeout=90) as response:
                    return response.status,json.load(response)
            except urllib.error.HTTPError as error:
                return error.code,json.load(error)
        def post(url, body):
            status, reply = http(url,body)
            assert status == 200, reply
            return reply
        engine = subprocess.Popen([ROOT/"target/release/muxrt","serve",catalog,path],start_new_session=True)
        gateway = subprocess.Popen([sys.executable,ROOT / "products/muxrt/tools/http_api.py",path,"--port",str(port)],
                                   start_new_session=True,stdout=subprocess.DEVNULL)
        try:
            for _ in range(500):
                assert engine.poll() is None and gateway.poll() is None
                try:
                    if http("/v1/models")[0] == 200: break
                except urllib.error.URLError:
                    pass
                time.sleep(.01)
            openai = OpenAI(api_key="local",base_url=base+"/v1",max_retries=0,http_client=OpenAITransport(trust_env=False))
            anthropic = Anthropic(api_key="local",base_url=base,max_retries=0,http_client=AnthropicTransport(trust_env=False))
            models = [m.id for m in openai.models.list()]
            assert sorted(models) == sorted(call(path,{"models":True})["models"])
            assert all(v["state"]=="unloaded" for v in call(path,{"instances":True})["instances"].values())
            model = "Qwen3.5-0.8B"
            history = [dict(role="system",content="Reply in English."),
                       dict(role="user",content="The code is violet."),
                       dict(role="assistant",content="Understood."),
                       dict(role="user",content="What was the code?")]
            native_chat = dict(model=model,task="chat",input=dict(messages=history,max_tokens=12,return_usage=True))
            ref = call(path,dict(native_chat,id="reference"))["ok"]
            chat = openai.chat.completions.create(model=model,messages=history,max_completion_tokens=12,temperature=0)
            msg = anthropic.messages.create(model=model,system=history[0]["content"],
                                            messages=history[1:],max_tokens=12)
            assert chat.choices[0].message.content == msg.content[0].text == ref["text"]
            assert chat.choices[0].finish_reason == ref["finish_reason"]
            assert msg.stop_reason == {"stop":"end_turn","length":"max_tokens"}[ref["finish_reason"]]
            assert chat.usage.prompt_tokens == msg.usage.input_tokens == ref["usage"]["input_tokens"]
            assert chat.usage.completion_tokens == msg.usage.output_tokens == len(ref["token_ids"])
            stop_history = [dict(role="user",content="Write only the number 42.")]
            stop = openai.chat.completions.create(model=model,messages=stop_history,max_tokens=48,temperature=0)
            ended = anthropic.messages.create(model=model,messages=stop_history,max_tokens=48)
            assert stop.choices[0].finish_reason == "stop" and ended.stop_reason == "end_turn"
            assert stop.choices[0].message.content == ended.content[0].text
            function = dict(name="lookup", arguments={"city":"Hefei"})
            first = dict(role="user",content="What city did the lookup return?")
            canonical = [first,dict(role="assistant",content="",tool_calls=[
                dict(id="t1",type="function",function=function)]),dict(role="tool",tool_call_id="t1",content="Hefei")]
            o_history = [first,dict(role="assistant",content=None,tool_calls=[dict(id="t1",type="function",
                         function=dict(name="lookup",arguments=json.dumps(function["arguments"]))) ]),canonical[-1]]
            a_history = [first,dict(role="assistant",content=[dict(type="tool_use",id="t1",name="lookup",
                        input=function["arguments"])]),dict(role="user",content=[
                        dict(type="tool_result",tool_use_id="t1",content="Hefei")])]
            hist_ref = call(path,dict(native_chat,id="history-ref",input=dict(messages=canonical,max_tokens=8,
                                                                            return_usage=True)))["ok"]
            o_tools = openai.chat.completions.create(model=model,messages=o_history,max_tokens=8)
            a_tools = anthropic.messages.create(model=model,messages=a_history,max_tokens=8)
            assert o_tools.choices[0].message.content == a_tools.content[0].text == hist_ref["text"]
            assert o_tools.usage.prompt_tokens == a_tools.usage.input_tokens == hist_ref["usage"]["input_tokens"]
            fixed = json.loads((EVIDENCE/"reference.json").read_text())
            _, speech, embed, decision = requests(wav,fixed)
            embed["input"]["return_usage"] = True
            emb_ref = call(path,embed)["ok"]
            for fmt in ("float","base64"):
                emb = openai.embeddings.create(model=embed["model"],input=embed["input"]["texts"],encoding_format=fmt)
                if fmt == "base64":
                    import base64
                    vectors = [list(struct.unpack("<512f",base64.b64decode(row.embedding))) for row in emb.data]
                else:
                    vectors = [row.embedding for row in emb.data]
                assert [struct.pack("<512f",*v) for v in vectors] == [struct.pack("<512f",*v) for v in emb_ref["vectors"]], fmt
                assert emb.usage.total_tokens == emb_ref["usage"]["input_tokens"],(fmt,emb.usage,emb_ref["usage"])
            choice = post("/muxrt/v1/infer",decision)["ok"]
            assert choice == call(path,decision)["ok"] and choice["option_index"] == 1
            voice_ref = call(path,speech)["ok"]
            with wav.open("rb") as audio:
                via_upload = openai.audio.transcriptions.create(model="whisper-tiny",file=audio,language="en")
            assert via_upload.text == voice_ref["text"] == fixed["asr"]["transcript"]
            with wave.open(str(wav)) as source: pcm = source.readframes(source.getnframes())
            ready = post("/muxrt/v1/infer",open_voice("microphone",4000))
            assert ready["await_input"]
            def append(seq, offset, block, end):
                part = piece("microphone",seq,offset,block,end)
                return http("/muxrt/v1/input",dict(id="microphone",chunk=part["chunk"]))
            status,bad = append(0,100,pcm[:128000],False)
            assert status == 400 and bad["next_sequence"] == 0
            status,partial = append(0,0,pcm[:128000],False)
            assert status == 200 and partial["next_sequence"] == 1
            status,final = append(1,64000,pcm[128000:],True)
            assert status == 200, final
            assert final["ok"]["audio_samples"] == len(pcm)//2
            for key in ("text","token_ids"):
                assert final["ok"][key] == voice_ref[key], (key,final["ok"],voice_ref)
            assert post("/muxrt/v1/infer",open_voice("cancel-me"))["await_input"]
            assert post("/muxrt/v1/cancel",{"id":"cancel-me"})["cancel_requested"]
            # Disconnect an HTTP-owned job once the shared service actually holds its session.
            def sessions():
                return [r["request"] for r in call(path,{"resources":True})["owners"] if r["kind"]=="session"]
            def wait_state(predicate):
                until = time.monotonic()+10
                while time.monotonic()<until:
                    ids=sessions()
                    if predicate(ids):return ids
                    time.sleep(.01)
                raise AssertionError(ids)
            wait_state(lambda ids:not ids)
            with socket.create_connection(("127.0.0.1",port)) as conn:
                payload = json.dumps(dict(model=model,messages=[dict(role="user",content="Count slowly from one to one hundred.")],
                                          max_tokens=150)).encode()
                conn.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                              f"Content-Length: {len(payload)}\r\n\r\n").encode()+payload)
                active = wait_state(bool)
            start = time.monotonic()
            wait_state(lambda ids:not ids)
            release_ms = (time.monotonic()-start)*1000
            assert release_ms < 3000,release_ms
            status,unsupported=http("/v1/messages",dict(model=model,messages=history[1:],max_tokens=12,stream=True))
            assert status==400 and unsupported["error"]["type"]=="invalid_request_error"
            assert post("/muxrt/v1/infer",dict(native_chat,id="healthy"))["ok"]==ref
            openai.close()
            anthropic.close()
            return dict(clients={k:version(k) for k in ("openai","anthropic","aiohttp")},models=models,
                        cold_discovery=True,early_stop=dict(text=stop.choices[0].message.content,
                        openai_reason=stop.choices[0].finish_reason,anthropic_reason=ended.stop_reason),tool_history=dict(both_match=True,**hist_ref),chat=dict(same_text=True,**ref),embedding=dict(shape=[len(vectors),512],
                        float_and_base64_match=True,input_tokens=emb.usage.total_tokens),decision=choice,
                        asr=dict(audio_sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),partial=partial["partial"],
                                 final=final["ok"],matches_whole_audio=True,openai_wav_matches=True,retry_sequence=bad["next_sequence"]),
                        cancellation=dict(explicit=True,disconnected_active_jobs=len(active),
                                          disconnect_to_released_ms=release_ms,healthy_request_completed=True))
        finally:
            for proc in [gateway,engine]:
                if proc.poll() is None: os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("catalog","wav","output"): parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(trial(args.catalog,args.wav),ensure_ascii=False,indent=2)+"\n")
