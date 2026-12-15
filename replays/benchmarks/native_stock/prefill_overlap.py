"""Inject speech 10 ms after each chat submission and record service turns."""
import base64
import os
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep

from tokenizers import Tokenizer
from dual import MODELS, Replies, audio, fixture, wer, TEXT, JFK


def main(binary, catalog, models, wav, output):
    prompts = fixture("native")
    tok = Tokenizer.from_file(str(models/MODELS["speech"]/"tokenizer.json"))
    pcm = base64.b64encode(audio(wav)).decode()
    plans = json.loads(catalog.read_text())["plans"]
    rows = []
    report = dict(binary=sha256(binary.read_bytes()).hexdigest(), wav=JFK,
                  workers={p["model"]: p["release"]["worker"]["sha256"] for p in plans}, rows=rows)
    adaptive = os.getenv("MUXRT_COOPERATIVE_YIELD") == "1"
    with subprocess.Popen([binary, "run", catalog], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, start_new_session=True) as proc:
        replies = Replies(dict(chat=proc, speech=proc))

        def sample(index, cap, repeat, priority=4):
            name, ids, tokens = prompts[index]
            payload = dict(input_ids=ids, max_new_tokens=1)
            if cap:
                payload["prefill_chunk"] = cap

            def job(role, task, data, priority):
                return json.dumps(dict(id=role, model=MODELS[role], task=task, input=data,
                                       trace=True, priority=priority)).encode()+b"\n"

            chat = job("chat", "generate", payload, 0)
            speech = job("speech", "transcribe", dict(pcm_base64=pcm), priority)
            start = perf_counter()
            replies.send("chat", chat)
            sleep(max(0., start+.010-perf_counter()))
            sent = (perf_counter()-start)*1000
            replies.send("speech", speech)
            row = dict(priority=priority, index=index, name=name, repeat=repeat, cap=cap, length=len(ids), sent_ms=sent)
            for _ in range(2):
                end, raw = replies.queue.get(timeout=90)
                if not raw:
                    raise RuntimeError("service stopped")
                reply = json.loads(raw)
                if "ok" not in reply:
                    raise RuntimeError(str(reply)[:300])
                role, result = reply["id"], reply["ok"]
                if role == "speech":
                    text = tok.decode(result["token_ids"], skip_special_tokens=True).strip()
                    if result["truncated"] or wer(TEXT, text):
                        raise ValueError(text)
                    row["text"] = text
                else:
                    if result["token_ids"] != tokens[:1]:
                        raise ValueError(f"first token changed on {name}")
                    row["tokens"] = result["token_ids"]
                    if adaptive:
                        row["hints"] = [s.get("yield_requested_us") for s in reply["trace"]]
                        row["cached"] = [s["resources"]["cached_tokens"] for s in reply["trace"]]
                row[role+"_ms"] = (end-start)*1000 - (10 if role == "speech" else 0)
                row[role] = [[s["phase"], s["dispatch_us"], s["finish_us"],
                              (s.get("work") or {}).get("count")] for s in reply["trace"]]
            return row

        for _ in range(2):
            sample(0, None, -1)
        for repeat in range(3):
            for index in range(len(prompts)):
                if adaptive:
                    for priority in ([4, 0] if (repeat+index)%2 else [0, 4]):
                        rows.append(sample(index, None, repeat, priority))
                    continue
                caps = [None, 64, 128]
                pos = (index+repeat) % len(caps)
                for cap in caps[pos:]+caps[:pos]:
                    rows.append(sample(index, cap, repeat))
            output.write_text(json.dumps(report)+"\n")
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("service failed")


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:]))
