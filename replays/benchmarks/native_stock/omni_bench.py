"""BF16 Thinker, fixed paired inputs, text output with separate EOS checks."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from paired import measure, native_session, request, run_pair_series
from whisper_reference import audio

PROMPT = "What color is the image and what do you hear?"
RED = bytes([255, 0, 0])*112*112
BLUE = bytes([0, 0, 255])*112*112


def make_prompt(profile, prompt, media):
    tags = "".join(profile["attachments"][k] for k in sorted(media))
    return profile["prefix"] + tags + prompt + profile["suffix"]


def native(profile, worker, model):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    stop = [tok.token_to_id(t) for t in profile["stops"]]

    def generate(prompt, media, quality=False):
        ids = tok.encode(make_prompt(profile, prompt, media), add_special_tokens=False).ids
        packed = {k:base64.b64encode(v).decode("ascii") for k,v in media.items()}
        data = dict(input_ids=ids, attachments=packed, max_new_tokens=32,
                    stop_ids=stop if quality else [])
        tokens = request(worker, model, "generate", data)["token_ids"]
        n = len(ids) + (15 if "rgb" in media else 0) + (99 if "pcm" in media else 0)
        return dict(input_tokens=n, ids=tokens, text=tok.decode(tokens, skip_special_tokens=True))

    return generate


def external(profile, model):
    import numpy as np
    import torch
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    proc = Qwen2_5OmniProcessor.from_pretrained(model, local_files_only=True)
    net = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).eval().cuda()

    @torch.inference_mode()
    def generate(prompt, media, quality=False):
        kwargs = {}
        if "pcm" in media:
            kwargs["audio"] = [np.frombuffer(media["pcm"], "<i2").astype(np.float32)/32768.]
        if "rgb" in media:
            kwargs["images"] = [np.frombuffer(media["rgb"], "u1").reshape(112,112,3).copy()]
        inputs = proc(text=make_prompt(profile, prompt, media), padding=True,
                      return_tensors="pt", **kwargs).to("cuda")
        n = inputs.input_ids.shape[1]
        ids = net.generate(**inputs, do_sample=False, max_new_tokens=32,
                           eos_token_id=proc.tokenizer.eos_token_id if quality else None,
                           pad_token_id=proc.tokenizer.pad_token_id)[0,n:].tolist()
        return dict(input_tokens=n, ids=ids, text=proc.tokenizer.decode(ids, skip_special_tokens=True))

    return generate


def run(engine, binary, model, pcm, dest):
    profile = json.loads((binary.resolve().parents[1]/"plugins/omni/plugin.json").read_text())
    with TemporaryDirectory() as d:
        worker = None
        try:
            if engine == "native":
                worker = native_session(binary, model, Path(d), cache=Path.home()/".cache/muxrt")
                call = native(profile, worker, model)
            else:
                call = external(profile, model)
            media = dict(pcm=pcm, rgb=RED)
            stats, result = measure(lambda: call(PROMPT, media))
            if len(result["ids"])!=32 or result["input_tokens"]!=150:
                raise ValueError(f"unexpected work: {result}")
            quality = {}
            for key, prompt, inputs in [
                ("red", "What is the dominant color?", dict(rgb=RED)),
                ("blue", "What is the dominant color?", dict(rgb=BLUE)),
                ("audio", "Transcribe this recording.", dict(pcm=pcm)),
                ("joint", PROMPT, media)
            ]:
                quality[key] = call(prompt, inputs, True)["text"]
            stats.update(units=32, result=result, quality=quality)
            dest.write_text(json.dumps(stats))
        finally:
            if worker:
                worker.stdin.close()
                worker.wait(timeout=30)
                worker.private_catalog.unlink()
                if worker.returncode:
                    raise RuntimeError("native worker failed")


if __name__=="__main__":
    binary, model, wav, out = map(Path, sys.argv[1:5])
    pcm = audio(wav)[:128000]
    if len(sys.argv)==7:
        run(sys.argv[5], binary, model, pcm, Path(sys.argv[6]))
    else:
        from importlib.metadata import version
        plugin = binary.resolve().parents[1]/"plugins/omni"
        source = Path(__file__).resolve().parents[2]/"evidence/stage-composition/omni/checkpoint.json"
        import hashlib
        for filename, item in json.loads(source.read_text())["files"].items():
            if filename.endswith((".safetensors","tokenizer.json","config.json")):
                with (model/filename).open("rb") as f:
                    if hashlib.file_digest(f,"sha256").hexdigest()!=item["sha256"]:
                        raise ValueError(f"checkpoint mismatch: {filename}")
        run_pair_series("transformers", out, lambda e, path:[sys.executable, *sys.argv,e,path],
                        dict(model=model.name, checkpoint_manifest_sha256=sha256(source.read_bytes()).hexdigest(),
                             precision="BF16", prompt=PROMPT, pcm_sha256=sha256(pcm).hexdigest(),
                             rgb_sha256=sha256(RED).hexdigest(), transformers=version("transformers"),
                             torch=version("torch"), binary_sha256=sha256(binary.read_bytes()).hexdigest(),
                             plugin_sha256=sha256((plugin/"worker").read_bytes()).hexdigest()))
        from whisper_bench import wer
        import re
        for file in out.glob("[1-5]-*.json"):
            quality = json.loads(file.read_text())["quality"]
            speech = quality["audio"].removeprefix("The transcription of the recording is: ")
            def mentions(key, word):
                return re.search(r"\b"+word+r"\b", quality[key].lower()) is not None

            if (wer("And so my fellow Americans ask", speech) > .10
                    or not mentions("joint","red") or not (mentions("joint","speech") or mentions("joint","speaking"))
                    or not mentions("red","red") or mentions("red","blue")
                    or not mentions("blue","blue") or mentions("blue","red")):
                raise SystemExit(f"quality failed: {file}")
