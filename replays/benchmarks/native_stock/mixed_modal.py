"""Run the archive's cooperative scheduler with a speech job in each panel."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from omni_bench import make_prompt, PROMPT, RED
from whisper_reference import audio, TEXT
from whisper_bench import wer


def panel(binary, root, jobs, check):
    with TemporaryDirectory() as d:
        tmp = Path(d)
        models = []
        for i, name in enumerate(dict.fromkeys(j["model"] for j in jobs)):
            dest = tmp/str(i)
            subprocess.run([binary, "import", root/name, dest], check=True, stdout=subprocess.DEVNULL)
            models.append(dict(path=f"{i}/package", device="gpu", prewarm=True))
        path = tmp/"deploy.json"
        path.write_text(json.dumps(dict(models=models)))
        raw = "".join(json.dumps(job)+"\n" for job in jobs)
        start = perf_counter()
        output = subprocess.check_output([binary, "run", path], input=raw, text=True)
        elapsed = perf_counter()-start
        rows = {}
        for row in map(json.loads, output.splitlines()):
            key = row["id"]
            if "ok" not in row:
                raise RuntimeError(row.get("error"))
            if key in rows:
                raise ValueError("duplicate reply")
            rows[key] = check(key, row["ok"])
            rows[key]["phases"] = [s["phase"] for s in row["trace"]]
        if set(rows) != {job["id"] for job in jobs}:
            raise ValueError("missing replies")
        return dict(models=[j["model"] for j in jobs], seconds=elapsed, outputs=rows)


def main(binary, root, wav, ref, isolated=None):
    pcm = audio(wav)
    inputs = np.load(ref/"0-initial.npy").flatten().tolist()
    ev = Path(__file__).resolve().parents[2]/"evidence"
    expected = json.loads((ev/"sd15/quality.json").read_text())[0]
    if isolated is not None:
        current = json.loads(isolated.read_text())[0]
        if (current["prompt"] != expected["prompt"] or not current["psnr_db"] >= 20
                or not current["ssim"] >= .85):
            raise ValueError("unqualified isolated image")
        expected = current
    omni = "Qwen2.5-Omni-3B"
    speech = "whisper-tiny"
    def text(model, profile, prompt, key, media):
        desc = json.loads((binary.resolve().parents[1]/"plugins"/profile/"plugin.json").read_text())
        tok = Tokenizer.from_file(str(root/model/"tokenizer.json"))
        ids = tok.encode(make_prompt(desc,prompt,media),add_special_tokens=False).ids
        return dict(id=key,model=model,task="generate",trace=True,
                    input=dict(input_ids=ids, max_new_tokens=32,
                               stop_ids=[tok.token_to_id(s) for s in desc["stops"]],
                               attachments={k:base64.b64encode(v).decode() for k,v in media.items()}))
    image = dict(id="sd",model="stable-diffusion-v1-5",task="text-to-image",trace=True,
                 input=dict(noise=inputs,steps=20,guidance=7.5,prompt=expected["prompt"]))
    asr = dict(id="asr",model=speech,task="transcribe",trace=True,
               input=dict(pcm_base64=base64.b64encode(pcm).decode()))
    both = text(omni,"omni",PROMPT,"omni",dict(pcm=pcm[:128000],rgb=RED))
    llm = text("Qwen3-0.6B","qk-norm","What is the capital of France? Answer with only the city name.",
               "llm",{})
    names = {j["id"]:j["model"] for j in [image,asr,both,llm]}

    def verify(key, output):
        if key == "sd":
            digest = sha256(bytes(output["rgb"])).hexdigest()
            if digest != expected["rgb_sha256"]:
                raise ValueError("shared image differs")
            return dict(rgb_sha256=digest)
        tok = Tokenizer.from_file(str(root/names[key]/"tokenizer.json"))
        answer = tok.decode(output["token_ids"],skip_special_tokens=True).strip()
        if key=="asr" and (output["truncated"] or wer(TEXT,answer)>.10):
            raise ValueError(answer)
        if key=="llm" and answer.strip(".").lower()!="paris":
            raise ValueError(answer)
        if key=="omni" and ("red" not in answer.lower() or not any(w in answer.lower() for w in ("speech", "speaking"))):
            raise ValueError(answer)
        return dict(text=answer)

    results = [panel(binary,root,jobs,verify) for jobs in ([image,asr,llm],[both,asr,llm])]
    if results[0]["outputs"]["sd"]["phases"].count("denoise")!=20:
        raise ValueError("incorrect denoising steps")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
