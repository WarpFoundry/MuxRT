"""Exercise the installed file adapters and independent framed recordings."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

from PIL import Image
from omni_bench import PROMPT
from whisper_reference import audio, TEXT
from whisper_bench import wer


def verify(binary, root, wav, tmp):
    omni = root / "Qwen2.5-Omni-3B"
    whisper = root / "whisper-tiny"
    pcm = audio(wav)
    clip = tmp / "clip.wav"
    with wave.open(str(clip), "wb") as dst:
        dst.setparams((1, 2, 16000, 0, "NONE", ""))
        dst.writeframes(pcm[:128000])
    red, blue = tmp / "red.png", tmp / "blue.jpg"
    Image.new("RGB", (224, 168), "red").save(red)
    Image.new("RGB", (168, 224), "blue").save(blue)

    def chat(prompt, **files):
        args = [binary, "chat", omni, prompt, "32"]
        for role, path in files.items():
            args.extend(["--attach", role, path])
        return subprocess.check_output(args, text=True).strip()

    results = dict(
        png=chat("What is the dominant color?", image=red),
        wav=chat("Transcribe this recording.", audio=clip),
        joint=chat(PROMPT, image=blue, audio=clip),
        asr=subprocess.check_output([binary, "transcribe", whisper, wav], text=True).strip(),
        inputs={p.name: sha256(p.read_bytes()).hexdigest() for p in [red, blue, clip]},
    )
    # Compare a repeated recording across two dissimilar intervening inputs.
    recordings = [pcm, pcm[:128000], bytes(32000), pcm]
    frames = b"".join(len(x).to_bytes(4, "little")+x for x in recordings)
    rows = subprocess.check_output([binary, "transcribe", whisper, "-"], input=frames)
    results["framed"] = replies = list(map(json.loads, rows.splitlines()))
    print(json.dumps(results, indent=2))
    joint = results["joint"].lower()
    if ("red" not in results["png"].lower() or "blue" not in joint
            or not any(w in joint for w in ("speaking", "speech"))
            or "fellow americans" not in results["wav"].lower()
            or wer(TEXT, results["asr"]) > .10 or len(replies) != 4
            or replies[0] != replies[-1] or any(row["truncated"] for row in replies)
            or replies[2]["text"].strip() or "fellow americans" not in replies[1]["text"].lower()
            or wer(TEXT, replies[0]["text"]) > .10 or replies[0] in replies[1:3]):
        raise ValueError("file or framed audio regression")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        verify(*map(Path, sys.argv[1:]), Path(folder))
