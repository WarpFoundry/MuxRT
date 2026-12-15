"""Paired English Whisper-tiny benchmark with host PCM and decoded text."""
import os
import subprocess
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from paired import measure, run_pair_series
from whisper_reference import audio, external, JFK, TEXT, WEIGHTS


def wer(reference, text):
    def words(s):
        return re.findall(r"[a-z0-9]+", s.lower())
    ref, got = words(reference), words(text)
    old = list(range(len(got)+1))
    for i, word in enumerate(ref):
        new = [i+1]
        for j, candidate in enumerate(got):
            new.append(min(old[j]+(candidate != word), new[-1]+1, old[j+1]+1))
        old = new
    return old[-1]/len(ref)


def run(engine, binary, model, folder, wav, output):
    pcm = audio(wav)
    worker = None
    if engine == "native":
        os.environ.pop("MUXRT_MODEL_PLUGINS", None)
        worker = subprocess.Popen([binary, "transcribe", model, "-"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE)

        def transcription():
            worker.stdin.write(len(pcm).to_bytes(4, "little"))
            worker.stdin.write(pcm)
            worker.stdin.flush()
            reply = json.loads(worker.stdout.readline())
            if reply["truncated"]:
                raise ValueError("transcript truncated")
            return reply["text"]
    else:
        transcription = external(folder, pcm)
    try:
        row, text = measure(transcription)
        row.update(text=text, wer=wer(TEXT, text), units=len(pcm)/32000.)
        output.write_text(json.dumps(row))
    finally:
        if worker:
            worker.stdin.close()
            if worker.wait(timeout=30):
                raise RuntimeError("native worker failed")


if __name__ == "__main__":
    binary, model, folder, wav, out = map(Path, sys.argv[1:6])
    if len(sys.argv) == 8:
        run(sys.argv[6], binary, model, folder, wav, Path(sys.argv[7]))
    else:
        from importlib.metadata import version
        reference = Path(__file__).resolve().parents[2]/"evidence/whisper-tiny/reference.json"
        expected = json.loads(reference.read_text())
        if sha256((model/"model.safetensors").read_bytes()).hexdigest() != WEIGHTS:
            raise ValueError("unexpected native checkpoint")
        if sha256((folder/"model.bin").read_bytes()).hexdigest() != expected["fp16"]:
            raise ValueError("unexpected converted weights")
        plugin = binary.resolve().parents[1]/"plugins/whisper/worker"
        run_pair_series("faster-whisper", out, lambda e, dest: [sys.executable, *sys.argv, e, dest],
                        dict(checkpoint=WEIGHTS, fp16=expected["fp16"], wav=JFK,
                             faster_whisper=version("faster-whisper"), ctranslate2=version("ctranslate2"),
                             precision="FP16", throughput_unit="audio seconds per second",
                             binary_sha256=sha256(binary.read_bytes()).hexdigest(),
                             plugin_sha256=sha256(plugin.read_bytes()).hexdigest()))
        for i in range(1, 6):
            a, b = [json.loads((out/f"{i}-{name}.json").read_text())["wer"]
                    for name in ("native", "faster-whisper")]
            if a > .10 or a > b+.02:
                raise SystemExit("Whisper quality gate failed")
