"""Prepare or check the FP16 faster-whisper comparator offline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import wave

WEIGHTS = "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395"
JFK = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
TEXT = ("And so my fellow Americans ask not what your country can do for you "
        "ask what you can do for your country")


def audio(path):
    if sha256(path.read_bytes()).hexdigest() != JFK:
        raise ValueError("expected the 11 second JFK fixture")
    with wave.open(str(path)) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected 16 kHz mono PCM16")
        return f.readframes(f.getnframes())


def external(folder, pcm):
    import numpy as np
    from faster_whisper import WhisperModel
    model = WhisperModel(str(folder), device="cuda", compute_type="float16",
                         local_files_only=True)
    signal = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768.

    def transcribe():
        segments, _ = model.transcribe(signal, language="en", task="transcribe",
                                       beam_size=1, best_of=1, temperature=0.,
                                       without_timestamps=True, vad_filter=False,
                                       condition_on_previous_text=False)
        return "".join(s.text for s in segments).strip()

    return transcribe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--convert", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.convert:
        from ctranslate2.converters import TransformersConverter
        if sha256((args.convert/"model.safetensors").read_bytes()).hexdigest() != WEIGHTS:
            raise ValueError("unexpected Whisper checkpoint")
        converter = TransformersConverter(str(args.convert), load_as_float16=True,
                                          copy_files=["tokenizer.json", "preprocessor_config.json"])
        converter.convert(str(args.folder), quantization="float16")
    else:
        import ctranslate2
        import faster_whisper
        text = external(args.folder, audio(args.check))()
        print(json.dumps(dict(text=text, reference=TEXT, faster_whisper=faster_whisper.__version__,
                              ctranslate2=ctranslate2.__version__, checkpoint=WEIGHTS, wav=JFK,
                              fp16=sha256((args.folder/"model.bin").read_bytes()).hexdigest()),
                         indent=2))
