"""Compare GPU log-Mel features on the fixed 11-second speech panel."""
import json
from pathlib import Path
import subprocess
import sys

from faster_whisper.feature_extractor import FeatureExtractor
import numpy as np

from whisper_reference import audio


def main(probe, model, wav):
    pcm = audio(wav)
    signal = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768.
    expected = FeatureExtractor()(signal, padding=480000)[:, :3000].T
    raw = subprocess.check_output([probe, model], input=pcm)
    got = np.frombuffer(raw, "<f2").astype(float).reshape(3000, 80)
    delta = np.abs(got-expected)
    print(json.dumps(dict(values=got.size, mean_abs=float(delta.mean()),
                          max_abs=float(delta.max())), indent=2))
    if not delta.max() < 0.001:
        raise ValueError("log-Mel mismatch")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
