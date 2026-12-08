"""Compare the optional captured Whisper input representation with the checkpoint frontend."""

import argparse
import json
from pathlib import Path
import sys
import wave


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "wav", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    _REPO = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_REPO / "platform/python"), str(_REPO)]
    sys.path.insert(0, str(args.package.resolve() / "worker"))
    from whisper_stage_worker import waveform_frontend
    from transformers import WhisperFeatureExtractor
    import numpy as np
    import torch

    extractor = WhisperFeatureExtractor.from_pretrained(
        args.package / "assets/weights", local_files_only=True
    )
    with wave.open(str(args.wav)) as source:
        assert (
            source.getframerate() == extractor.sampling_rate
            and source.getnchannels() == 1
        )
        speech = (
            np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(
                "float32"
            )
            / 32768
        )
    prepare, log_mel = waveform_frontend(extractor, torch)
    rows = {}
    for name, samples in [
        ("silence", np.zeros(160, dtype=np.float32)),
        ("impulse", np.eye(1, 1600, dtype=np.float32)[0]),
        ("4s_speech", speech[: 4 * extractor.sampling_rate]),
        ("full_speech", speech),
        ("30s_boundary", np.resize(speech, extractor.n_samples)),
    ]:
        kwargs = dict(sampling_rate=extractor.sampling_rate, return_tensors="pt")
        baseline = extractor(samples, **kwargs).input_features
        waveform = prepare(samples, **kwargs).input_features.to("cuda")
        observed = log_mel(waveform).cpu()
        torch.testing.assert_close(observed, baseline, rtol=1e-4, atol=2e-4)
        rows[name] = dict(
            samples=len(samples),
            shape=list(observed.shape),
            max_abs=float((observed - baseline).abs().max()),
        )
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
