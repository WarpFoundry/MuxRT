"""Verify Whisper graph ownership, greedy boundaries and an overlapping private decoder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
import wave


def attention_error(release, model, torch):
    """Compare masked prefixes and partial final tiles with the original FP32 operation."""
    single_query = release.module("worker.whisper_single_query").SingleQuery
    device = model.weight("decoder.embed_tokens.weight").device
    random = torch.Generator(device=device).manual_seed(43)
    heads = model.decoder_heads
    width = model.weight("decoder.embed_tokens.weight").shape[1] // heads
    worst = 0.
    for length in (1, 31, 33, model.max_target, model.weight("encoder.embed_positions.weight").shape[0]):
        pair = [torch.randn((1, heads, length, width), device=device, generator=random) for _ in range(2)]
        query = torch.randn((1, heads, 1, width), device=device, generator=random)
        for causal in (False, True):
            attention = single_query(pair[0], causal=causal)
            for pos in {0, length // 2, length - 1}:
                expected = torch.nn.functional.scaled_dot_product_attention(
                    query, *(t[:, :, :pos + 1] if causal else t for t in pair))
                got = attention(query, pair, torch.tensor(pos, device=device))
                torch.testing.assert_close(got, expected, atol=3e-6, rtol=1e-5)
                worst = max(worst, (got - expected).abs().max().item())
    return worst


def time_first_token(decode, cases, repeats, synchronize):
    """Time opening a ready decoder through its first host-visible token."""
    samples = {name: [] for name, *_ in cases}
    for iteration in range(10 + repeats):
        offset = iteration % len(cases)
        for name, audio, prefix, expected in cases[offset:] + cases[:offset]:
            synchronize()
            start = perf_counter_ns()
            sequence = decode(audio, prefix)
            try:
                token, private_bytes = next(sequence)
                elapsed_us = (perf_counter_ns() - start) / 1000
            finally:
                sequence.close()
            assert token == expected and private_bytes == 0
            if iteration >= 10:
                samples[name].append(elapsed_us)
    return samples


def audit(package, wav, timed_starts=0):
    paths = package / "worker"
    sys.path.insert(0, str(paths))
    _REPO = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
    import numpy as np
    import torch
    from runtime.release_modules import ReleaseModules
    from worker import load

    target = json.loads((package / "muxrt_model.json").read_bytes())["targets"]["cuda"]
    device = "cuda:" + os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    options = {k: str(package / v.removeprefix("@release/")) if isinstance(v, str) and v.startswith("@release/") else v
               for k, v in target["worker_options"].items()}
    backend = load(dict(tasks=["asr", "asr-stream"], compute=[device], options=options,
                        resident_mib={device: target["resident_mib"]["$device"]}))
    m = backend.model
    with torch.inference_mode(), wave.open(str(wav)) as stream:
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype("float32") / 32768
        def audio(raw):
            mel = m.features(raw, sampling_rate=16000, return_tensors="pt").input_features.cuda()
            return m.encode(mel)
        a, b = audio(samples), audio(samples[:16000][::-1].copy())
        prefix, _ = m.settings(dict(language="en", sample_rate=16000))
        other, _ = m.settings(dict(language="zh", sample_rate=16000))
        count = m.max_target - len(prefix) + 1
        def take(tokens, steps):
            try:
                return [next(tokens)[0] for _ in range(steps)]
            finally:
                tokens.close()
        reference_a = take(m.decode_tokens(a, prefix), count)
        reference_b = take(m.decode_tokens(b, other), 32)
        shorter = prefix[:-1]
        short_reference = take(m.decode_tokens(a, shorter), 8)
        name = target["stage_composition"]["stages"]["decode"]["tokens"]["provider"]
        release = ReleaseModules(package)
        binder = release.stage_providers({"decode": {"tokens": name}}, target["stage_entrypoints"])
        warmup = binder["decode"]["tokens"](backend)
        startup = warmup(target["stage_composition"]["providers"][name]["warmup"])
        assert startup["ready"]
        owner = m.decode_tokens(a, prefix)
        peer = m.decode_tokens(b, other)
        for i in range(12):
            a_token, a_bytes = next(owner)
            b_token, b_bytes = next(peer)
            assert (a_token, b_token) == (reference_a[i], reference_b[i])
            assert a_bytes == 0 and b_bytes > 0
        owner.close()
        replacement = m.decode_tokens(a, prefix)
        for i in range(12, 32):
            assert next(replacement) == (reference_a[i - 12], 0)
            assert next(peer)[0] == reference_b[i]
        peer.close()
        replacement.close()
        assert take(m.decode_tokens(b, other), 32) == reference_b
        assert take(m.decode_tokens(a, shorter), 8) == short_reference
        assert take(m.decode_tokens(a, prefix), count) == reference_a
        timed = {}
        if timed_starts:
            cases = [("en", a, prefix, reference_a[0]), ("zh", b, other, reference_b[0]),
                     ("short", a, shorter, short_reference[0])]
            timed["first_token_us"] = time_first_token(m.decode_tokens, cases, timed_starts, torch.cuda.synchronize)
        return dict(provider=name, startup=startup, **timed, max_attention_error=attention_error(release, m, torch), final_position=m.max_target - 1, consecutive_tokens=count,
                    interleaved_private_tokens=32, shorter_prefix_tokens=8, cancelled_and_reacquired=True,
                    sequence_sha256=hashlib.sha256(json.dumps(reference_a).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "wav", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--timed-starts", type=int, default=0, help="measure this many first tokens per input after warmup")
    args = parser.parse_args()
    if args.timed_starts < 0:
        parser.error("--timed-starts must be nonnegative")
    args.output.write_text(json.dumps(audit(args.package, args.wav, args.timed_starts), indent=2) + "\n")
