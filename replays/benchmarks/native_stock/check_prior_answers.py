"""Rescore prior four-way BF16 requests without reusing historical speed measurements."""
from argparse import ArgumentParser
import json
from pathlib import Path

from tokenizers import Tokenizer
from check_client_burst import correct_answers, measure_stream, read, verify, verify_panel_output
from staggered_panel import identity, schedule_digest, sequence_groups
from vllm_runtime import bf16_kv_bytes


def audit(current, previous, model, profile, engine, seed, *, deployment=None):
    panel, tasks = sequence_groups(model, profile, seed)
    expected = dict(identity(model), seed=seed, schedule=schedule_digest(panel))
    kv_bytes = bf16_kv_bytes(json.loads((model/"config.json").read_text()), 4)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))

    def solved(run, name):
        verify(run, expected, name, "bf16", kv_bytes)
        _, _, outputs, _ = measure_stream(panel, run["trials"], 4, run["single"])
        verify_panel_output(name, outputs)
        return correct_answers(tokenizer, outputs, tasks, profile)

    baseline = [solved(read(previous, tag+"-"+engine), engine) for tag in ("bf16","bf16-reverse")]
    required = set.union(*baseline)
    replay = read(current, f"history-{seed}")
    live = read(current, "bf16-muxrt")
    for key in ("worker", "plugin", "layout", "layout_timing", "native_limit_mib", "version"):
        if replay[key] != live[key]:
            raise ValueError(f"native deployment changed on historical prompts: {key}")
    for key in ("bf16_reduction", "paged_kv_dtype", "paged_kv_bytes", "paged_accumulation",
                "paged_logits_dtype", "paged_activation_dtype"):
        if replay.get(key) != live.get(key):
            raise ValueError(f"native precision changed on historical prompts: {key}")
    retained = solved(replay, "muxrt")
    print(model.name, seed, engine, "deployment", deployment or engine, "required", len(required),
          "native", len(retained), "lost", sorted(required-retained), "gained", sorted(retained-required))
    return required <= retained


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("current", "previous", "model", "profile"):
        parser.add_argument(name, type=Path)
    parser.add_argument("engine", choices=("sglang", "vllm"))
    parser.add_argument("seed", type=int)
    raise SystemExit(0 if audit(**vars(parser.parse_args())) else 1)
