"""Check the paged BF16 worker on fresh pairs and prior strict-answer panels."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

from check_bf16_release import check_release
from check_client_burst import (compare, correct_answers, measure_stream, read,
                                verify, verify_panel_output)
from staggered_panel import identity, schedule_digest, sequence_groups
from vllm_runtime import bf16_kv_bytes

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT / "descriptor.json"
WORKER = "b94f0d8d50176c68231af659be2ea4510ca8df4958b94ce2ce028b25b1275bf9"


def native(folder, name):
    run = read(folder, name)
    if (run["worker"] != WORKER or run["plugin"] != sha256(PROFILE.read_bytes()).hexdigest()
            or run.get("paged_activation_dtype") != "BF16" or run.get("paged_logits_dtype") != "BF16"
            or run["native_limit_mib"] != 6144):
        raise ValueError("unexpected worker or precision policy")
    return run


def retained(model, seed):
    groups, tasks = sequence_groups(model, PROFILE, seed)
    expected = dict(identity(model), seed=seed, schedule=schedule_digest(groups))
    kv = bf16_kv_bytes(json.loads((model / "config.json").read_text()), 4)
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))

    def answers(run, engine):
        verify(run, expected, engine, "bf16", kv)
        _, _, tokens, _ = measure_stream(groups, run["trials"], 4, run["single"])
        verify_panel_output(engine, tokens)
        return correct_answers(tokenizer, tokens, tasks, PROFILE)

    if seed == 20261229:
        prior = ROOT.parent / "resident-decode/external/sglang"
        now = native(ROOT / "sglang", "bf16-muxrt")
    else:
        prior = ROOT.parent / "routed/bf16-logits/explicit/sglang" / str(seed)
        now = native(ROOT / "history", str(seed))
    current = answers(now, "muxrt")
    passes = True
    for engine in ("sglang", "muxrt"):
        required = set.union(*(answers(read(prior, tag + engine), engine)
                               for tag in ("bf16-", "bf16-reverse-")))
        print(seed, engine, "previous", len(required), "current", len(current),
              "lost", sorted(required-current), "gained", sorted(current-required))
        passes &= required <= current
    return passes


def audit(model):
    passed, release = True, []
    for engine, folder in (("sglang", "sglang"), ("vllm", "vllm-explicit")):
        directory = ROOT / folder
        for tag in ("bf16-", "bf16-reverse-"):
            native(directory, tag + "muxrt")
            cfg = read(directory, tag + engine)["runtime"]
            if engine == "sglang" and cfg.get("tied_head_equal") is not True:
                raise ValueError("missing tied head check")
            if engine == "vllm" and cfg.get("moe_backend") != "triton":
                raise ValueError("unexpected MoE backend")
        observed = []
        try:
            passed &= compare(directory, model, "bf16", 20261229, isolate_first=True,
                              budget=6144, check_order=True, engine_target=True,
                              sequence_profile=PROFILE, observations=observed, sglang=engine=="sglang")
        except ValueError as exc:
            print("Rejected", engine, exc)
            passed = False
            continue
        release.extend(dict(row, model=model.name, reference=engine) for row in observed)
    if len(release) == 4:
        drift = check_release(release)
        print("Sequences differing across native runs", drift)
        passed &= not any(drift.values())
    else:
        passed = False
    for seed in (20261217, 20261229, 20261231):
        passed &= retained(model, seed)
    print("Fresh pairs and archived answer retention:", passed)
    return passed


if __name__ == "__main__":
    sys.exit(not audit(Path(sys.argv[1])))
