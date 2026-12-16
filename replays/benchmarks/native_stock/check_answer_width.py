"""Check fixed-prefix likelihood and unforced inventory IDs at each active width."""
from argparse import ArgumentParser
import json
from math import isfinite
from pathlib import Path

from check_answer_likelihood import metrics
from check_client_burst import read, verify
from check_decode_likelihood import phases
from staggered_panel import identity, schedule_digest
from terminal_answers import prefixes
from vllm_runtime import bf16_kv_bytes


def success_set(tasks, outputs, vocab):
    correct = set()
    for (seed, _, key, _, answer), ids in zip(tasks, outputs, strict=True):
        if len(ids) != 4 or any(type(t) is not int or not 0 <= t < vocab for t in ids):
            raise ValueError("invalid inventory continuation")
        if answer == ids:
            correct.add((seed, key))
    return correct


def audit(root, model, profile):
    config = json.loads((model/"config.json").read_text())
    if config.get("quantization_config") or config.get("torch_dtype", config.get("dtype")) != "bfloat16":
        raise ValueError("expected unquantized BF16")
    vocab = config["vocab_size"]
    panel = prefixes(model, profile)
    inventory = [r for r in panel if r[1] == "inventory"]
    expected = identity(model)
    greedy = dict(expected, schedule=schedule_digest([(ids, len(y)) for *_, ids, y in inventory]))
    forced = dict(expected, schedule=schedule_digest(panel))
    controls = {}
    workers = set()
    for tag in ("vllm", "base", "span"):
        burst = read(root, tag+"-width")
        score = read(root, tag)
        engine = "vllm" if tag == "vllm" else "muxrt"
        verify(burst, greedy, engine, "bf16", bf16_kv_bytes(config, 4), max_tokens=4)
        if any(score[k] != v for k, v in forced.items()):
            raise ValueError("score probe identity changed")
        if engine == "muxrt":
            phases(panel, score["graphs"])
            for worker in (burst["worker"], score["worker"]):
                if not worker or worker in workers:
                    raise ValueError("expected distinct scoring and unmodified worker builds")
                workers.add(worker)
            if any(score[k] != burst[k] for k in ("plugin", "layout", "bf16_reduction", "sessions", "context")):
                raise ValueError("native layout or policy changed")
        else:
            runtime = dict(burst["runtime"], max_tokens=[len(r[-1]) for r in panel])
            if score["runtime"] != runtime or not score["trace"] or score["version"] != burst["version"]:
                raise ValueError("vLLM trace settings changed")
            seen = set()
            for index, ties in score["ties"]:
                if (not 0 <= index < len(score["rows"]) or index in seen or not 2 <= len(ties) < 8
                        or ties != sorted(set(ties)) or not 0 <= ties[0] <= ties[-1] < vocab
                        or score["rows"][index][0] != ties[0]):
                    raise ValueError("invalid tie receipt")
                seen.add(index)
            print("tied positions", len(seen))
        targets = (target for *_, y in panel for target in y)
        for (winner, target, loss, best), token in zip(score["rows"], targets, strict=True):
            if (token != target or not 0 <= winner < vocab or not isfinite(loss)
                    or not 0 <= best <= loss or (target == winner and loss != best)):
                raise ValueError("invalid gold-prefix score")
        offset = 0
        for seed, group, key, _, answer in panel:
            if (seed, key) in ((408024, "inventory/48/19/2"), (20261216, "inventory/24/6/0")):
                print(tag, seed, key, "winner/target/gap in nats",
                      [(a, b, round(c-d, 6)) for a, b, c, d in score["rows"][offset:offset+len(answer)]])
            offset += len(answer)
        outputs = burst["tokens"]
        by_width = {w: success_set(inventory, outputs[w], vocab) for w in ("1", "4")}
        controls[tag] = by_width
        changed = sum(a != b for a, b in zip(outputs["1"], outputs["4"], strict=True))
        print(tag, metrics(score["rows"]), "changed continuations", changed)
        print("solo only", sorted(by_width["1"]-by_width["4"]), "four only", sorted(by_width["4"]-by_width["1"]))
        for w, solved in by_width.items():
            print(w, "correct", len(solved), "lost vs matched vLLM", sorted(controls["vllm"][w]-solved),
                  "gained", sorted(solved-controls["vllm"][w]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("root", "model", "profile"):
        parser.add_argument(key, type=Path)
    audit(**vars(parser.parse_args()))
