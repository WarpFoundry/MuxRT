"""Compare checkpoint effects and same-precision engine drift on identical token prefixes."""
from argparse import ArgumentParser
from math import expm1, fsum
from pathlib import Path

from check_answer_likelihood import identity, metrics, validate
from check_client_burst import read
from check_decode_likelihood import phases
from corpus_likelihood import CONTINUATION, DOCUMENTS, PREFIXES, passages
from staggered_panel import schedule_digest

DIGEST = "622cfb1cecaf6d2bf62baca09e186e358ea864abd82b40e06b74c92811638d9e"
WORKER = "9fc7420d21b241ced48e79754fa8f07baf33cc1f55d7aa08f387d2f3f181473d"
PLUGIN = "f0ac766e339cc2afd18c535718282a29128cbd7f2171450f9b5dd1329ac66f6e"


def target_hits(rows):
    # vLLM trace replay includes the forced token in its logprob map.
    # Map iteration order on ties is not a free-generation tie breaker.
    return {i for i, (_, _, target, best) in enumerate(rows) if target == best}


def measure(folder, model, mode):
    panel = list(passages(model))
    if schedule_digest(panel) != DIGEST:
        raise ValueError("changed passages or tokenizer")
    native, stock = [read(folder, mode + "-" + key) for key in ("native", "stock")]
    if native["files"] != identity(model)["files"]:
        raise ValueError("wrong local checkpoint")
    layout = "projection-cache-36" if mode == "bf16" else "fp4-all"
    validate(mode, panel, native, stock, worker=WORKER, replay=True, profile=(PLUGIN, layout))
    first, decode = phases(panel, native["graphs"])
    if len(first) != 24 or len(decode) != 3048:
        raise ValueError("wrong step counts")
    rows = [native["rows"], stock["rows"]]
    for key, scores in zip(("muxrt", "vllm"), rows, strict=True):
        stats = metrics(scores)
        stats["recorded_id_matches"] = stats.pop("correct")
        stats["max_probability_hits"] = len(target_hits(scores))
        print(mode, key, stats)
    a, b = map(target_hits, rows)
    errors = [abs(x[2]-y[2]) for x, y in zip(*rows, strict=True)]
    print(mode, "max probability hits exclusive to MuxRT / vLLM", len(a-b), len(b-a),
          "target NLL absolute error mean / max", fsum(errors)/len(errors), max(errors))
    return rows


def paired_losses(base, packed):
    if not base or len(base) % CONTINUATION:
        raise ValueError("incomplete passages")
    deltas = []
    for x, y in zip(base, packed, strict=True):
        if x[1] != y[1]:
            raise ValueError("different target tokens")
        deltas.append(y[2] - x[2])
    worse = sum(fsum(deltas[i:i+CONTINUATION]) > 0 for i in range(0, len(deltas), CONTINUATION))
    return 100 * expm1(fsum(deltas)/len(deltas)), worse


def gate_control(folder, bf16, reference):
    panel = list(passages(bf16))
    gate = read(folder, "bf16-gate")
    stock = read(folder, "bf16-stock")
    validate("bf16", panel, gate, stock, worker=WORKER, replay=True, profile=(PLUGIN, "gate-cache-36"))
    if gate["free_mib"] != 12800:
        raise ValueError("unexpected control budget")
    phases(panel, gate["graphs"])
    if gate["rows"] != reference[0]:
        raise ValueError("BF16 cache choice changed a recorded token or probability")
    print("gate-only BF16 matched all", len(gate["rows"]), "recorded positions")


def compare(folder, bf16, nvfp4, gate=False):
    reference = measure(folder, bf16, "bf16")
    if gate:
        gate_control(folder, bf16, reference)
    if nvfp4 is None:
        return
    quantized = measure(folder, nvfp4, "nvfp4")
    size = len(PREFIXES) * CONTINUATION
    for engine, base, packed in zip(("muxrt", "vllm"), reference, quantized, strict=True):
        delta, worse = paired_losses(base, packed)
        print(engine, "PPL change %", round(delta, 3), "higher loss passages", worse)
        a, b = target_hits(base), target_hits(packed)
        print(engine, "max probability hits lost / gained", len(a-b), len(b-a))
        for i, name in enumerate(DOCUMENTS):
            span = slice(i*size, (i+1)*size)
            print(engine, name, "BF16 / NVFP4 PPL",
                  *(metrics(rows[span])["perplexity"] for rows in (base, packed)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path, nargs="?")
    parser.add_argument("--gate", action="store_true")
    compare(**vars(parser.parse_args()))
