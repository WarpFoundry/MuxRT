"""Replay common prefixes at the first differing token using the unmodified target."""
import argparse
import gzip
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

from target import prepare_runtime


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return {(r["id"], r["repeat"]): r for r in map(json.loads, handle)}


def describe(logits, left, right):
    scores = logits[0, -1].float()
    choices = {}
    for name, token in (("official", left), ("candidate", right)):
        score = scores[token]
        choices[name] = dict(token=token, logit=score.item(), rank=1 + (scores > score).sum().item())
    return dict(argmax=scores.argmax().item(), choices=choices,
                official_minus_candidate=choices["official"]["logit"] - choices["candidate"]["logit"])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "official", "candidate", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--kernel-package", type=Path)
    args = p.parse_args()
    official, candidate = rows(args.official), rows(args.candidate)
    if official.keys() != candidate.keys():
        p.error("the paired traces must contain the same trials")
    if args.kernel_package:
        prepare_runtime(args.kernel_package)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    cases = {}
    for key, left in official.items():
        right = candidate[key]
        if left["input_ids"] != right["input_ids"]:
            p.error(f"prompt differs for {key}")
        x, y = left["token_ids"][0], right["token_ids"][0]
        if x == y:
            continue
        offset = next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))
        left_id, right_id = (z[offset] if offset < len(z) else None for z in (x, y))
        identity = (key[0], tuple(left["input_ids"][0]), tuple(x[:offset]), left_id, right_id)
        cases.setdefault(identity, []).append(key[1])

    results = []
    for (prompt, inputs, common, left, right), trials in cases.items():
        item = dict(id=prompt, repeats=trials, common_output_tokens=len(common), official=left, candidate=right)
        if left is not None and right is not None:
            def tensor(tokens):
                return torch.tensor([tokens], device=model.device)
            whole = model(tensor(inputs + common), use_cache=False, logits_to_keep=1)
            item["full_prefix"] = describe(whole.logits, left, right)
            cache = DynamicCache(config=model.config)
            sequential = model(tensor(inputs), past_key_values=cache, use_cache=True, logits_to_keep=1)
            for token in common:
                sequential = model(tensor([token]), past_key_values=cache, use_cache=True, logits_to_keep=1)
            item["token_at_a_time"] = describe(sequential.logits, left, right)
        results.append(item)
    args.output.write_text(json.dumps(dict(model=args.model.name, requests=len(official),
                                           differing_requests=sum(len(v) for v in cases.values()),
                                           cases=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
