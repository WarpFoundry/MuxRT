"""End-to-end BF16 routed decoder check using a local random Transformers fixture."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM


def fixture(root, mixed, head_dim):
    torch.manual_seed(17)
    cfg = Qwen3MoeConfig(vocab_size=1024, hidden_size=256, intermediate_size=512,
                         num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=head_dim, num_experts=4, num_experts_per_tok=2,
                         norm_topk_prob=mixed, moe_intermediate_size=128,
                         mlp_only_layers=[1] if mixed else [], tie_word_embeddings=False,
                         attn_implementation="eager", experts_implementation="eager")
    model = Qwen3MoeForCausalLM(cfg).eval().bfloat16()
    config = cfg.to_dict()
    config.update(architectures=["Qwen3MoeForCausalLM"],
                  eos_token_id=1, bos_token_id=0, torch_dtype="bfloat16")
    if mixed:
        config["num_experts"] = config.pop("num_local_experts")
        config["rope_theta"] = config.pop("rope_parameters")["rope_theta"]
    (root / "config.json").write_text(json.dumps(config))
    vocab = {"<|endoftext|>": 0, "<|im_end|>": 1, "<|im_start|>": 2}
    vocab.update({str(i): i for i in range(3, cfg.vocab_size)})
    Tokenizer(models.WordLevel(vocab, unk_token="<|endoftext|>")).save(str(root / "tokenizer.json"))
    weights = {}
    for key, tensor in model.state_dict().items():
        if mixed and key.endswith(("experts.gate_up_proj", "experts.down_proj")):
            prefix, name = key.rsplit(".", 1)
            for i, matrix in enumerate(tensor):
                names = ["gate_proj", "up_proj"] if name == "gate_up_proj" else [name]
                for part, block in zip(names, matrix.chunk(len(names))):
                    weights[f"{prefix}.{i}.{part}.weight"] = block.clone()
        else:
            weights[key] = tensor
    save_file(weights, root / "model.safetensors")
    return model


@torch.no_grad()
def reference(model, ids, count):
    seq = torch.tensor([ids])
    cache = None
    tokens = []
    for _ in range(count):
        result = model(seq, cache=cache, use_cache=True)
        cache = result.cache
        seq = result.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(seq.item())
    return tokens


@torch.no_grad()
def check_short_replay(model, ids, actual):
    # A four-token prompt can share its graph with four decode rows. Check
    # every decision on the actual prefix, including tied BF16 maxima.
    tokens = torch.tensor([ids + actual[:-1]])
    scores = model(tokens, use_cache=False).logits[0, len(ids)-1:]
    assert scores.shape[0] == len(actual)
    chosen = scores[torch.arange(len(actual)), actual]
    assert torch.equal(chosen, scores.amax(-1)), (chosen, scores.amax(-1))
    print("short replay first-index tie differences", (scores.argmax(-1) != torch.tensor(actual)).sum().item())


def reload_reference(root, generated):
    # Casting a whole model to BF16 can change nonpersistent buffers that
    # a loader recreates from the config. Prove the weights themselves match.
    loaded = type(generated).from_pretrained(
        root, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="eager", experts_implementation="eager").eval()
    before, after = generated.state_dict(), loaded.state_dict()
    assert before.keys() == after.keys()
    for name, tensor in before.items():
        assert tensor.dtype == after[name].dtype and torch.equal(tensor, after[name]), name
    buffers = dict(generated.named_buffers())
    for name, value in loaded.named_buffers():
        old = buffers[name]
        if old.dtype != value.dtype or not torch.equal(old, value):
            print("recreated buffer", name, old.dtype, "->", value.dtype)
    return loaded


@torch.no_grad()
def first_difference(model, ids, actual, expected):
    # Evaluate both choices with the same prefix and cache progression.
    first = next(i for i, (a, b) in enumerate(zip(actual, expected, strict=True)) if a != b)
    seq, cache = torch.tensor([ids]), None
    for i in range(first + 1):
        result = model(seq, cache=cache, use_cache=True)
        cache = result.cache
        seq = torch.tensor([[actual[i]]])
    scores = result.logits[0, -1]
    choice, best = actual[first], expected[first]
    assert scores.argmax().item() == best
    return dict(step=first + 1, choice=choice, expected=best,
                chosen_score=scores[choice].item(), best_score=scores[best].item())


def check(cli, root, mixed, head_dim, sessions, failures, audit_reload):
    model = fixture(root, mixed, head_dim)
    references = {"generated": model}
    if audit_reload:
        references["reloaded"] = reload_reference(root, model)
    target = root / "imported"
    config_path = root / "config.json"
    config = json.loads(config_path.read_text())
    for key, bad in [("num_experts_per_tok", 5), ("moe_intermediate_size", 64),
                     ("mlp_only_layers", [3])]:
        config_path.write_text(json.dumps(dict(config, **{key: bad})))
        rejected = subprocess.run([cli, "import", root, root / ("bad-" + key)],
                                  capture_output=True, text=True)
        assert rejected.returncode and "rejected checkpoint" in rejected.stderr, rejected
    config_path.write_text(json.dumps(config))
    subprocess.run([cli, "import", root, target, "--max-sessions", str(sessions)], check=True, stdout=subprocess.DEVNULL)
    name = json.loads((target / "package/muxrt_model.json").read_text())["model"]
    plan = json.loads(subprocess.check_output([cli, "resolve", target / "deploy.json"]))["plans"][0]
    options = plan["options"]
    assert options["paged_kv_dtype"] == "BF16"
    descriptor = json.loads((target / "package/plugin.json").read_text())
    assert options.get("paged_activation_dtype", "FP32") == descriptor.get("paged_activation_dtype", "FP32")
    assert options["paged_logits_dtype"] == descriptor.get("paged_logits_dtype", "FP32")
    assert plan["max_sessions"] == sessions
    capacity = plan["max_sessions"] * plan["context"]
    width = config["num_key_value_heads"] * config["head_dim"]
    assert options["paged_kv_bytes"] == 2 * 2 * capacity * width * config["num_hidden_layers"]
    jobs = []
    longest = 273 if head_dim == 64 else 1018
    for i, length in enumerate([6, 97, longest, 4, 15]):
        ids = [3 + (j * 17 + i) % 1000 for j in range(length)]
        jobs.append(dict(id=str(i), model=name, task="generate", trace=True,
                         input=dict(input_ids=ids, max_new_tokens=6)))
    payload = "".join(json.dumps(job) + "\n" for job in jobs)
    output = subprocess.check_output([cli, "run", target / "deploy.json"], input=payload, text=True)
    rows = {r["id"]: r for r in map(json.loads, output.splitlines())}
    assert len(rows) == len(jobs)
    assert sum(t["phase"] == "prefill" for t in rows["2"]["trace"]) == (longest + 255) // 256
    assert any(t["phase"] == "decode" and t["batch_width"] == sessions
               for row in rows.values() for t in row["trace"])
    for job in jobs:
        actual = rows[job["id"]]["ok"]["token_ids"]
        ids = job["input"]["input_ids"]
        assert len(actual) == 6
        for source, oracle in references.items():
            if len(ids) == 4:
                try:
                    check_short_replay(oracle, ids, actual)
                except AssertionError:
                    failures.append(dict(source=source, mixed=mixed, head_dim=head_dim,
                                         sessions=sessions, prompt=len(ids), short_replay=True))
                continue
            expected = reference(oracle, ids, 6)
            if actual != expected:
                failures.append(dict(source=source, mixed=mixed, head_dim=head_dim,
                                     sessions=sessions, prompt=len(ids),
                                     **first_difference(oracle, ids, actual, expected)))
            else:
                print(f"{source} {sessions=} {mixed=} {head_dim=} prompt={len(ids)} matched 6 tokens")
    return {key: row["ok"]["token_ids"] for key, row in rows.items()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("--audit-reload", action="store_true",
                        help="also check outputs against a fresh load of the exported checkpoint")
    args = parser.parse_args()
    failures = []
    for head_dim in (64, 128):
        for mixed in (True, False):
            results = []
            for sessions in (2, 4):
                with tempfile.TemporaryDirectory() as folder:
                    results.append(check(args.cli, Path(folder), mixed, head_dim, sessions,
                                         failures, args.audit_reload))
            assert results[0] == results[1], "changing session capacity changed generated tokens"
    if failures:
        for failure in failures:
            print("mismatch", json.dumps(failure, sort_keys=True))
        raise SystemExit(f"{len(failures)} mismatched generations")
