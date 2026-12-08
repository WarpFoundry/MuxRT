"""Exercise a fixed, physically smaller Qwen attention fixture and an equivalent dense control."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from tests.harness.model_sources import load_qwen_sources
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from tests.harness.package_checkpoints import serve
from safetensors import safe_open
from safetensors.torch import save_file
from tests.harness.service import ROOT, call


def fixtures(base, root):
    config = json.loads((base / "config.json").read_text())["text_config"]
    dim, hidden = config["head_dim"], config["hidden_size"]
    first, second = [
        i for i, kind in enumerate(config["layer_types"]) if kind == "full_attention"
    ][:2]
    assert config["num_attention_heads"] == 8 and config["num_key_value_heads"] == 2
    index_path = base / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())["weight_map"]
    order = [0, 4, 1, 5, 2, 6, 3]
    mapping = [i // 4 for i in order]

    def weight(layer, role):
        key = f"model.language_model.layers.{layer}.self_attn.{role}.weight"
        with safe_open(base / index[key], framework="pt") as f:
            return f.get_tensor(key)

    for name in ("pruned", "expanded-control"):
        folder = root / name
        folder.mkdir()
        expanded = name == "expanded-control"
        shapes = {
            str(first): {"num_key_value_heads": 2 if expanded else 1},
            str(second): {
                "num_attention_heads": len(order),
                "num_key_value_heads": len(order) if expanded else 2,
            },
        }
        if not expanded:
            shapes[str(second)]["q_to_kv"] = mapping
        tensors = {}
        for role in ("k_proj", "v_proj"):
            retained = weight(first, role).reshape(2, dim, hidden)[1:]
            if expanded:
                retained = retained.repeat(2, 1, 1)
            tensors[f"self_attn.{role}.weight"] = retained.reshape(-1, hidden).clone()
        save_file(tensors, folder / "first.safetensors")
        tensors = {
            "self_attn.q_proj.weight": weight(second, "q_proj")
            .reshape(8, 2 * dim, hidden)[order]
            .reshape(-1, hidden),
            "self_attn.o_proj.weight": weight(second, "o_proj")
            .reshape(hidden, 8, dim)[:, order]
            .reshape(hidden, -1)
            .contiguous(),
        }
        if expanded:
            for role in ("k_proj", "v_proj"):
                tensors[f"self_attn.{role}.weight"] = (
                    weight(second, role)
                    .reshape(2, dim, hidden)[mapping]
                    .reshape(-1, hidden)
                )
        save_file(tensors, folder / "second.safetensors")
        (folder / "variant.json").write_text(
            json.dumps(
                {
                    "layers": len(config["layer_types"]),
                    "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
                    "layer_shapes": shapes,
                    "tensor_overlays": {
                        str(first): "first.safetensors",
                        str(second): "second.safetensors",
                    },
                }
            )
        )


def verify_layout(base, folder):
    load_qwen_sources()
    from layout import TensorIndex, describe, schema_id

    config = json.loads((base / "config.json").read_text())["text_config"]
    index = TensorIndex(base, folder)
    layers = describe(config, index)
    layer = next(item for item in layers if "q_to_kv" in item)
    number = str(layer["layer"])
    override = index.variant["layer_shapes"][number]
    # The base configuration may already carry the Q width. The overlay only changes its wiring.
    config["layer_shapes"] = {
        number: {"num_attention_heads": override.pop("num_attention_heads")}
    }
    assert describe(config, index) == layers
    override["q_to_kv"] = [1, 0, 1, 0, 1, 0, 1]
    assert schema_id(describe(config, index)) != schema_id(layers)
    for invalid in ([0] * 6, [0] * 6 + [2], [False] * 7):
        override["q_to_kv"] = invalid
        try:
            describe(config, index)
        except ValueError as exc:
            assert "KV head index" in str(exc)
        else:
            raise AssertionError(f"accepted invalid layer wiring {invalid}")


def catalog(base, variant=None, fmt=None):
    command = [
        sys.executable,
        ROOT / "src/products/muxrt/tools/catalog.py",
        base,
        "--gpu-only",
        "--python",
        sys.executable,
        "--decode-batch",
        "2",
        "--context",
        "128",
        "--chunk",
        "12",
    ]
    if variant is not None:
        command += ["--variant", variant]
    if fmt:
        command += [
            "--kv-page-tokens",
            "8",
            "--kv-format",
            fmt,
            "--kv-pool-mib",
            "16",
            "--prefix-cache-mib",
            "104",
            "--prefix-share-scope",
            "variant-test",
        ]
    return json.loads(subprocess.check_output(command))


def verify_batch(sock, plan):
    def chat(ident, limit):
        request = {
            "id": ident,
            "plan": plan["id"],
            "task": "chat",
            "trace": True,
            "input": {
                "messages": [{"role": "user", "content": "List five animals."}],
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": limit,
            },
        }
        result = call(sock, request)
        assert "ok" in result, result.get("error")
        return result

    limits = (7, 9)
    references = [chat(f"single-{n}", n)["ok"] for n in limits]
    with ThreadPoolExecutor(2) as clients:
        pending = [clients.submit(chat, f"batched-{n}", n) for n in limits]
        results = [f.result() for f in pending]
    widths = [
        t["resources"]["batch_requests"]
        for r in results
        for t in r["trace"]
        if t["phase"] == "decode_batch"
    ]
    assert max(widths) == 2
    single = [r["token_ids"] for r in references]
    combined = [r["ok"]["token_ids"] for r in results]
    assert all(len(tokens) == n for n, tokens in zip(limits, combined, strict=True))
    return {
        "max_width": max(widths),
        "single_tokens": single,
        "batched_tokens": combined,
        "same_greedy_tokens": single == combined,
    }


def forced_decode(plan):
    """Observe each native batch row while replaying identical tokens on its private state."""
    sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
    load_qwen_sources()
    from runner import Instance

    model = Instance(plan)
    graph = model.graph
    prompts = ["List five animals.", "What is a prime number?"]
    states = []
    for prompt in prompts:
        ident = str(len(states))
        model.open(
            {
                "task": "chat",
                "id": ident,
                "input": {
                    "messages": [{"role": "user", "content": prompt}],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 9,
                },
            }
        )
        session = model.sessions[ident]
        while session["at"] < len(session["ids"]):
            model.tick(ident)
        states.append(session["state"])
    individual = list(states)
    vocabulary = graph.weights.vocabulary
    single, batched = [], []
    # Keep both computation paths on the same history even at a greedy tie.
    for words in ([8160, 32], [513, 532], [4097, 220]):
        rows = []
        for i, token in enumerate(words):
            hidden, individual[i] = graph.forward([token], individual[i])
            rows.append(vocabulary(hidden[-1]).detach().float().cpu())
        single.append(torch.stack(rows))

        def observe(hidden):
            scores = vocabulary(hidden)
            batched.append(scores.detach().float().cpu())
            return scores

        graph.weights.vocabulary = observe
        try:
            _, states = graph.decode_many(words, states)
        finally:
            del graph.weights.vocabulary
    return torch.stack(single), torch.stack(batched)


def batch_comparison(compact, expanded):
    single, batched = forced_decode(compact)
    _, control = forced_decode(expanded)

    def compare(source, candidate):
        log_p, log_q = source.log_softmax(-1), candidate.log_softmax(-1)
        divergence = (log_p.exp() * (log_p - log_q)).sum(-1)
        return {
            "max_abs_logit": (candidate - source).abs().max().item(),
            "max_full_vocab_kl_nats": divergence.max().item(),
        }

    result = {
        "positions": single.shape[0],
        "sessions": single.shape[1],
        "vocabulary": single.shape[2],
        "compact_single_vs_batch": compare(single, batched),
        "expanded_batch_vs_compact_batch": compare(control, batched),
    }
    for row in (
        result["compact_single_vs_batch"],
        result["expanded_batch_vs_compact_batch"],
    ):
        assert row["max_full_vocab_kl_nats"] < 0.01 and row["max_abs_logit"] <= 0.5, row
    choices = torch.unique(
        torch.stack([single[-1, 0].argmax(), batched[-1, 0].argmax()])
    )
    result["third_step_first_session"] = {
        "token_ids": choices.tolist(),
        "single_argmax": single[-1, 0].argmax().item(),
        "batch_argmax": batched[-1, 0].argmax().item(),
        "single_logits": single[-1, 0, choices].tolist(),
        "batch_logits": batched[-1, 0, choices].tolist(),
    }
    return result


def migrate(root, source, target, flag):
    return json.loads(
        subprocess.check_output(
            [
                ROOT / "target/release/examples/relocate",
                root / "catalog.json",
                source["id"],
                target["id"],
                root / "request.json",
                flag,
            ],
            text=True,
            timeout=120,
        )
    )


def replay(base, root):
    seed = [42 + (13 * i) % 709 for i in range(63)]
    branch = seed[:53] + [480, 481, 482, 483, 484, 485]
    options = {"select_ids": [17, 18, 19, 20, 21, 22, 23, 24]}

    def job(plan, name, ids, share):
        data = dict(options, input_ids=ids)
        if share:
            data["prefix_share_scope"] = "variant-test"
        return {
            "id": name,
            "plan": plan["id"],
            "model": plan["model"],
            "task": "next-token",
            "input": data,
            "trace": True,
        }

    def submit(sock, plan, name, ids, share=False):
        result = call(sock, job(plan, name, ids, share))
        assert "ok" in result, result.get("error")
        return result

    env = os.environ.copy()
    reference = {}
    batch = {}
    for name, variant in [
        ("expanded", root / "expanded-control"),
        ("compact", root / "pruned"),
    ]:
        config = catalog(base, variant)
        (plan,) = config["plans"]
        with serve(root, config, env) as sock:
            reference[name] = submit(sock, plan, name, branch)["ok"]["logp"]
            if name == "compact":
                batch["continuous"] = verify_batch(sock, plan)

    def delta(x, y):
        return max(abs(a - b) for a, b in zip(x, y, strict=True))

    assert delta(reference["expanded"], reference["compact"]) < 0.125, reference
    report = {"dense_reference": reference, "formats": {}, "decode_batch": batch}
    report["continuous_forced_decode"] = batch_comparison(
        catalog(base, root / "pruned")["plans"][0],
        catalog(base, root / "expanded-control")["plans"][0],
    )
    for fmt in ["native", "int8-token-head"]:
        expanded_cfg = catalog(base, root / "expanded-control", fmt)
        with serve(root, expanded_cfg, env) as sock:
            expanded = submit(sock, expanded_cfg["plans"][0], "expanded", branch)["ok"][
                "logp"
            ]
        config = catalog(base, None, fmt)
        (original,) = config["plans"]
        (variant,) = catalog(base, root / "pruned", fmt)["plans"]
        config["plans"].append(variant)
        with serve(root, config, env) as sock:
            submit(sock, original, "base-seed", seed, True)
            base_out = submit(sock, original, "base-branch", branch, True)
            cold = submit(sock, variant, "variant-seed", seed, True)
            shared = submit(sock, variant, "variant-branch", branch, True)
            private = submit(sock, variant, "variant-private", branch)
            t = cold["trace"][0]["resources"]
            assert t["prefix_hit_tokens"] == 0
            assert shared["trace"][0]["resources"]["prefix_hit_tokens"] == 48
            assert shared["ok"] == private["ok"]
            batch[fmt] = verify_batch(sock, variant)
            residents = call(sock, {"instances": True})["instances"]
            (device,) = variant["compute"]

            block_bytes = {
                p["id"]: residents[p["id"]]["load_report"]["memory_by_domain"][device][
                    "page_bytes_per_block"
                ]
                for p in (original, variant)
            }
            per_head = 8 * 2 * (256 * 2 if fmt == "native" else 256 + 4)
            assert (
                block_bytes[original["id"]] == 12 * per_head
                and block_bytes[variant["id"]] == 11 * per_head
            )
            assert t["kv_pages"]["allocated_bytes"] == 2 * block_bytes[variant["id"]], (
                t["kv_pages"]
            )
            error = delta(private["ok"]["logp"], reference["expanded"])
            matched_error = delta(private["ok"]["logp"], expanded)
            assert error < 0.125 and matched_error < 0.125, (fmt, error, matched_error)
            record = {
                "base_block_bytes": block_bytes[original["id"]],
                "pruned_block_bytes": block_bytes[variant["id"]],
                "first_12_tokens_allocated_bytes": t["kv_pages"]["allocated_bytes"],
                "base_logp": base_out["ok"]["logp"],
                "variant_logp": private["ok"]["logp"],
                "max_abs_vs_expanded_same_format": matched_error,
                "max_abs_vs_expanded_dense": error,
                "max_abs_vs_base": delta(base_out["ok"]["logp"], private["ok"]["logp"]),
                "first_hit": 0,
                "same_variant_hit": 48,
                "shared_equals_private": True,
                "schema": variant["options"]["state_schema_sha256"],
                "compute": device,
            }

        request = job(variant, "migrate", branch, False)
        del request["plan"]
        path = root / "request.json"
        path.write_text(json.dumps(request))

        moved = migrate(root, variant, variant, "--check-staging")
        assert moved["equal"] and moved["output"] == private["ok"]
        refused = migrate(root, variant, original, "--check-snapshot-refusal")
        record.update(
            snapshot_bytes=moved["transfer"]["snapshot"]["bytes"],
            restored_equals_cold=True,
            cross_variant_refusal=refused["snapshot_refusal"],
            source_preserved=refused["equal"],
        )
        record["forced_decode"] = batch_comparison(variant, expanded_cfg["plans"][0])
        report["formats"][fmt] = record
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fixtures(args.base, root)
        verify_layout(args.base, root / "pruned")
        result = replay(args.base, root)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
