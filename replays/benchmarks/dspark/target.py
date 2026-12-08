"""Reference target package used by the DSpark comparison."""

import json
from pathlib import Path


def prepare_runtime(root):
    revision = Path(root) / "fp8_kernel_revision.txt"
    if revision.is_file():
        from huggingface_hub import hf_hub_download
        from kernels import get_local_kernel
        from transformers.integrations.hub_kernels import _KERNEL_MODULE_MAPPING

        # Resolve this exact CUDA build without a network request in the model worker.
        metadata = hf_hub_download(
            "kernels-community/finegrained-fp8", "build/torch-cuda/metadata.json",
            revision=revision.read_text().strip(), local_files_only=True,
        )
        _KERNEL_MODULE_MAPPING["finegrained-fp8"] = get_local_kernel(Path(metadata).parents[2], "finegrained_fp8")


def bind_overlay(model, root):
    path = root / "torchao/metadata.json"
    if path.is_file():
        if Path(__file__).with_name("torchao_weights.py").is_file():
            from .torchao_weights import bind
        else:
            from axonmill.runtime.torchao_weights import bind
        bind(model, root, json.loads(path.read_text()))


def load(context):
    import torch
    from transformers import AutoModelForCausalLM

    prefill = context.get("stage_providers", {}).get("prefill", {}).get("prepare")
    if prefill is None:
        prepare_runtime(context["root"])
    else:
        prefill = prefill(context["root"], prepare_runtime)
    device = "cuda" if context["device"].startswith("cuda:") else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        Path(context["root"]) / "target", dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True,
    ).to(device).eval()

    root = Path(context["root"])
    bind_overlay(model, root)
    if (root / "fp8_shared_input.py").is_file():
        from .fp8_shared_input import bind
        bind(model)
    if (root / "fp8_packed.py").is_file():
        from .fp8_packed import bind
        bind(model)
    if (root / "vocab_precision.py").is_file():
        from .vocab_precision import bind
        bind(model)
    graph_config = root / "verifier_graph.json"
    graph_options = json.loads(graph_config.read_text()) if graph_config.is_file() else None
    if (root / "target_norm.py").is_file():
        from .target_norm import bind
        config = root / "norm_config.json"
        settings = json.loads(config.read_text()) if config.is_file() else {"fuse_reduction": True}
        if graph_options is not None:
            if (root / "graph_norm.py").is_file():
                from .graph_norm import bind as bind_graph_norm
            else:
                from axonmill.runtime.graph_norm import bind as bind_graph_norm
            extension = graph_options.get("extension_width", 0)
            draft_width = json.loads((root / "draft/config.json").read_text())["block_size"]
            draft_width = graph_options.get("proposal_horizon", draft_width)
            tree_width = sum(graph_options.get("branch_lengths") or [1] * draft_width) if graph_options.get("side_branches") else 0
            width = max(extension, draft_width + tree_width) + 1
            bind_graph_norm(model, width, settings["fuse_reduction"], classes=("Qwen3RMSNorm",))
        else:
            bind(model, root, settings)
    if (root / "projections.py").is_file():
        from .projections import bind_qwen3
        bind_qwen3(model)

    graph_config = root / "mlp_graph.json"
    mlp = json.loads(graph_config.read_text()) if graph_config.is_file() else {}

    def bind_graph(module, role, extra_width):
        if mlp.get("on") in (role, "both"):
            from .mlp_graph import bind
            bind(module, root, {"widths": [mlp["draft_width"] + extra_width], "prewarm": True})

    bind_graph(model, "target", 1)

    prepare = None
    if (root / "chat_request.py").is_file():
        from transformers import AutoTokenizer
        from .chat_request import chat_preparer
        tokenizer = AutoTokenizer.from_pretrained(root / "target", local_files_only=True)
        capacity = context.get("plan", {}).get("context", model.config.max_position_embeddings)
        prepare = chat_preparer(model, tokenizer, capacity)

    @torch.inference_mode()
    def generate(task, payload):
        formatter = None
        if task != "spec-generate" and prepare is not None:
            prepared = prepare(task, payload)
            if prepared is not None:
                payload, formatter = prepared
        if (task != "spec-generate" and formatter is None) or payload.get("temperature", 0) != 0:
            raise ValueError("expected greedy spec-generate")
        ids = torch.tensor([payload["input_ids"]], device=device)
        output = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
            max_new_tokens=payload["max_new_tokens"], eos_token_id=payload["stop_ids"] or None,
            pad_token_id=model.generation_config.pad_token_id,
        )
        result = dict(token_ids=output[0, ids.shape[1]:].tolist())
        return formatter(result) if formatter is not None else result

    def warm_boundary(plan):
        ids = [model.config.bos_token_id] * max(1, int(plan["context"]) - 2)
        output = generate("spec-generate", dict(input_ids=ids, max_new_tokens=2, stop_ids=[]))
        return dict(input_tokens=len(ids), output_tokens=len(output["token_ids"]))

    prediction_factory = None
    project_tree = None
    rank_candidates = None

    def build_draft_selector(draft):
        bind_overlay(draft, root / "draft_operators")
        bind_graph(draft, "draft", 0)
        if (root / "draft_norm.py").is_file():
            from .draft_norm import bind
            bind(draft, root, {"fuse_reduction": True})
        build = rank_candidates
        if build is None:
            if not (root / "markov_selector.py").is_file():
                return None
            from .markov_selector import build
        selector = build(draft)
        return project_tree(draft, selector) if project_tree is not None else selector

    if graph_options is not None:
        if (root / "dense_verifier.py").is_file():
            from .dense_verifier import DenseVerifier
        else:
            from axonmill.runtime.dense_verifier import DenseVerifier
        capacity = graph_options["capacity"]
        graph = None

        def open_verifier(layers, width, length, parents=None):
            nonlocal graph
            # The body graph captures decoder-block outputs. HF's final hidden
            # state is post-norm, and its embedding tap precedes block zero.
            if length + width > capacity or min(layers) < 0 or max(layers) >= model.config.num_hidden_layers - 1:
                return None
            if graph is None:
                if (root / "fp8_graph.py").is_file():
                    from .fp8_graph import bind as bind_fp8_graph
                    if graph_options.get("column_tile"):
                        bind_fp8_graph(model, width, column_tile=graph_options["column_tile"])
                    else:
                        bind_fp8_graph(model, width)
                if parents:
                    from .dense_tree_verifier import DenseTreeVerifier
                    options = {"compact_columns": True} if graph_options.get("compact_tree_columns") else {}
                    if prediction_factory is not None:
                        options["prediction_factory"] = prediction_factory
                    graph = DenseTreeVerifier(model, layers, capacity, parents, **options)
                else:
                    options = {"prediction_factory": prediction_factory} if prediction_factory is not None else {}
                    graph = DenseVerifier(model, layers, capacity, **options)
            return graph.open()

        generate.open_dspark_verifier = open_verifier
        if graph_options.get("side_branches"):
            generate.open_dspark_tree_verifier = lambda layers, parents, length: open_verifier(
                layers, len(parents), length, parents)

    if "stage_providers" in context:
        def bind_stages(selected):
            nonlocal project_tree, prediction_factory, rank_candidates
            confirmed = {}
            for stage, slots in selected.items():
                for slot, provider in slots.items():
                    build = context["stage_providers"][stage][slot]
                    if (stage, slot) == ("verify", "attention"):
                        build(model)
                    elif (stage, slot) == ("prefill", "prepare"):
                        limit = context["plan"].get("context", model.config.max_position_embeddings)
                        context["register_plugin_warmup"](provider, prefill(model, limit))
                    elif (stage, slot) == ("verify", "prediction"):
                        prediction_factory = build(model.get_output_embeddings())
                    elif (stage, slot) == ("propose", "kv_cache"):
                        generate.new_dspark_draft_cache = build
                    elif (stage, slot) == ("propose", "rank"):
                        rank_candidates = build
                    elif (stage, slot) == ("propose", "tree_projection"):
                        project_tree = build
                    else:
                        raise ValueError(f"unsupported target slot {stage}.{slot}")
                    confirmed.setdefault(stage, {})[slot] = provider
            return confirmed

        generate.bind_stages = bind_stages
    generate.prepare_speculative_request = prepare
    generate.build_draft_selector = build_draft_selector
    generate.fixed_warmup = warm_boundary
    generate.speculative_target = model
    return generate
