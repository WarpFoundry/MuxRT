"""Render DeepSpec prompts, stage a two-profile package, or record serial RSI trials."""

import argparse
import json
import importlib
import sys
import os
from pathlib import Path
import shutil
import socket
import time
from types import SimpleNamespace
import uuid

HERE = Path(__file__).resolve().parent


def panel(args):
    from deepspec.data.parser import encode_chat_messages
    from deepspec.eval.base_evaluator import load_and_process_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    rows = load_and_process_dataset(args.dataset, str(args.upstream / "eval_datasets"))
    with args.output.open("x") as handle:
        for index, row in enumerate(rows[:args.samples]):
            ids = encode_chat_messages(tokenizer, [{"role": "user", "content": row["turns"][0]}],
                                       add_generation_prompt=True, enable_thinking=False)
            print(json.dumps(dict(id=f"{args.dataset}/{index}", input_ids=ids.tolist())), file=handle)


def stage(args):
    trained_width = json.loads((args.draft / "config.json").read_text())["block_size"]
    horizon = trained_width if args.proposal_horizon is None else args.proposal_horizon
    if horizon < trained_width:
        raise ValueError("proposal horizon must cover the trained draft block")
    if args.branch_lengths:
        args.side_branches = True
    if args.compact_tree_columns and not args.side_branches:
        raise ValueError("column compaction requires a resident tree verifier")
    if args.side_branches and (not args.graph_runtime or not args.selector or args.threshold != 0
                               or args.extension_width or args.lookup_width):
        raise ValueError("side branches require a bundled verifier, a top-two selector and full learned blocks")
    if args.fp8_verify_tile and not (args.fp8_packed and (args.graph_runtime or args.verifier_graph)):
        raise ValueError("explicit FP8 verifier tiling requires a packed FP8 graph profile")
    root = args.output
    root.mkdir()
    file_sets = {}
    for key, checkpoint in (("target", args.target), ("draft", args.draft)):
        dest = root / key
        dest.mkdir()
        file_sets[key] = []
        for source in sorted(checkpoint.iterdir()):
            if source.suffix not in {".json", ".safetensors", ".txt"}:
                continue
            os.link(source.resolve(), dest / source.name)
            file_sets[key].append(f"{key}/{source.name}")
    shutil.copyfile(HERE / "target.py", root / "target.py")
    shutil.copyfile(HERE.parents[2] / "src/plugins/llm/decoding/dspark.py", root / "dspark.py")
    optional_files = []
    if args.graph_runtime:
        args.verifier_graph = True
    if args.verifier_graph:
        if args.graph_runtime:
            files = ["dense_verifier.py", "speculative_graph.py", "speculative_gdn.py"]
            if args.side_branches:
                files.append("dense_tree_verifier.py")
                if args.compact_tree_columns:
                    files.append("tree_kv_columns.py")
            if args.norm and args.norm_mode != "draft":
                files.extend(["graph_norm.py", "norm.py"])
            for filename in files:
                shutil.copyfile(args.graph_runtime / filename, root / filename)
                optional_files.append(filename)
        (root / "verifier_graph.json").write_text(json.dumps({"capacity": args.context,
                "extension_width": args.extension_width, "column_tile": args.fp8_verify_tile,
                **({"compact_tree_columns": True} if args.compact_tree_columns else {}), "side_branches": args.side_branches, "branch_lengths": args.branch_lengths, "proposal_horizon": horizon}))
        optional_files.append("verifier_graph.json")
    if args.selector:
        shutil.copyfile(args.selector, root / "markov_selector.py")
        optional_files.append("markov_selector.py")
    target_operators = []
    tasks = ["spec-generate"]
    if args.chat_adapter:
        shutil.copyfile(args.chat_adapter, root / "chat_request.py")
        target_operators.append("chat_request.py")
        tasks.append("chat")
    for overlay, directory, files in ((args.mlp_overlay, "torchao", target_operators),
                                      (args.draft_overlay, "draft_operators/torchao", optional_files)):
        if overlay is None:
            continue
        meta = json.loads((overlay / "metadata.json").read_text())
        loader = overlay / "torchao_weights.py"
        if args.overlay_runtime:
            loader = args.overlay_runtime
        elif args.graph_runtime and not loader.is_file():
            loader = args.graph_runtime / "torchao_weights.py"
        if (args.graph_runtime or args.overlay_runtime) and not loader.is_file():
            raise ValueError(f"missing package weight loader: {loader}")
        if loader.is_file() and "torchao_weights.py" not in target_operators:
            shutil.copyfile(loader, root / "torchao_weights.py")
            target_operators.append("torchao_weights.py")
        (root / directory).mkdir(parents=True)
        for file in ["metadata.json", *meta["modules"].values()]:
            if Path(file).name != file:
                raise ValueError("invalid overlay filename")
            os.link(overlay / file, root / directory / file)
            files.append(f"{directory}/{file}")
    if args.fp8_packed:
        if not args.fp8_shared_input:
            raise ValueError("packed FP8 uses the base shared-input recipe on ungrouped projections")
        files = ["fp8_packed.py", "grouped.py"]
        if args.verifier_graph:
            files.append("fp8_graph.py")
            if args.fp8_verify_tile:
                files.append("fp8_verify_tile.py")
        for filename in files:
            shutil.copyfile(args.fp8_shared_input.parent / filename, root / filename)
            target_operators.append(filename)
    if args.fp8_shared_input:
        shutil.copyfile(args.fp8_shared_input, root / "fp8_shared_input.py")
        target_operators.append("fp8_shared_input.py")
    if args.fp8_kernel_revision:
        (root / "fp8_kernel_revision.txt").write_text(args.fp8_kernel_revision + "\n")
        target_operators.append("fp8_kernel_revision.txt")
    if args.vocab_precision:
        shutil.copyfile(args.vocab_precision, root / "vocab_precision.py")
        target_operators.append("vocab_precision.py")
    if args.norm:
        name = "draft_norm.py" if args.norm_mode == "draft" else "target_norm.py"
        shutil.copyfile(args.norm, root / name)
        if args.norm_mode == "draft":
            optional_files.append(name)
        else:
            target_operators.append(name)
            (root / "norm_config.json").write_text(json.dumps({"fuse_reduction": args.norm_mode == "fused"}))
            target_operators.append("norm_config.json")
    if args.mlp_graph:
        names = optional_files if args.graph_on == "draft" else target_operators
        shutil.copyfile(args.mlp_graph, root / "mlp_graph.py")
        width = horizon
        (root / "mlp_graph.json").write_text(json.dumps({"on": args.graph_on, "draft_width": width}))
        names.extend(["mlp_graph.py", "mlp_graph.json"])
    if args.group_projections:
        for filename in ("projections.py", "grouped.py", "mlp_contract.py"):
            shutil.copyfile(args.group_projections / filename, root / filename)
            target_operators.append(filename)
    core = dict(requires=["cuda"], resident_mib={"$device": args.grant_mib - 768, "cpu:0": 2048},
                session_mib={"$device": 256}, work_mib={"$device": 512}, context=args.context)
    probe = dict(input_ids=[17, 19, 23])
    ar = dict(core, profile="ar", files=["target.py", *target_operators, *file_sets["target"]])
    dspark = dict(core, profile="dspark",
                  speculative_decoding=dict(entrypoint="dspark:bind",
                                              options=dict(checkpoint="draft", confidence_threshold=args.threshold,
                                                           rounds_per_step=args.rounds_per_step,
                                                           lookup_width=args.lookup_width, lookup_ngram=args.lookup_ngram,
                                                           extension_width=args.extension_width, side_branches=args.side_branches,
                                                           branch_lengths=args.branch_lengths, proposal_horizon=args.proposal_horizon)),
                  plugin_warmups=dict(speculative_decoding=probe))
    manifest = dict(abi=1, model=args.model, tasks=tasks, entrypoint="target:load",
                    files=["target.py", "dspark.py", *target_operators, *optional_files, *file_sets["target"], *file_sets["draft"]],
                    targets=dict(cuda=[ar, dspark]))
    (root / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")


def service(sock, model, payload):
    msg = dict(id=uuid.uuid4().hex, task="spec-generate", model=model, input=payload)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(120)
        conn.connect(str(sock))
        conn.sendall(json.dumps(msg, separators=(",", ":")).encode() + b"\n")
        with conn.makefile("rb") as stream:
            reply = json.loads(stream.readline())
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["ok"]


def load_client(args):
    if args.arm == "muxrt":
        return lambda payload: service(args.socket, args.model, payload)
    import torch
    if args.arm == "ar":
        sys.path.insert(0, str(args.package.resolve().parent))
        factory = importlib.import_module(args.package.name + ".target")
        generate = factory.load(dict(root=args.package, device="cuda:0"))
        if not args.measure_decode:
            return lambda payload: generate("spec-generate", payload)

        def ordinary(payload):
            model = generate.speculative_target
            original = model.prepare_inputs_for_generation
            forwards = 0
            start = None

            def prepare(*values, **options):
                nonlocal forwards, start
                forwards += 1
                if forwards == 2:
                    torch.cuda.synchronize(model.device)
                    start = time.perf_counter_ns()
                return original(*values, **options)

            # Preserve the signature inspected by Transformers' generation validator.
            from functools import wraps
            model.prepare_inputs_for_generation = wraps(original)(prepare)
            try:
                result = generate("spec-generate", payload)
            finally:
                del model.prepare_inputs_for_generation
            result["decode_started_ns"] = start
            return result

        return ordinary
    from deepspec.eval.dspark.evaluator import Qwen3DSparkEvaluator

    settings = SimpleNamespace(target_name_or_path=str(args.target), draft_name_or_path=str(args.draft),
                               tasks=[], max_new_tokens=args.tokens, temperature=0.0,
                               confidence_threshold=args.threshold, seed=980406, tensorboard_dir=None, step=None)
    if args.package and (args.package / "fp8_kernel_revision.txt").is_file():
        sys.path.insert(0, str(args.package.resolve().parent))
        factory = importlib.import_module(args.package.name + ".target")
        factory.prepare_runtime(args.package)
    evaluator = Qwen3DSparkEvaluator(0, settings)
    if args.package and (args.package / "vocab_precision.py").is_file():
        sys.path.insert(0, str(args.package.resolve().parent))
        projection = importlib.import_module(args.package.name + ".vocab_precision")
        projection.bind(evaluator.target_model)
    if args.package:
        for model, root in ((evaluator.target_model, args.package), (evaluator.draft_model, args.package / "draft_operators")):
            if (root / "torchao/metadata.json").is_file():
                sys.path.insert(0, str(args.package.resolve().parent))
                factory = importlib.import_module(args.package.name + ".target")
                factory.bind_overlay(model, root)
    if evaluator.confidence_head_recorder is not None:
        evaluator.confidence_head_recorder.start()

    start = None
    if args.measure_decode:
        original_init = evaluator._init_context

        def timed_init(**kwargs):
            nonlocal start
            torch.cuda.synchronize(evaluator.device)
            start = time.perf_counter_ns()
            return original_init(**kwargs)

        evaluator._init_context = timed_init

    @torch.inference_mode()
    def official(payload):
        nonlocal start
        start = None
        ids = torch.tensor([payload["input_ids"]], device=evaluator.device)
        response = evaluator.generate_one_sample(input_ids=ids, stop_token_ids=payload["stop_ids"])
        tokens = response.output_ids[0, ids.shape[1]:].tolist()
        remaining = len(tokens) - 1
        accepted = 0
        for emitted, draft_count in zip(response.acceptance_lengths, response.accepted_draft_lengths, strict=True):
            accepted += min(remaining, draft_count)
            remaining -= min(remaining, emitted)
        timing = {"decode_started_ns": start} if args.measure_decode else {}
        return dict(**timing, token_ids=tokens, proposed_tokens=sum(response.proposal_lengths), accepted_tokens=accepted,
                    verification_steps=response.verify_count, verification_tokens=len(tokens) - 1)
    return official


def record(args):
    if args.arm == "muxrt" and args.socket is None:
        raise ValueError("--socket must identify the running MuxRT service")
    client = load_client(args)
    prompts = [json.loads(line) for line in args.panel.read_text().splitlines()]
    generation = json.loads((args.target / "generation_config.json").read_text())
    stops = generation["eos_token_id"]
    if isinstance(stops, int):
        stops = [stops]

    def run(row):
        timing = {"measure_decode": True} if args.measure_decode else {}
        return client(dict(**timing, input_ids=row["input_ids"][0], max_new_tokens=args.tokens,
                           temperature=0, stop_ids=stops))

    for row in prompts[:args.warmup]:
        run(row)
    with args.output.open("x") as handle:
        for repeat in range(args.repeats):
            for row in prompts:
                begin = time.perf_counter_ns()
                result = run(row)
                end = time.perf_counter_ns()
                elapsed = (end - begin) / 1e9
                if args.measure_decode:
                    start = result.pop("decode_started_ns")
                    count = len(result["token_ids"]) - 1
                    if count and (start is None or not begin <= start <= end):
                        raise ValueError("missing or inconsistent first-token timestamp")
                    result.update(decode_tokens=count, decode_elapsed_s=(end - start) / 1e9 if count else 0)
                result["token_ids"] = [result["token_ids"]]
                print(json.dumps(dict(**row, repeat=repeat, elapsed_s=elapsed, **result)), file=handle, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("panel", "stage", "record"):
        p = sub.add_parser(action)
        p.add_argument("--target", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if action == "panel":
            p.add_argument("--upstream", type=Path, required=True)
            p.add_argument("--dataset", default="gsm8k")
            p.add_argument("--samples", type=int, default=8)
        else:
            p.add_argument("--draft", type=Path, required=True)
            p.add_argument("--model", default="dspark-comparison")
            p.add_argument("--threshold", type=float, default=.3)
        if action == "stage":
            p.add_argument("--chat-adapter", type=Path, help="stage the checkpoint chat renderer for both profiles")
            p.add_argument("--lookup-width", type=int, default=0)
            p.add_argument("--proposal-horizon", type=int, help="append masked draft positions beyond the trained horizon")
            p.add_argument("--branch-lengths", nargs="+", type=int)
            p.add_argument("--side-branches", action="store_true")
            p.add_argument("--compact-tree-columns", action="store_true",
                           help="bundle the model operator that compacts resident tree KV across layers")
            p.add_argument("--graph-runtime", type=Path, help="bundle the resident verifier from this operator directory")
            p.add_argument("--fp8-verify-tile", default=0, type=int, choices=(0, 32, 64, 128))
            p.add_argument("--extension-width", type=int, default=0)
            p.add_argument("--lookup-ngram", type=int, default=5)
            p.add_argument("--rounds-per-step", type=int, default=1)
            p.add_argument("--overlay-runtime", type=Path, help="bundle the loader for an existing TorchAO overlay")
            p.add_argument("--draft-overlay", type=Path, help="prepacked full-width TorchAO draft projections")
            p.add_argument("--mlp-overlay", type=Path, help="prepacked full-width TorchAO MLP weights")
            p.add_argument("--verifier-graph", action="store_true", help="use an installed AxonMill dense target graph")
            p.add_argument("--fp8-packed", action="store_true", help="pack aligned full-width SM120 FP8 QKV and gate/up projections")
            p.add_argument("--fp8-shared-input", type=Path, help="reuse static scales and dynamic FP8 inputs for Qwen3 projections")
            p.add_argument("--fp8-kernel-revision", help="pin the Transformers finegrained-fp8 kernel for offline replay")
            p.add_argument("--vocab-precision", type=Path,
                           help="use BF16 vocabulary weights with FP32 output in all three comparison arms")
            p.add_argument("--norm", type=Path, help="package a target RMS normalization operator")
            p.add_argument("--mlp-graph", type=Path, help="package the original-width MLP graph operator")
            p.add_argument("--graph-on", choices=("target", "draft", "both"), default="both")
            p.add_argument("--norm-mode", choices=("fused", "affine", "draft"), default="fused",
                           help="bind the target fused/affine RMS path or fuse the draft RMS only")
            p.add_argument("--group-projections", type=Path, metavar="AXON_RUNTIME",
                           help="package grouped QKV and gate/up from the AxonMill runtime directory")
            p.add_argument("--selector", type=Path, help="package a specialized DSpark token-selection operator")
            p.add_argument("--grant-mib", type=int, default=13824)
            p.add_argument("--context", type=int, default=2048)
        if action == "record":
            p.add_argument("--measure-decode", action="store_true", help="record same-host wall time after the first generated token")
            p.add_argument("--arm", choices=("ar", "official", "muxrt"), required=True)
            p.add_argument("--panel", type=Path, required=True)
            p.add_argument("--package", type=Path)
            p.add_argument("--socket", type=Path)
            p.add_argument("--repeats", type=int, default=5)
            p.add_argument("--warmup", type=int, default=2)
            p.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    {"panel": panel, "stage": stage, "record": record}[args.action](args)


if __name__ == "__main__":
    main()
