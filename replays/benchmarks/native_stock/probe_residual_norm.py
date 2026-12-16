"""Untimed SGLang BF16 residual audit. Keep activations in the worker process."""
from argparse import ArgumentParser
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from client_sglang import SAMPLING, scheduler
from sequence_panel import prepare


def install_hook(name, module, path):
    import numpy as np
    import torch

    def capture(layer, args, kwargs):
        x = args[0] if args else kwargs["x"]
        residual = args[1] if len(args) > 1 else kwargs.get("residual")
        if residual is None or x.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
            raise ValueError("expected two BF16 operands")
        if kwargs.get("post_residual_addition") is not None or (len(args) > 2 and args[2] is not None):
            raise ValueError("cannot isolate a two-operand residual")
        # The fused kernel may overwrite both input buffers.
        layer.audit_sum = x.detach().float().cpu().numpy() + residual.detach().float().cpu().numpy()

    def check(layer, args, result):
        normalized, residual = result
        if normalized.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
            raise ValueError("expected BF16 outputs")
        total = layer.audit_sum
        del layer.audit_sum
        saved = residual.detach().float().cpu().numpy()
        actual = normalized.detach().float().cpu().numpy()
        scale = layer.weight.detach().float().cpu().numpy()
        if total.shape != saved.shape or total.shape != actual.shape or total.ndim != 2:
            raise ValueError("inconsistent residual shapes")

        def bf16(x):
            return torch.from_numpy(x).bfloat16().float().numpy()

        def mismatches(x):
            rms = np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + layer.variance_epsilon)
            return int(np.count_nonzero(actual != bf16(x/rms*scale)))

        row = dict(layer=name, elements=int(total.size), rows=len(total),
                   saved=int(np.count_nonzero(saved != bf16(total))),
                   full=mismatches(total), rounded=mismatches(saved))
        with path.open("a") as f:
            print(json.dumps(row), file=f)

    module.register_forward_pre_hook(capture, with_kwargs=True)
    module.register_forward_hook(check)


def audited_scheduler(*args, **kwargs):
    from sglang.srt.managers import scheduler as module

    original = module.Scheduler.get_init_info

    def setup(self):
        if not getattr(self, "_norm_audit_ready", False):
            model = self.tp_worker.model_runner.model
            for name, layer in model.named_modules():
                if name.endswith(".post_attention_layernorm"):
                    install_hook(name, layer, Path(os.environ["MUXRT_NORM_AUDIT"]))
            self._norm_audit_ready = True
        return original(self)

    module.Scheduler.get_init_info = setup
    scheduler(*args, **kwargs)


def probe(model, profile, seed, index):
    from sglang.srt.entrypoints.engine import Engine

    class ExternalEngine(Engine):
        run_scheduler_process_func = staticmethod(audited_scheduler)

    task = prepare(model, profile, seed=seed)["rows"][index]
    ids = task["tokens"]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "layers.jsonl"
        os.environ["MUXRT_NORM_AUDIT"] = str(path)
        engine = ExternalEngine(model_path=str(model), dtype="bfloat16", kv_cache_dtype="bf16",
                                context_length=1024, max_running_requests=4, max_total_tokens=4096,
                                page_size=16, disable_radix_cache=True, skip_tokenizer_init=True,
                                cuda_graph_backend_decode="disabled", cuda_graph_backend_prefill="disabled",
                                log_level="error")
        try:
            answer = engine.generate(input_ids=ids, sampling_params=dict(SAMPLING, max_new_tokens=1))
        finally:
            engine.shutdown()
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    layers = json.loads((model / "config.json").read_text())["num_hidden_layers"]
    if len(rows) != layers or len({r["layer"] for r in rows}) != layers or any(r["rows"] != len(ids) for r in rows):
        raise ValueError("expected one complete prompt per layer")
    totals = {key: sum(row[key] for row in rows) for key in ("elements", "saved", "full", "rounded")}
    return dict(sglang=version("sglang"), seed=seed, task=task["id"], first=answer["output_ids"],
                totals=totals, layers=rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    result = probe(args.model, args.profile, args.seed, args.index)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["totals"])
