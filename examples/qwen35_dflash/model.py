"""In-process adapter for the externally installed Qwen3.5 NVFP4/Q4 model and its kernels."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import torch


def build(context):
    paths = json.loads((context["root"] / "installation.json").read_text())
    backend = Path(paths["backend"])
    os.chdir(backend)  # The original model resolves kernel and draft artifacts against cwd.
    sys.path.insert(0, str(backend))
    from .dflash import DFlash
    from check_retrieval import load_engine

    config = json.loads((context["root"] / "recipe.json").read_text())
    checkpoint = Path(paths["checkpoint"])
    model = load_engine(checkpoint, config, True)
    if model.quantized_linears != config["quantized_linears"] or model.dflash is None or model.quantized_head is None:
        raise ValueError("Restored model does not match the quantization and draft configuration")

    draft = DFlash(model, config, context["root"])

    @torch.inference_mode()
    def predict(task, data):
        ids = torch.tensor([data["ids"]], device="cuda")
        if task == "first-logit":
            torch.cuda.synchronize()
            start = perf_counter()
            logits, cache = model.step(ids)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if not torch.isfinite(logits).all().item():
                raise ValueError("non-finite first logits")
            return {"seconds": elapsed, "token": logits[0].argmax().item()}
        metrics, generated, _ = draft.generate(ids)
        return {"timing": metrics, "generated": generated}

    predict.plugin_warmups = {"dflash": draft.warmup}
    predict.load_report = {"quantized_linears": model.quantized_linears, "quantized_head": True, "draft_loaded": True}
    predict.warmup = lambda config: predict("first-logit", config)
    return predict
