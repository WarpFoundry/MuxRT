"""Check an installed SGLang registry offline before GPU comparison."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys


def omni(_, config):
    from importlib import import_module
    from sglang_omni.models.registry import (
        PIPELINE_CONFIG_REGISTRY as registry, resolve_variant,
    )

    names = sorted(registry.get_supported_archs())
    if "Qwen3OmniMoeForConditionalGeneration" not in names:
        raise RuntimeError("Qwen3-Omni control missing, check registry imports")
    architecture = config["architectures"][0]
    try:
        cls = registry.get_config(architecture)
    except ValueError:
        if architecture in names:
            raise
        cls = None
    variants = getattr(import_module(cls.__module__), "Variants", {}) if cls else {}
    text = resolve_variant(variants["text"]) if "text" in variants else None
    return dict(architecture=architecture, registered=names, text_variant=qualified(text),
                sglang_omni=version("sglang-omni"), native=qualified(cls))


def qualified(cls):
    return f"{cls.__module__}.{cls.__name__}" if cls is not None else None


def diffusion(model, config):
    from sglang.multimodal_gen.registry import (
        get_model_info, get_pipeline_class, get_registered_pipeline_names,
    )

    names = sorted(get_registered_pipeline_names())
    if "StableDiffusion3Pipeline" not in names:
        raise RuntimeError("SD3 control missing, check registry imports")
    architecture = config["_class_name"]
    result = dict(architecture=architecture, registered=names,
                  entry=qualified(get_pipeline_class(architecture)), native=None)
    # Check registration separately from local component validation. A partial
    # checkpoint alone cannot establish that an architecture is unsupported.
    for backend in ("sglang", "auto"):
        try:
            info = get_model_info(str(model), backend=backend)
        except ValueError as exc:
            result[backend+"_error"] = str(exc).replace(str(model), model.name)
            continue
        result["native" if backend == "sglang" else "auto"] = (
            qualified(info.pipeline_cls) if info else None
        )
    if result["native"] and result["native"].endswith(".DiffusersPipeline"):
        raise RuntimeError("unexpected fallback in explicit sglang mode")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["omni", "diffusion"])
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    model = args.model.resolve(strict=True)
    name, probe = (("config.json", omni) if args.task == "omni"
                   else ("model_index.json", diffusion))
    data = (model/name).read_bytes()
    result = probe(model, json.loads(data))
    result.update(task=args.task, model=model.name, sglang=version("sglang"),
                  python=sys.version.split()[0], torch=version("torch"),
                  transformers=version("transformers"),
                  config_sha256=sha256(data).hexdigest())
    result["status"] = "resolved" if result["native"] else "unavailable"
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["native"] else 2


if __name__ == "__main__":
    sys.exit(main())
