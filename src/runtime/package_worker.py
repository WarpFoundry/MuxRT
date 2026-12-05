"""Bridge an installed model package to the existing cooperative worker protocol."""

from copy import deepcopy
import importlib
import os
import sys
from pathlib import Path

from task_worker import serve
from runtime.activation import DeviceBackedModel, compose_adapters
from runtime.forward import SingleForward

from runtime.extension import load_module
from runtime.release_modules import ReleaseModules
from runtime.session_checkpoint import PackageCheckpoint


def load(plan):
    # Keep the resolved imports separate from the configuration passed to release code.
    options = deepcopy(plan["options"])
    selected = deepcopy(plan.get("stage_bindings"))
    entry = Path(options["entry"])
    context = {
        "root": entry.parent,
        "device": plan["compute"][0],
        "revision": options["revision"],
        "plan": plan,
    }
    receipt = None
    if provider := options.get("package_context"):
        context["provider"] = load_module(provider, source_identity=True).load_context(plan)
        receipt = deepcopy(context["provider"].get("fixed_memory"))
    module = options.get("package_module")
    adapters = [options[role] for role in ("task_runner", "speculative_decoding") if role in options]
    entries = options.get("stage_entrypoints")
    uses_release = entries is not None or module or any(
        adapter.get("source", "package") == "package" for adapter in adapters
    )
    if uses_release:
        release = ReleaseModules(entry.parent)
        if entries is not None:
            context["stage_providers"] = release.stage_providers(selected or {}, entries)
        factory = getattr(release.module(module or entry.stem),
                          options["package_factory"] if module else "load_model")
    else:
        factory = load_module(entry).load_model
    model = factory(context)

    def implementations():
        for adapter in adapters:
            name, symbol = adapter["entrypoint"].split(":")
            implementation = (importlib.import_module(name) if adapter.get("source") == "installed"
                              else release.module(name))
            yield getattr(implementation, symbol), adapter.get("options", {})

    model = compose_adapters(model, implementations(), context, selected)
    if receipt is not None:
        return DeviceBackedModel(model, receipt)
    return model


def prepare_runner(plan, model):
    """Adapt and check the hooks supplied by the bound runner."""
    cooperative = callable(getattr(model, "open", None)) and callable(
        getattr(model, "step", None)
    )
    if not cooperative:
        if not callable(model):
            raise TypeError(
                "load_model must return predict(task, input) or an object with open and step"
            )
        model = SingleForward(model)
    declared = plan.get("plugin_warmups", {})
    active = getattr(model, "plugin_warmups", {})
    if not isinstance(active, dict) or declared.keys() != active.keys() or not all(
        callable(probe) for probe in active.values()
    ):
        raise ValueError(f"plugin warmup registrations must match the plan: declared={list(declared)}, registered={active!r}")
    if plan.get("warmup") is not None and not callable(getattr(model, "warmup", None)):
        raise TypeError("package declares warmup but does not implement warmup(config)")
    for field, method in (("batch", "predict_batch"), ("step_batch", "step_batch")):
        if any(width > 1 for width in plan.get(field, {}).values()) and not callable(
            getattr(model, method, None)
        ):
            raise TypeError(f"package declares {field} but does not implement {method}")
    return model


if __name__ == "__main__":
    # Keep fd 1 available for arbitrary Python/native model diagnostics.
    # Only this private descriptor carries worker protocol replies.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as protocol:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        serve(load, output=protocol, prepare_runner=prepare_runner,
              checkpoint_factory=PackageCheckpoint.for_model)
