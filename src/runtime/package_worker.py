"""Bridge an installed model package to the existing cooperative worker protocol."""

import importlib
import os
import sys
from functools import partial
from pathlib import Path
from types import ModuleType

from task_worker import serve
from plugins.tasks.one_shot import SingleForward

from runtime.extension import load_module
from runtime.session_checkpoint import PackageCheckpoint


class _PendingDecoder:
    """Keep the target as binding owner until its verifier is ready."""

    def __init__(self, target, attach, context, options):
        self.bind_stages = getattr(target, "bind_stages", None)
        self.build = partial(attach, target, context, options)


def load(plan):
    entry = Path(plan["options"]["entry"])
    context = {
        "root": entry.parent,
        "device": plan["compute"][0],
        "revision": plan["options"]["revision"],
        "plan": plan,
    }
    if provider := plan["options"].get("package_context"):
        context["provider"] = load_module(provider).load_context(plan)
    module = plan["options"].get("package_module")
    adapters = [(role, plan["options"][role]) for role in ("task_runner", "speculative_decoding")
                if role in plan["options"]]
    if module or any(adapter.get("source", "package") == "package" for _, adapter in adapters):
        # Package code and adapters share relative imports inside the verified release.
        initializer = entry.parent / "__init__.py"
        if initializer.is_file():
            namespace = load_module(initializer)
        else:
            namespace = ModuleType(f"_muxrt_release_{entry.parent.name}")
            namespace.__path__ = [str(entry.parent)]
            sys.modules[namespace.__name__] = namespace

        def release_module(name):
            if name == "__init__" and initializer.is_file():
                return namespace
            return importlib.import_module(f"{namespace.__name__}.{name}")

    if module:
        factory = getattr(release_module(module), plan["options"]["package_factory"])
    else:
        factory = load_module(entry).load_model
    model = factory(context)
    for role, adapter in adapters:
        name, symbol = adapter["entrypoint"].split(":")
        implementation = (importlib.import_module(name) if adapter.get("source") == "installed"
                          else release_module(name))
        attach = getattr(implementation, symbol)
        options = adapter.get("options", {})
        if (role == "speculative_decoding" and plan.get("stage_bindings")
                and getattr(attach, "requires_bound_target", False)):
            model = _PendingDecoder(model, attach, context, options)
        else:
            model = attach(model, context, options)
    receipt = context.get("provider", {}).get("fixed_memory")
    if receipt is not None:
        # A factory may return a slotted model; keep the device receipt on the plan.
        plan["_fixed_device_receipt"] = receipt
    return model


def prepare_runner(plan, model):
    """Adapt and check the hooks supplied by the bound runner."""
    if isinstance(model, _PendingDecoder):
        model = model.build()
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
