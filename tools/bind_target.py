"""Optional host adapter for Python model workers and provider-specific bindings."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import quote

from catalog import ROOT, model_package
from deployment import python_plugin_name
from runtime.device_plugins import registered
from runtime.extension import IncompatibleTarget


def package_binders(extension, providers):
    paths = extension.get("provider_overrides")
    overrides = ([path for name, path in paths.items() if name in providers]
                 if paths is not None else extension.get("device_plugins", []))
    modules, errors = registered(ROOT, map(Path, overrides))
    if paths is not None:
        for name in providers.intersection(paths):
            item = modules.get(name)
            path = Path(paths[name])
            if item is None or not item[1] or Path(item[0].__file__) != path.resolve():
                raise ValueError(f"selected device provider {name} unavailable: {errors.get(str(path), path)}")
    return {name: getattr(module, "bind_package", None)
            for name, (module, _) in modules.items() if name in providers}


def bind(req):
    extension = req.get("extension") or {}
    python = req.get("python") or extension.get("python") or os.getenv("MUXRT_MODEL_PYTHON", sys.executable)
    args = SimpleNamespace(python=python)
    if "fallback" in req:
        queues = req["queues"]
        binders = package_binders(extension, {q["provider"] for q in queues.values()})
        workers, plans, errors, _ = model_package.describe_targets(
            Path(req["fallback"]), args, queues, ROOT, binders, selected_profile=req.get("profile")
        )
        return dict(workers=workers, plans=plans, rejected=list(errors.values()))

    queue, target = req["queue"], req["target"]
    binders = package_binders(extension, {queue["provider"]}) if "provider_options" in target else {}
    device, profile = req["device"], req["profile"]
    candidate = device if profile is None else f"{device}@profile={quote(profile, safe='')}"
    spec = req["spec"]
    try:
        _, command, plan = model_package.build_target(
            args, ROOT, binders, spec, spec["model"], req["release"], req["revision"],
            device, queue, candidate, profile, target, model_package.MANIFEST,
        )
    except IncompatibleTarget:
        return None
    if req.get("python") and command["program"] == python:
        plan["plugin"] = python_plugin_name(plan["plugin"], python)
    return dict(command=command, plan=plan)


if __name__ == "__main__":
    print(json.dumps(bind(json.load(sys.stdin))))
