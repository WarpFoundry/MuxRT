"""Optional host adapter for Python model workers and provider-specific bindings."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import quote

from catalog import ROOT, model_package
from runtime.extension import IncompatibleTarget, load_module


def package_binders(extension, providers):
    defaults = sorted((ROOT / "src/plugins/devices").glob("*/device_plugin.py"))
    overrides = map(Path, extension.get("device_plugins", []))
    binders = {}
    for path in [*defaults, *overrides]:
        module = load_module(path)
        if module.PLUGIN_ID in providers:
            binders[module.PLUGIN_ID] = getattr(module, "bind_package", None)
    return binders


def bind(req):
    extension = req.get("extension") or {}
    python = req.get("python") or extension.get("python") or os.getenv("MUXRT_MODEL_PYTHON", sys.executable)
    args = SimpleNamespace(python=python)
    if "fallback" in req:
        queues = req["queues"]
        binders = package_binders(extension, {q["provider"] for q in queues.values()})
        workers, plans, errors, _ = model_package.describe_targets(
            Path(req["fallback"]), args, queues, ROOT, binders
        )
        if not plans and errors:
            raise ValueError(str(errors))
        return dict(workers=workers, plans=plans)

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
    return dict(command=command, plan=plan)


if __name__ == "__main__":
    print(json.dumps(bind(json.load(sys.stdin))))
