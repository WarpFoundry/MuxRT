#!/usr/bin/env python3
"""Run one Python device provider's `bind_package` hook for the native deployment host.

The host owns package planning; a Python device provider only translates a target it
understands into a worker launch and the input constraints its graph imposes. The request on
stdin is `{"extension", "provider", "queue", "target", "release"}`, where `queue` already
carries the device ID. The reply on stdout is one of:

* `{"reply": [worker, command, options, *constraints]}` - the hook's answer, unchanged;
* `{"missing": true}` - the selected provider has no `bind_package` hook;
* `{"incompatible": message}` - the provider declined the target.

Any other failure exits non-zero with the message on stderr.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from composition import device_plugins
from runtime.device_plugins import PackageBinderLookup
from runtime.plugin_contract import IncompatibleTarget


def bind(req):
    hook = PackageBinderLookup(device_plugins(), req.get("extension") or {}).get(req["provider"])
    if hook is None:
        return {"missing": True}
    try:
        return {"reply": list(hook(req["queue"], req["target"], req["release"]))}
    except IncompatibleTarget as error:
        return {"incompatible": str(error)}


if __name__ == "__main__":
    try:
        json.dump(bind(json.load(sys.stdin)), sys.stdout)
    except Exception as error:
        print(error, file=sys.stderr)
        sys.exit(1)
