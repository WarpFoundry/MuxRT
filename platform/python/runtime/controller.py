"""Call native deployment operations from Python catalog and profiling plugins."""

import json
import os
from pathlib import Path
import shutil
import subprocess


def native_request(operation, request, *, root=Path(__file__).resolve().parents[3]):
    binary = os.environ.get("MUXRT_BIN") or shutil.which("muxrt")
    if binary is None:
        binary = next((p for p in (root / "target/release/muxrt", root / "target/debug/muxrt") if p.is_file()), None)
    if binary is None:
        raise ValueError("install muxrt or set MUXRT_BIN to the native executable")
    run = subprocess.run([binary, operation], input=json.dumps(request, default=str),
                         text=True, capture_output=True)
    if run.returncode:
        raise ValueError(run.stderr.strip())
    return json.loads(run.stdout)
