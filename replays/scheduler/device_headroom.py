"""Exercise provider-scoped sampling, real external VRAM pressure and admission recovery."""
import argparse
import json
import tempfile
from pathlib import Path

from tests.harness.device_headroom import check_host_domain, gpu_trial, plugin_trial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check_host_domain()
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as gpu:
        report = {
            "provider": plugin_trial(Path(tmp)),
            "cuda": gpu_trial(Path(gpu), str(args.python.resolve())),
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
