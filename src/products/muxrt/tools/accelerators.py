"""Print OS-level Linux accelerator diagnostics from the shipped device inventories."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from composition import device_inventories
from runtime.extension import load_module


def inventory():
    """One shipped inventory reports as itself; several are keyed by device provider."""
    reports = {provider: load_module(path).inventory() for provider, path in device_inventories(ROOT).items()}
    return next(iter(reports.values())) if len(reports) == 1 else reports


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
