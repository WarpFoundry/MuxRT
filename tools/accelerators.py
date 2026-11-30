"""Print OS-level Linux accelerator diagnostics."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# ABI 1 extensions may import a bundled plugin by its original Python name.
sys.path.append(str(ROOT / "src" / "compat/plugin-paths"))
from runtime.extension import load_module

inventory = load_module(ROOT / "src/plugins/devices/intel_npu/inventory.py").inventory

if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
