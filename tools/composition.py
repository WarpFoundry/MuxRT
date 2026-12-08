"""The MuxRT product's composition: which built-in plugins this distribution ships.

The platform runtime never searches the plugin tree. Product tools read this declaration and
hand the platform explicit entry files, so removing a plugin means removing it here.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = Path("products/muxrt/composition.json")


def read(root=ROOT):
    with (root / DECLARATION).open() as f:
        composition = json.load(f)
    if composition.get("abi") != 1:
        raise ValueError("unsupported product composition ABI")
    return composition


def device_plugins(root=ROOT):
    """Built-in device provider entry files, in declaration order."""
    return tuple(root / path for path in read(root)["device_plugins"])
