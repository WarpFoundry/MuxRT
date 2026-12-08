"""The MuxRT product's composition: which built-in plugins this distribution ships.

The platform runtime never searches the plugin tree. The product declares the plugin units it
ships by manifest ID in `products/muxrt/composition.json`; each unit's `muxrt-plugin.json`
says what it offers. Product tools resolve the declaration through the manifests and hand the
platform explicit entry files, so removing a plugin means removing its ID here.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = Path("products/muxrt/composition.json")
PLUGINS = Path("src/plugins")
MANIFEST = "muxrt-plugin.json"


def read(root=ROOT):
    with (root / DECLARATION).open() as f:
        composition = json.load(f)
    if composition.get("abi") != 1:
        raise ValueError("unsupported product composition ABI")
    return composition


def manifests(root=ROOT):
    """Every plugin manifest in the tree, by ID, with the directory it describes."""
    found = {}
    for path in sorted((root / PLUGINS).rglob(MANIFEST)):
        manifest = json.loads(path.read_text())
        if manifest.get("abi") != 1:
            raise ValueError(f"{path}: unsupported plugin ABI")
        if manifest["id"] in found:
            raise ValueError(f"plugin {manifest['id']} is declared twice")
        found[manifest["id"]] = dict(manifest, root=path.parent)
    return found


def shipped(root=ROOT):
    """The manifests of the declared plugin units, in declaration order."""
    available = manifests(root)
    missing = [i for i in read(root)["plugins"] if i not in available]
    if missing:
        raise ValueError(f"composition names plugins without a manifest: {', '.join(missing)}")
    return tuple(available[i] for i in read(root)["plugins"])


def _module(manifest, export):
    return manifest["root"] / f"{export}.py"


def device_plugins(root=ROOT):
    """Built-in device provider entry files, in declaration order."""
    return tuple(_module(m, m["device"]["entry"]) for m in shipped(root) if "device" in m)


def device_inventories(root=ROOT):
    """`provider -> inventory program` for shipped device units that declare one."""
    return {m["device"]["provider"]: _module(m, m["device"]["inventory"])
            for m in shipped(root) if m.get("device", {}).get("inventory")}


def http_adapters(root=ROOT):
    """`protocol -> adapter entry file` for shipped HTTP protocol units, sorted by protocol."""
    return dict(sorted((m["root"].name, _module(m, "adapter")) for m in shipped(root)
                       if m["package"].startswith("plugins.http.") and "adapter" in m["exports"]))


def device_native(provider, suffix, root=ROOT):
    """The one native source with `suffix` that the shipped unit of device `provider` declares."""
    units = [m for m in shipped(root) if m.get("device", {}).get("provider") == provider]
    if len(units) != 1:
        raise ValueError(f"the composition does not ship device provider {provider}")
    sources = [units[0]["root"] / n for n in units[0].get("native", []) if n.endswith(suffix)]
    if len(sources) != 1:
        raise ValueError(f"device provider {provider} declares {len(sources)} native {suffix} sources")
    return sources[0]
