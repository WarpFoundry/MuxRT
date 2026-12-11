"""The MuxRT product's composition: which built-in plugins this distribution ships.

The platform runtime never searches the plugin tree. The product declares the plugin units it
ships by manifest ID in `src/products/muxrt/composition.json`; each unit's `muxrt-plugin.json`
says what it offers. Product tools resolve the declaration through the manifests and hand the
platform explicit entry files, so removing a plugin means removing its ID here.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DECLARATION = Path("src/products/muxrt/composition.json")
PLUGINS = Path("src/plugins")
MANIFEST = "muxrt-plugin.json"
ANY_MODEL_TYPE = "*"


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


def model_types(root=ROOT):
    """The model types this product composes plugins for, in declaration order."""
    return tuple(read(root).get("model_types", ()))


def model_type_errors(manifest, vocabulary):
    """Why a manifest's `model_types` does not fit the product vocabulary; empty when it does."""
    types = manifest.get("model_types")
    if not isinstance(types, list) or not types:
        return ["declares no model types"]
    if ANY_MODEL_TYPE in types:
        return [] if types == [ANY_MODEL_TYPE] else [f"{ANY_MODEL_TYPE!r} must stand alone"]
    return [f"unknown model type {t!r}" for t in types if t not in vocabulary]


def for_model_type(model_type, root=ROOT):
    """The shipped plugin units serving `model_type`, in declaration order."""
    vocabulary = model_types(root)
    if model_type not in vocabulary:
        raise ValueError(f"the composition does not know model type {model_type}")
    units = shipped(root)
    for m in units:
        errors = model_type_errors(m, vocabulary)
        if errors:
            raise ValueError(f"plugin {m['id']}: {'; '.join(errors)}")
    return tuple(m for m in units if model_type in m["model_types"]
                 or m["model_types"] == [ANY_MODEL_TYPE])


def _module(manifest, export):
    return manifest["root"] / f"{export}.py"


def unit_module(unit_id, export, root=ROOT):
    """The entry file of `export` in shipped plugin unit `unit_id`."""
    units = [m for m in shipped(root) if m["id"] == unit_id]
    if not units or export not in units[0]["exports"]:
        raise ValueError(f"the composition does not ship {export} from plugin {unit_id}")
    return _module(units[0], export)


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
                       if m["package"].startswith("plugins.protocols.") and "adapter" in m["exports"]))


def device_native(provider, suffix, root=ROOT):
    """The one native source with `suffix` that the shipped unit of device `provider` declares."""
    units = [m for m in shipped(root) if m.get("device", {}).get("provider") == provider]
    if len(units) != 1:
        raise ValueError(f"the composition does not ship device provider {provider}")
    sources = [units[0]["root"] / n for n in units[0].get("native", []) if n.endswith(suffix)]
    if len(sources) != 1:
        raise ValueError(f"device provider {provider} declares {len(sources)} native {suffix} sources")
    return sources[0]
