"""Layer boundaries: platform never names a plugin, plugins only see the plugin SDK.

The repository has three layers:

* platform -- generic host code (``src/platform/python/runtime`` and the platform Rust crates). It must not
  import a plugin, glob a plugin directory, or hardcode a vendor such as CUDA.
* plugins -- implementations (``src/plugins`` and the device plugin crates). They reach the host
  only through ``plugin_sdk``. Each plugin unit declares a ``muxrt-plugin.json`` manifest; a unit
  imports only what its manifest declares, and another unit only through that unit's exports.
* product -- the MuxRT distribution (``src/products/muxrt``: its crate, ``tools`` and
  ``examples``). It composes the other two and may import both. Its tools find plugins only
  through the composition (``src/products/muxrt/composition.json``), resolved against the manifests
  by ``src/products/muxrt/tools/composition.py``. The platform never names the product tree: the
  product installs its adapter tool directory into the host at startup.

Every workspace crate is assigned to exactly one layer and lives in that layer's directory.
Native code follows the same split: ``src/platform/native/include`` is the vendor-neutral C++ SDK, and
device-specific sources and headers live in their plugin unit's ``native`` directory.

Known violations live in ``allowlist.txt``. The test fails on a violation that is not listed
and on a listed entry that no longer occurs, so the list can only shrink.
"""

import ast
import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The three layers live under src/, which is also the import root for ``plugins.*``.
SRC = ROOT / "src"
ALLOWLIST = Path(__file__).with_name("allowlist.txt")

PLATFORM_PY = ["src/platform/python/runtime", "src/platform/python/plugin_sdk"]
PLUGIN_PY = ["src/plugins"]
PLATFORM_NATIVE = "src/platform/native"
NATIVE_SDK = "src/platform/native/include"
PRODUCT = "products"
PRODUCT_TOOLS = ["src/products/muxrt/tools"]
COMPOSITION_RESOLVER = "src/products/muxrt/tools/composition.py"
COMPOSITION = "src/products/muxrt/composition.json"
# A unit serving every model type declares exactly this.
ANY_MODEL_TYPE = "*"
# Modules a plugin may import from inside the repository.
PLUGIN_ALLOWED = ("plugin_sdk", "plugins")
# Product tool scripts import each other by bare module name (``composition``, ``catalog``).
PRODUCT_TOOL_MODULES = {p.stem for d in PRODUCT_TOOLS for p in (ROOT / d).glob("*.py")}
REPO_TOP = {"runtime", "plugins", "plugin_sdk", "products", "tests", "replays"} | PRODUCT_TOOL_MODULES
PRODUCT_PATH = re.compile(r"\bproducts/")
# Platform Rust crates. ``muxrt-host`` is the host runtime; it is checked separately because it
# hosts the vendor-neutral device dispatch. Device families live in plugin crates and only the
# ``muxrt`` product links them.
PLATFORM_CRATES = ["plugin-core", "contracts", "host-state", "instance-batch", "dispatch", "device-api"]
HOST_CRATE = "muxrt-host"
# Device plugin crates link only platform crates: never the host, the product or each other.
PLUGIN_CRATES = {"muxrt-device-cuda", "muxrt-device-intel-npu"}
PRODUCT_CRATES = {"muxrt"} | PLUGIN_CRATES
# Every workspace crate belongs to exactly one layer, and lives in that layer's directory.
CRATE_HOMES = {"src/platform/crates": set(PLATFORM_CRATES) | {HOST_CRATE}, "src/plugins": PLUGIN_CRATES,
               "src/products": {"muxrt"}}
MANIFEST = "muxrt-plugin.json"
VENDOR = re.compile(r"cuda|nvidia|intel[-_ ]?npu|openvino", re.IGNORECASE)
# Frozen ABI 1 wire names and inference rules. The first shipped device family is part of that
# format, so these two modules -- and only these -- may spell it.
ABI1_COMPAT = {
    "src/platform/python/runtime/abi1.py",
    "src/platform/python/runtime/abi1_legacy.json",
    "src/platform/crates/contracts/src/abi1.rs",
}
# The ABI 1 defaults table as shipped. Catalogs written before providers were declared rely on
# it, so an entry may be removed once no such catalog is supported but never added or changed.
ABI1_LEGACY_FROZEN = {
    "unmarked_catalog_worker_memory": {"cuda": "plugins.devices.cuda.device_plugin"},
}
# Frozen ABI 1 module paths that external model packages import. Each one only re-exports a
# plugin implementation under its old ``runtime.*`` name, so it may name the plugin, and platform
# code must never import it: the shims exist for packages outside this repository alone.
ABI1_SHIMS = {
    f"src/platform/python/runtime/{name}.py"
    for name in ("checkpoint_weights", "continuations", "kv_pages", "linear_speculation",
                 "placement", "speculation", "weight_renewal")
}
SHIM_MODULES = {path.removeprefix("src/platform/python/")[:-3].replace("/", ".") for path in ABI1_SHIMS}
PLUGIN_PATH = re.compile(r"(\bplugins/|\bplugins\.[a-z_]+)")
# Complete inference engines. Plugins may wrap one; the platform is implemented in-house and
# never imports or links any of them. Tensor libraries and generic compile/FFI tools are allowed.
ENGINES = re.compile(r"^(vllm|sglang|llama[-_]?cpp|llama[-_]cpp[-_]sys|ggml|strata|tensorrt[-_]?llm|trtllm|"
                     r"lmdeploy|mlc[-_]llm|exllamav2|ctransformers|text[-_]generation[-_]server)\b", re.IGNORECASE)


def files(dirs, suffix):
    for d in dirs:
        base = ROOT / d
        if base.is_dir():
            yield from sorted(p for p in base.rglob(f"*{suffix}") if "__pycache__" not in p.parts)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def imported(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module
        elif (isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", ""))
              in ("import_module", "__import__") and node.args
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            yield node.args[0].value


def python_violations():
    found = set()
    for path in files(PLATFORM_PY, ".py"):
        tree = ast.parse(path.read_text(), str(path))
        shim = rel(path) in ABI1_SHIMS
        for module in imported(tree):
            top = module.split(".")[0]
            if ENGINES.match(top):
                found.add(f"py-platform-imports-engine {rel(path)} {module}")
            elif module in SHIM_MODULES:
                found.add(f"py-platform-imports-abi1-shim {rel(path)} {module}")
            elif top == "plugins" and shim:
                continue
            elif top == "plugins":
                found.add(f"py-platform-imports-plugin {rel(path)} {module}")
            elif top == PRODUCT or top in PRODUCT_TOOL_MODULES:
                found.add(f"py-platform-imports-product {rel(path)} {module}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if PLUGIN_PATH.search(node.value):
                    found.add(f"py-platform-names-plugin {rel(path)}")
                if PRODUCT_PATH.search(node.value):
                    found.add(f"py-platform-names-product {rel(path)}")
                if VENDOR.search(node.value) and rel(path) not in ABI1_COMPAT | ABI1_SHIMS:
                    found.add(f"py-platform-vendor {rel(path)}")
    for path in files(PLUGIN_PY, ".py"):
        tree = ast.parse(path.read_text(), str(path))
        for module in imported(tree):
            top = module.split(".")[0]
            if top in REPO_TOP and top not in PLUGIN_ALLOWED:
                found.add(f"py-plugin-imports-host {rel(path)} {module}")
            elif module in SHIM_MODULES:
                found.add(f"py-plugin-imports-abi1-shim {rel(path)} {module}")
    # Data files are configuration the platform reads; only the frozen ABI 1 table may name a
    # plugin, so platform code still learns plugin names from composition, never from itself.
    for path in files(PLATFORM_PY, ".json"):
        if path.name != "muxrt-profile.json" and rel(path) not in ABI1_COMPAT:
            if PLUGIN_PATH.search(path.read_text()):
                found.add(f"py-platform-names-plugin {rel(path)}")
    # Profiling manifests name the modules a module depends on, so they follow the same rules.
    for path in files(PLATFORM_PY, "muxrt-profile.json"):
        for key, modules in json.loads(path.read_text()).items():
            # A shim's entry names the plugin it re-exports, so its identity follows that code.
            if f"{rel(path.parent)}/{key}.py" in ABI1_SHIMS:
                continue
            for module in modules:
                if module.split(".")[0] == "plugins":
                    found.add(f"py-platform-profiles-plugin {rel(path)} {module}")
    for path in files(PLUGIN_PY, "muxrt-profile.json"):
        for module in sum(json.loads(path.read_text()).values(), []):
            top = module.split(".")[0]
            if top in REPO_TOP and top not in PLUGIN_ALLOWED:
                found.add(f"py-plugin-profiles-host {rel(path)} {module}")
    # Automated tests stay runnable without replay inputs: shared drivers live in tests.harness
    # and replays import them, never the other way round.
    for path in files(["tests"], ".py"):
        for module in imported(ast.parse(path.read_text(), str(path))):
            if module.split(".")[0] == "replays":
                found.add(f"py-test-imports-replay {rel(path)} {module}")
    return found


def within(module, package):
    return module == package or module.startswith(package + ".")


def manifests():
    """Plugin manifests keyed by the directory that holds them."""
    return {path.parent: json.loads(path.read_text()) for path in files(PLUGIN_PY, MANIFEST)}


def manifest_violations():
    found = set()
    units = manifests()
    plugins_root = ROOT / PLUGIN_PY[0]
    # Model types are product vocabulary: the platform never interprets them.
    vocabulary = set(json.loads((ROOT / COMPOSITION).read_text()).get("model_types", ()))

    def owner_of_path(path):
        for parent in path.parents:
            if parent in units:
                return units[parent]
            if parent == plugins_root:
                return None

    def owner_of_module(module):
        owners = [m for m in units.values() if within(module, m["package"])]
        return max(owners, key=lambda m: len(m["package"]), default=None)

    def check(where, unit, module, used):
        top = module.split(".")[0]
        if top not in PLUGIN_ALLOWED:
            return
        if top == "plugins" and owner_of_module(module) is unit:
            return
        declared = [d for d in unit["imports"] if within(module, d)]
        if not declared:
            found.add(f"py-plugin-undeclared-import {where} {module}")
        used.update(declared)

    for directory, unit in units.items():
        where = rel(directory / MANIFEST)
        if unit["package"] != directory.relative_to(SRC).as_posix().replace("/", "."):
            found.add(f"py-plugin-manifest-package {where}")
        types = unit.get("model_types")
        if not isinstance(types, list) or not types or len(set(types)) != len(types) or (
                ANY_MODEL_TYPE in types and types != [ANY_MODEL_TYPE]):
            found.add(f"py-plugin-model-types {where}")
        else:
            for t in sorted(set(types) - vocabulary - {ANY_MODEL_TYPE}):
                found.add(f"py-plugin-unknown-model-type {where} {t}")
        for export in unit["exports"]:
            if not ((directory / f"{export}.py").is_file() or (directory / export).is_dir()):
                found.add(f"py-plugin-missing-export {where} {export}")
        for module in unit["imports"]:
            target = owner_of_module(module) if module.startswith("plugins.") else None
            if target is not None and not any(module == f"{target['package']}.{e}"
                                              for e in target["exports"]):
                found.add(f"py-plugin-imports-private {where} {module}")
    used = {id(unit): set() for unit in units.values()}
    for path in files(PLUGIN_PY, ".py"):
        if path.parent == plugins_root:
            continue
        unit = owner_of_path(path)
        if unit is None:
            found.add(f"py-plugin-without-manifest {rel(path)}")
            continue
        for module in imported(ast.parse(path.read_text(), str(path))):
            check(rel(path), unit, module, used[id(unit)])
    for path in files(PLUGIN_PY, "muxrt-profile.json"):
        unit = owner_of_path(path)
        for module in sum(json.loads(path.read_text()).values(), []):
            if unit is not None:
                check(rel(path), unit, module, used[id(unit)])
    for directory, unit in units.items():
        for module in sorted(set(unit["imports"]) - used[id(unit)]):
            found.add(f"py-plugin-unused-import {rel(directory / MANIFEST)} {module}")
    return found


def production_source(path):
    """Rust source without its unit tests: fixtures may name any device."""
    if path.name == "tests.rs" or "tests" in path.parts:
        return ""
    return path.read_text().split("#[cfg(test)]")[0]


def cargo_metadata():
    out = subprocess.run(["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return json.loads(out)["packages"]


def rust_violations(packages):
    found = set()
    by_name = {p["name"]: p for p in packages}
    for name, package in by_name.items():
        homes = [home for home, crates in CRATE_HOMES.items() if name in crates]
        path = rel(Path(package["manifest_path"]))
        if len(homes) != 1:
            found.add(f"rust-crate-unclassified {name}")
        elif not path.startswith(homes[0] + "/"):
            found.add(f"rust-crate-misplaced {name} {path}")
    for crates in CRATE_HOMES.values():
        for name in sorted(crates - by_name.keys()):
            found.add(f"rust-crate-missing {name}")
    platform = [n for n in PLATFORM_CRATES if n in by_name]
    for name in platform + [HOST_CRATE] * (HOST_CRATE in by_name):
        for dep in by_name[name]["dependencies"]:
            if ENGINES.match(dep["name"]):
                found.add(f"rust-platform-links-engine {name} {dep['name']}")
    for name in platform:
        for dep in by_name[name]["dependencies"]:
            if name == "instance-batch" and dep.get("path") and dep["name"] != "contracts":
                found.add(f"rust-instance-batch-depends-on {dep['name']}")
            if dep.get("path") and dep["name"] not in platform:
                found.add(f"rust-platform-depends-on {name} {dep['name']}")
        src = Path(by_name[name]["manifest_path"]).parent / "src"
        for path in sorted(src.rglob("*.rs")):
            if rel(path) not in ABI1_COMPAT and VENDOR.search(production_source(path)):
                found.add(f"rust-platform-vendor {rel(path)}")
    # The host runtime names no device family anywhere, and links no product or device plugin.
    if HOST_CRATE in by_name:
        host = by_name[HOST_CRATE]
        for dep in host["dependencies"]:
            if dep.get("path") and dep["name"] in PRODUCT_CRATES:
                found.add(f"rust-host-depends-on {dep['name']}")
        src = Path(host["manifest_path"]).parent / "src"
        for path in sorted(src.rglob("*.rs")):
            if VENDOR.search(production_source(path)):
                found.add(f"rust-host-vendor {rel(path)}")
    # No platform crate knows where the product keeps its files.
    for name in platform + [HOST_CRATE] * (HOST_CRATE in by_name):
        src = Path(by_name[name]["manifest_path"]).parent / "src"
        for path in sorted(src.rglob("*.rs")):
            if PRODUCT_PATH.search(production_source(path)):
                found.add(f"rust-platform-names-product {rel(path)}")
    for name in sorted(PLUGIN_CRATES & by_name.keys()):
        for dep in by_name[name]["dependencies"]:
            if dep.get("path") and dep["name"] not in platform:
                found.add(f"rust-plugin-depends-on {name} {dep['name']}")
    # Product tools learn which plugins exist from the composition, resolved through manifests.
    # Only the resolver itself may name the plugin tree.
    for path in files(PRODUCT_TOOLS, ".py"):
        if rel(path) == COMPOSITION_RESOLVER:
            continue
        tree = ast.parse(path.read_text(), str(path))
        if any(m.split(".")[0] == "plugins" for m in imported(tree)) or any(
                isinstance(n, ast.Constant) and isinstance(n.value, str) and PLUGIN_PATH.search(n.value)
                for n in ast.walk(tree)):
            found.add(f"py-product-tool-names-plugin {rel(path)}")
    return found


def native_violations():
    """The platform native tree holds only the vendor-neutral C++ SDK headers.

    The public SDK must not include headers from plugin units.
    """
    found = set()
    for path in sorted((ROOT / PLATFORM_NATIVE).rglob("*")):
        if not path.is_file():
            continue
        if not rel(path).startswith(NATIVE_SDK + "/") or path.suffix not in (".hpp", ".h"):
            found.add(f"native-platform-source {rel(path)}")
            continue
        text = path.read_text()
        if VENDOR.search(text) or re.search(r'^\s*#\s*include.*?/plugins/', text, re.MULTILINE):
            found.add(f"native-platform-vendor {rel(path)}")
    return found


def allowed():
    lines = ALLOWLIST.read_text().splitlines() if ALLOWLIST.exists() else []
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def violations():
    return (python_violations() | manifest_violations() | native_violations()
            | rust_violations(cargo_metadata()))


class Boundaries(unittest.TestCase):
    def test_no_new_violations_and_no_stale_allowlist_entries(self):
        found, listed = violations(), allowed()
        self.assertEqual(sorted(found - listed), [], "new layer violations")
        self.assertEqual(sorted(listed - found), [], "fixed violations still in allowlist.txt")

    def test_shipping_code_does_not_import_offline_optimizer_or_fixtures(self):
        for path in files(PLATFORM_PY + PLUGIN_PY + PRODUCT_TOOLS + ["builders/graph"], ".py"):
            if path.parent == ROOT / "builders/graph" and path.name.startswith(("check_", "test_")):
                continue
            for name in imported(ast.parse(path.read_text(), str(path))):
                self.assertNotIn(name.split(".")[0], {"axonmill", "tests", "replays"},
                                 f"{rel(path)} imports {name}")

    def test_abi1_legacy_table_only_shrinks_and_names_existing_plugins(self):
        table = json.loads((ROOT / "src/platform/python/runtime/abi1_legacy.json").read_text())
        for section, entries in table.items():
            frozen = ABI1_LEGACY_FROZEN.get(section, {})
            for key, module in entries.items():
                self.assertEqual(frozen.get(key), module, f"{section}.{key} is not frozen ABI 1")
                path = SRC / (module.replace(".", "/") + ".py")
                self.assertTrue(path.is_file(), f"{module} does not exist")

    def test_plugin_crates_never_depend_on_each_other_through_the_host(self):
        by_name = {p["name"]: p for p in cargo_metadata()}
        for name in PLATFORM_CRATES:
            if name in by_name:
                deps = {d["name"] for d in by_name[name]["dependencies"] if d.get("path")}
                self.assertFalse(deps & PRODUCT_CRATES, f"{name} depends on a product or device plugin")


    def test_every_model_type_composes_a_device_and_a_protocol(self):
        # The plugin layer is sliced by model type: for each type the product names, the
        # composition must ship at least one device provider and one HTTP protocol serving it.
        import sys
        sys.path.insert(0, str(ROOT / "src/products/muxrt/tools"))
        import composition
        self.assertTrue(composition.model_types(), "the composition declares no model types")
        for model_type in composition.model_types():
            units = composition.for_model_type(model_type)
            self.assertTrue(any("device" in m for m in units), f"{model_type}: no device")
            self.assertTrue(any(m["package"].startswith("plugins.protocols.") for m in units),
                            f"{model_type}: no HTTP protocol")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--print"]:
        print("\n".join(sorted(violations())))
    else:
        unittest.main()
