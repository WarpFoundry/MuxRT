"""Layer boundaries: platform never names a plugin, plugins only see the plugin SDK.

The repository has three layers:

* platform -- generic host code (``src/runtime`` and the platform Rust crates). It must not
  import a plugin, glob a plugin directory, or hardcode a vendor such as CUDA.
* plugins -- implementations (``src/plugins`` and the device plugin crates). They reach the host
  only through ``plugin_sdk``.
* product -- the MuxRT distribution (``products``, ``tools``, ``examples``). It composes the
  other two and may import both.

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
ALLOWLIST = Path(__file__).with_name("allowlist.txt")

PLATFORM_PY = ["src/runtime", "src/plugin_sdk"]
PLUGIN_PY = ["src/plugins"]
# Modules a plugin may import from inside the repository.
PLUGIN_ALLOWED = ("plugin_sdk", "plugins")
REPO_TOP = {"runtime", "plugins", "plugin_sdk", "tools", "examples", "products", "src", "tests"}
# Platform Rust crates. ``muxrt-host`` is the host runtime; it is checked separately because it
# hosts the vendor-neutral device dispatch. Device families live in plugin crates and only the
# ``muxrt`` product links them.
PLATFORM_CRATES = ["plugin-core", "contracts", "host-state", "dispatch", "host-runtime", "device-api"]
HOST_CRATE = "muxrt-host"
PRODUCT_CRATES = {"muxrt", "muxrt-device-cuda", "muxrt-device-intel-npu"}
VENDOR = re.compile(r"cuda|nvidia|intel[-_ ]?npu|openvino", re.IGNORECASE)
# Frozen ABI 1 wire names and inference rules. The first shipped device family is part of that
# format, so these two modules -- and only these -- may spell it.
ABI1_COMPAT = {"src/runtime/abi1.py", "src/runtime/abi1_legacy.json", "src/crates/contracts/src/abi1.rs"}
# The ABI 1 defaults table as shipped. Catalogs written before providers were declared rely on
# it, so an entry may be removed once no such catalog is supported but never added or changed.
ABI1_LEGACY_FROZEN = {
    "unmarked_catalog_worker_memory": {"cuda": "plugins.devices.cuda.device_plugin"},
}
# Frozen ABI 1 module paths that external model packages import. Each one only re-exports a
# plugin implementation under its old ``runtime.*`` name, so it may name the plugin, and platform
# code must never import it: the shims exist for packages outside this repository alone.
ABI1_SHIMS = {
    f"src/runtime/{name}.py"
    for name in ("checkpoint_weights", "continuations", "kv_pages", "linear_speculation",
                 "placement", "speculation", "weight_renewal")
}
SHIM_MODULES = {path[4:-3].replace("/", ".") for path in ABI1_SHIMS}
PLUGIN_PATH = re.compile(r"(src/plugins|plugins/devices|\bplugins\.[a-z_]+)")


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


def strip_src(module):
    return module[4:] if module.startswith("src.") else module


def python_violations():
    found = set()
    for path in files(PLATFORM_PY, ".py"):
        tree = ast.parse(path.read_text(), str(path))
        shim = rel(path) in ABI1_SHIMS
        for module in imported(tree):
            top = strip_src(module).split(".")[0]
            if strip_src(module) in SHIM_MODULES:
                found.add(f"py-platform-imports-abi1-shim {rel(path)} {strip_src(module)}")
            elif top == "plugins" and shim:
                continue
            elif top == "plugins":
                found.add(f"py-platform-imports-plugin {rel(path)} {strip_src(module)}")
            elif top in ("tools", "examples", "products"):
                found.add(f"py-platform-imports-product {rel(path)} {strip_src(module)}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if PLUGIN_PATH.search(node.value):
                    found.add(f"py-platform-names-plugin {rel(path)}")
                if VENDOR.search(node.value) and rel(path) not in ABI1_COMPAT | ABI1_SHIMS:
                    found.add(f"py-platform-vendor {rel(path)}")
    for path in files(PLUGIN_PY, ".py"):
        tree = ast.parse(path.read_text(), str(path))
        for module in imported(tree):
            module = strip_src(module)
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
    platform = [n for n in PLATFORM_CRATES if n in by_name]
    for name in platform:
        for dep in by_name[name]["dependencies"]:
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
    return found


def allowed():
    lines = ALLOWLIST.read_text().splitlines() if ALLOWLIST.exists() else []
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def violations():
    return python_violations() | rust_violations(cargo_metadata())


class Boundaries(unittest.TestCase):
    def test_no_new_violations_and_no_stale_allowlist_entries(self):
        found, listed = violations(), allowed()
        self.assertEqual(sorted(found - listed), [], "new layer violations")
        self.assertEqual(sorted(listed - found), [], "fixed violations still in allowlist.txt")

    def test_abi1_legacy_table_only_shrinks_and_names_existing_plugins(self):
        table = json.loads((ROOT / "src/runtime/abi1_legacy.json").read_text())
        for section, entries in table.items():
            frozen = ABI1_LEGACY_FROZEN.get(section, {})
            for key, module in entries.items():
                self.assertEqual(frozen.get(key), module, f"{section}.{key} is not frozen ABI 1")
                path = ROOT / "src" / (module.replace(".", "/") + ".py")
                self.assertTrue(path.is_file(), f"{module} does not exist")

    def test_plugin_crates_never_depend_on_each_other_through_the_host(self):
        by_name = {p["name"]: p for p in cargo_metadata()}
        for name in PLATFORM_CRATES:
            if name in by_name:
                deps = {d["name"] for d in by_name[name]["dependencies"] if d.get("path")}
                self.assertFalse(deps & PRODUCT_CRATES, f"{name} depends on a product or device plugin")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--print"]:
        print("\n".join(sorted(violations())))
    else:
        unittest.main()
