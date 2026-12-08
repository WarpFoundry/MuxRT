"""Build the optional Intel NPU worker against system packages or an extracted SDK."""
import argparse
from pathlib import Path
import subprocess
import sysconfig

from composition import device_native

ROOT = Path(__file__).resolve().parents[4]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sysroot", type=Path, default=Path("/"))
parser.add_argument("--cxx", default="c++")
args = parser.parse_args()
prefix = args.sysroot.resolve() / "usr"
out = ROOT / "build/muxrt_npu"
out.parent.mkdir(exist_ok=True)
common = [args.cxx, "-std=c++17", "-Wall", "-Wextra", "-Wno-missing-field-initializers",
                "-O2", "-I", prefix/"include", "-L", prefix/"lib"/sysconfig.get_config_var("MULTIARCH"),
                device_native("intel-npu", ".cpp"), "-lze_loader", "-lcrypto"]
subprocess.run([*common, "-o", out], check=True)
subprocess.run([*common, "-fPIC", "-shared", "-DMUXRT_GRAPH_LIBRARY", "-o", out.with_suffix(".so")], check=True)

# Retain executable and library paths embedded in previously generated catalogs.
legacy = out.with_name("edge_npu")
if not legacy.exists() and not legacy.is_symlink():
    legacy.symlink_to(out.name)
legacy = out.with_name("edge_npu.so")
if not legacy.exists() and not legacy.is_symlink():
    legacy.symlink_to(out.with_suffix(".so").name)
