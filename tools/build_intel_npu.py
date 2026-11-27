"""Build the optional Intel NPU worker against system packages or an extracted SDK."""
import argparse
from pathlib import Path
import subprocess
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sysroot", type=Path, default=Path("/"))
parser.add_argument("--cxx", default="c++")
args = parser.parse_args()
prefix = args.sysroot.resolve() / "usr"
out = ROOT / "build/edge_npu"
out.parent.mkdir(exist_ok=True)
common = [args.cxx, "-std=c++17", "-Wall", "-Wextra", "-Wno-missing-field-initializers",
                "-O2", "-I", prefix/"include", "-L", prefix/"lib"/sysconfig.get_config_var("MULTIARCH"),
                ROOT/"native/intel_npu.cpp", "-lze_loader", "-lcrypto"]
subprocess.run([*common, "-o", out], check=True)
subprocess.run([*common, "-fPIC", "-shared", "-DEDGE_GRAPH_LIBRARY", "-o", out.with_suffix(".so")], check=True)
