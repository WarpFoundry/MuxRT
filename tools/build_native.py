"""Build the in-tree C++ model block against the installed PyTorch operator library."""

import os
from pathlib import Path
import subprocess
import torch

root = Path(__file__).resolve().parents[1]
sdk = Path(torch.__file__).parent
out = root / "build" / "muxrt_native.so"
out.parent.mkdir(exist_ok=True)
subprocess.run(
    [
        os.environ.get("CXX", "c++"),
        "-std=c++17",
        "-O1",
        "-g0",
        "-fPIC",
        "-shared",
        "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
        "-I" + str(sdk / "include"),
        str(root / "src/native/block.cpp"),
        "-L" + str(sdk / "lib"),
        "-Wl,-rpath," + str(sdk / "lib"),
        "-ltorch_cpu",
        "-lc10",
        "-o",
        str(out),
    ],
    check=True,
)
torch.ops.load_library(str(out))
print(out)

# Retain executable and library paths embedded in previously generated catalogs.
legacy = out.with_name("edge_native.so")
if not legacy.exists() and not legacy.is_symlink():
    legacy.symlink_to(out.name)
