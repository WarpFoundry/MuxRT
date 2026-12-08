"""Build a tvm-ffi plugin library from C++ or CUDA source into a release directory.

    python src/products/muxrt/tools/build_native_plugin.py SOURCE OUTPUT.so

Needs the `tvm_ffi` Python package for headers and `libtvm_ffi.so`, plus g++ for `.cc` or nvcc
for `.cu`. nvcc comes from CUDA_HOME or PATH. The result links CUDA's static runtime, so it
coexists with whatever CUDA runtime the framework loaded. Exports carry their type schema
(TVM_FFI_DLL_EXPORT_INCLUDE_METADATA) so a release can declare and verify each signature. Exit status 2 means the toolchain is
absent; any other failure carries the compiler's output.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys


class ToolchainMissing(RuntimeError):
    pass


def _tvm_flags():
    flags = subprocess.check_output(
        [sys.executable, "-m", "tvm_ffi.config", "--cxxflags", "--ldflags", "--libs"], text=True).split()
    library = next(f[2:] for f in flags if f.startswith("-L"))
    return flags, library


def find_nvcc():
    toolkit = os.environ.get("CUDA_HOME")
    nvcc = Path(toolkit) / "bin/nvcc" if toolkit else shutil.which("nvcc")
    return Path(nvcc) if nvcc and Path(nvcc).is_file() else None


def build(source, output, metadata=True):
    """Build one library. With `metadata`, exports carry their tvm-ffi type schema."""
    source, output = Path(source), Path(output)
    define = ["-DTVM_FFI_DLL_EXPORT_INCLUDE_METADATA=1"] if metadata else []
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        flags, library = _tvm_flags()
    except (subprocess.CalledProcessError, FileNotFoundError, StopIteration) as error:
        raise ToolchainMissing("the tvm_ffi Python package is unavailable") from error
    if source.suffix == ".cu":
        nvcc = find_nvcc()
        if nvcc is None:
            raise ToolchainMissing("nvcc was not found; set CUDA_HOME")
        root = nvcc.parent.parent
        include = [f for f in flags if f.startswith("-I")]
        link = [f for f in flags if f.startswith("-l") or f.startswith("-L")]
        command = [str(nvcc), "-shared", "-Xcompiler", "-fPIC", "-O2", "-std=c++20", "-arch=native", *define,
                   f"-I{root}/targets/x86_64-linux/include", *include, str(source), "-o", str(output),
                   *link, f"-L{root}/targets/x86_64-linux/lib", "-lcudart_static", f"-Xlinker=-rpath={library}"]
    else:
        if shutil.which("g++") is None:
            raise ToolchainMissing("g++ was not found")
        command = ["g++", "-shared", "-fPIC", "-O2", *define, str(source), "-o", str(output), *flags,
                   f"-Wl,-rpath,{library}"]
    run = subprocess.run(command, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"building {source.name} failed:\n{run.stderr}")
    return output


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[0] + "\nusage: build_native_plugin.py SOURCE OUTPUT.so", file=sys.stderr)
        return 64
    try:
        print(build(argv[1], argv[2]))
    except ToolchainMissing as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
