"""Native stage providers written in C++ and Rust load through tvm-ffi inside the worker only.

Builds need g++, the `tvm_ffi` Python package and a Rust 1.95+ toolchain with the tvm-ffi
crate source. Set TVM_FFI_SRC to that checkout. A missing tool skips the affected cases.
"""

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
FIXTURE = ROOT / "tests/fixtures/tvm_ffi_stage"

try:
    import numpy
    import tvm_ffi
except ImportError:
    tvm_ffi = None
try:
    import torch
    HAS_GPU = torch.cuda.is_available()
except ImportError:
    torch, HAS_GPU = None, False

from runtime.planning.plugins import configure_plugins
from runtime.release_modules import ReleaseModules

SELECTED = {"decode": {"scale": "cxx-scale", "add": "rust-add"}}


def cxx_build(source, output):
    flags = subprocess.check_output([sys.executable, "-m", "tvm_ffi.config", "--cxxflags", "--ldflags", "--libs"],
                                    text=True).split()
    library = next(f[2:] for f in flags if f.startswith("-L"))
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", str(source), "-o", str(output), *flags,
                    f"-Wl,-rpath,{library}"], check=True, capture_output=True)


def cuda_build(source, output):
    """Build with nvcc from CUDA_HOME (or the repo's baseline toolkit); None when unavailable."""
    toolkit = os.environ.get("CUDA_HOME")
    nvcc = Path(toolkit) / "bin/nvcc" if toolkit else shutil.which("nvcc")
    if not nvcc or not Path(nvcc).is_file():
        return None
    root = Path(nvcc).parent.parent
    flags = subprocess.check_output([sys.executable, "-m", "tvm_ffi.config", "--cxxflags", "--ldflags", "--libs"],
                                    text=True).split()
    library = next(f[2:] for f in flags if f.startswith("-L"))
    cxx = [f for f in flags if f.startswith("-I")]
    link = [f for f in flags if f.startswith("-l") or f.startswith("-L")]
    run = subprocess.run([str(nvcc), "-shared", "-Xcompiler", "-fPIC", "-O2", "-std=c++20", "-arch=native",
                          f"-I{root}/targets/x86_64-linux/include", *cxx, str(source), "-o", str(output),
                          *link, f"-L{root}/targets/x86_64-linux/lib", "-lcudart_static",
                          f"-Xlinker=-rpath={library}"], capture_output=True, text=True)
    return output if run.returncode == 0 else None


def rust_build(work):
    source = os.environ.get("TVM_FFI_SRC")
    if not source or not shutil.which("cargo"):
        return None
    crate = work / "rust_add"
    shutil.copytree(FIXTURE / "rust_add", crate)
    manifest = (crate / "Cargo.toml.in").read_text().replace("@TVM_FFI_RUST@", str(Path(source) / "rust/tvm-ffi"))
    (crate / "Cargo.toml").write_text(manifest)
    env = dict(os.environ, RUSTUP_TOOLCHAIN=os.environ.get("MUXRT_PLUGIN_TOOLCHAIN", "1.95.0"), CARGO_NET_OFFLINE="true")
    run = subprocess.run(["cargo", "build", "--release", "--manifest-path", str(crate / "Cargo.toml")],
                         env=env, capture_output=True, text=True)
    if run.returncode:
        return None
    return crate / "target/release/librust_add.so"


@unittest.skipIf(tvm_ffi is None, "tvm_ffi and numpy are not installed")
@unittest.skipIf(shutil.which("g++") is None, "g++ is not installed")
class TvmFfiStage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.release = Path(cls.temp.name) / "release"
        (cls.release / "native").mkdir(parents=True)
        cxx_build(FIXTURE / "scale.cc", cls.release / "native/scale.so")
        cxx_build(FIXTURE / "crash.cc", cls.release / "native/crash.so")
        cls.has_cuda = HAS_GPU and cuda_build(FIXTURE / "gpu_scale.cu", cls.release / "native/gpu_scale.so") is not None
        built = rust_build(Path(cls.temp.name))
        cls.has_rust = built is not None
        if built:
            shutil.copy(built, cls.release / "native/rust_add.so")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def entries(self):
        entries = {"cxx-scale": {"source": "tvm_ffi", "entrypoint": "native/scale.so:scale"}}
        if self.has_rust:
            entries["rust-add"] = {"source": "tvm_ffi", "entrypoint": "native/rust_add.so:add_const"}
        return entries

    def test_cpp_and_rust_providers_bind_and_compute_on_shared_memory(self):
        selected = {"decode": {"scale": "cxx-scale"}}
        if self.has_rust:
            selected["decode"]["add"] = "rust-add"
        providers = ReleaseModules(self.release).stage_providers(selected, self.entries())
        x = numpy.arange(4, dtype=numpy.float32)
        y = numpy.zeros(4, dtype=numpy.float32)
        providers["decode"]["scale"](x, y, 2.5)
        self.assertEqual(y.tolist(), [0.0, 2.5, 5.0, 7.5])
        if self.has_rust:
            providers["decode"]["add"](x, y, 1.0)
            self.assertEqual(y.tolist(), [1.0, 2.0, 3.0, 4.0])
        else:
            self.skipTest("Rust 1.95 plugin toolchain or TVM_FFI_SRC is unavailable; C++ path verified")

    def test_slots_sharing_a_provider_receive_one_handle(self):
        selected = {"decode": {"a": "cxx-scale", "b": "cxx-scale"}}
        providers = ReleaseModules(self.release).stage_providers(selected, self.entries())
        self.assertIs(providers["decode"]["a"], providers["decode"]["b"])

    def test_library_must_stay_inside_the_release(self):
        modules = ReleaseModules(self.release)
        for entry in ("../outside.so:f", "/abs/lib.so:f", "native/../../x.so:f"):
            with self.subTest(entry), self.assertRaises(ValueError):
                modules.resolve_callable("tvm_ffi", entry, "test")
        with self.assertRaises(FileNotFoundError):
            modules.resolve_callable("tvm_ffi", "native/absent.so:f", "test")
        with self.assertRaises(Exception):
            modules.resolve_callable("tvm_ffi", "native/scale.so:missing", "test")

    def test_planning_accepts_a_declared_library_and_rejects_a_missing_one(self):
        target = {"stage_composition": {"providers": {"p": {}},
                                        "stages": {"s": {"slot": {"provider": "p"}}}},
                  "stage_entrypoints": {"p": {"source": "tvm_ffi", "entrypoint": "native/scale.so:scale"}}}
        plan = {"options": {}}
        configure_plugins(plan, target, {"native/scale.so": {}})
        self.assertEqual(plan["options"]["stage_entrypoints"], target["stage_entrypoints"])
        with self.assertRaisesRegex(ValueError, "missing from target files"):
            configure_plugins({"options": {}}, target, {})
        bad = dict(target, stage_entrypoints={"p": {"source": "tvm_ffi", "entrypoint": "../x.so:f"}})
        with self.assertRaises(ValueError):
            configure_plugins({"options": {}}, bad, {"../x.so": {}})

    @unittest.skipUnless(HAS_GPU, "needs torch with a CUDA device")
    def test_cuda_provider_computes_on_device_memory_without_a_copy(self):
        if not self.has_cuda:
            self.skipTest("nvcc or CUDA_HOME is unavailable")
        providers = ReleaseModules(self.release).stage_providers(
            {"s": {"x": "g"}}, {"g": {"source": "tvm_ffi", "entrypoint": "native/gpu_scale.so:gpu_scale"}})
        gpu_scale = providers["s"]["x"]
        x = torch.arange(1 << 20, dtype=torch.float32, device="cuda")
        y = torch.zeros_like(x)
        before = torch.cuda.memory_allocated()
        gpu_scale(x, y, 3.0)
        torch.cuda.current_stream().synchronize()
        self.assertEqual(torch.cuda.memory_allocated(), before, "the plugin allocated or copied device memory")
        self.assertTrue(torch.equal(y, x * 3.0))
        self.assertEqual(y.device.type, "cuda")

    @unittest.skipUnless(HAS_GPU, "needs torch with a CUDA device")
    def test_cuda_provider_is_ordered_on_the_framework_stream(self):
        if not self.has_cuda:
            self.skipTest("nvcc or CUDA_HOME is unavailable")
        gpu_scale = ReleaseModules(self.release).stage_providers(
            {"s": {"x": "g"}}, {"g": {"source": "tvm_ffi", "entrypoint": "native/gpu_scale.so:gpu_scale"}})["s"]["x"]
        x = torch.ones(1 << 22, device="cuda")
        y = torch.zeros_like(x)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # Work queued before the plugin on this stream must finish first, and no host sync is used.
            x.mul_(2.0)
            gpu_scale(x, y, 5.0)
            z = y + 1.0
        stream.synchronize()
        self.assertTrue(torch.equal(z, torch.full_like(x, 11.0)))

    @unittest.skipUnless(HAS_GPU, "needs torch with a CUDA device")
    def test_cuda_provider_rejects_host_tensors_with_an_error(self):
        if not self.has_cuda:
            self.skipTest("nvcc or CUDA_HOME is unavailable")
        gpu_scale = ReleaseModules(self.release).stage_providers(
            {"s": {"x": "g"}}, {"g": {"source": "tvm_ffi", "entrypoint": "native/gpu_scale.so:gpu_scale"}})["s"]["x"]
        host = torch.zeros(4)
        with self.assertRaisesRegex(ValueError, "needs CUDA tensors"):
            gpu_scale(host, host, 1.0)
        device = torch.zeros(4, device="cuda")
        self.assertIsNone(gpu_scale(device, device, 1.0))

    def test_plugin_exception_is_an_error_and_the_worker_keeps_running(self):
        providers = ReleaseModules(self.release).stage_providers(
            {"s": {"x": "boom"}}, {"boom": {"source": "tvm_ffi", "entrypoint": "native/crash.so:boom_exc"}})
        with self.assertRaisesRegex(ValueError, "plugin rejected input"):
            providers["s"]["x"](1)
        self.assertEqual(providers["s"]["x"].__class__.__name__, "Function")

    def test_plugin_segfault_ends_only_the_worker_process(self):
        program = (
            "import sys; sys.path.insert(0, sys.argv[1])\n"
            "from runtime.release_modules import ReleaseModules\n"
            "p = ReleaseModules(sys.argv[2]).stage_providers({'s': {'x': 'boom'}}, "
            "{'boom': {'source': 'tvm_ffi', 'entrypoint': 'native/crash.so:boom_segv'}})\n"
            "print('loaded', flush=True)\n"
            "p['s']['x'](1)\n"
            "print('survived')\n"
        )
        run = subprocess.run([sys.executable, "-c", program, str(ROOT / "src"), str(self.release)],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, -signal.SIGSEGV)
        self.assertIn("loaded", run.stdout)
        self.assertNotIn("survived", run.stdout)


if __name__ == "__main__":
    unittest.main()
