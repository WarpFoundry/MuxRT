"""Exercise the shared checkpoint parser independently of GPU model code."""
import json
from pathlib import Path
import subprocess
import tempfile

from tests.harness.service import ROOT


def main():
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"reader"
        path = Path(tmp)/"weights.safetensors"
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-I", ROOT/"src/platform/native/include",
                        ROOT/"tests/fixtures/execution_plan/safetensors.cpp", "-o", exe], check=True)
        weight = dict(shape=[2, 2], dtype="F16", data_offsets=[4, 12])
        prefix = dict(shape=[1], dtype="F32", data_offsets=[0, 4])
        valid = dict(weight=weight, z=prefix, __metadata__={"origin": "test"})

        def check(header, *, length=12, ok=False, delta=0):
            raw = (header if isinstance(header, str) else json.dumps(header)).encode()
            raw += b" "*(-len(raw) % 8)
            path.write_bytes((len(raw)+delta).to_bytes(8, "little")+raw+bytes(length))
            result = subprocess.run([exe, path], capture_output=True, text=True, timeout=5)
            assert result.returncode == (0 if ok else 1), (header, result.stderr)
            if ok:
                assert result.stdout.split() == [str(8+len(raw)), "12", "4", "8"]
            else:
                assert result.stderr

        check(valid, ok=True)
        for change in (dict(shape=[4]), dict(shape=[2, 3]), dict(shape=[2**63, 8]),
                       dict(shape=[-2, -2]), dict(shape=[True, 4]), dict(dtype="BF16"),
                       dict(dtype="unknown"), dict(data_offsets=[3, 11]),
                       dict(data_offsets=[4, 13]), dict(data_offsets=[4.0, 12]),
                       dict(data_offsets=[12, 4]), dict(data_offsets=[4])):
            check(dict(valid, weight=dict(weight, **change)))
        check(dict(valid, z=dict(prefix, data_offsets=[4, 8])))  # Overlap
        check(dict(weight=weight))  # Gap
        check(dict(weight=dict(weight, data_offsets=[2, 10]),
                   z=dict(dtype="F16", shape=[1], data_offsets=[0, 2])), length=10)
        check(valid, length=13)
        check(valid, length=11)
        check(valid, delta=1)
        check(valid, delta=24)
        check(dict(valid, __metadata__={"key": "x"*4096}))
        check('{"weight": {},'+json.dumps(valid)[1:])
        check(json.dumps(valid).replace('"dtype": "F16"', '"dtype": "BF16", "dtype": "F16"'))


if __name__ == "__main__":
    main()
