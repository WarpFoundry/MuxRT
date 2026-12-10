"""Compile a C++ device plugin against device_plugin.hpp and drive it over the JSON-lines protocol."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from tests.harness.service import ROOT


def ask(exe, request, env=None):
    done = subprocess.run(
        [exe], input=json.dumps(request) + "\n", text=True, capture_output=True, env=env
    )
    return [json.loads(line) for line in done.stdout.splitlines()], done.returncode


def trial(include):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        exe = tmp / "plugin"
        subprocess.run(
            ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-I", ROOT / "src/platform/native/include", "-I", include,
             ROOT / "tests/fixtures/device_plugin/fixture.cpp", "-o", exe],
            check=True,
        )
        [hello], code = ask(exe, {"op": "hello"})
        assert code == 0 and hello["ok"]["abi"] == 1, hello
        assert hello["ok"]["builders"][0]["program_format"] == "muxrt.fixture.program"

        [inventory], _ = ask(exe, {"op": "discover", "inventory": {}})
        assert inventory["ok"]["devices"][0]["id"] == "native-fixture:0"

        [first], _ = ask(exe, {"op": "fingerprint", "domain": "native-fixture:0"})
        [other], _ = ask(exe, {"op": "fingerprint", "domain": "native-fixture:0"},
                         env={"FIXTURE_DRIVER": "2"})
        assert first["ok"]["driver"] == "1" and other["ok"]["driver"] == "2"

        graph = tmp / "graph.json"
        graph.write_text('{"ops":["embed"]}')
        out = tmp / "program"
        out.mkdir()
        request = {
            "source": {"format": "muxrt.reference", "path": str(graph), "digest": "sha256:g"},
            "state_spec": {"kv": "paged"}, "state_spec_digest": "sha256:s",
            "buckets": [1, 8], "budget": {"seconds": 60, "memory_mib": 64},
            "fingerprint": first["ok"], "fingerprint_digest": "sha256:f", "output": str(out),
        }
        lines, code = ask(exe, {"op": "build", "builder": "native-fixture", "request": request})
        assert code == 0, lines
        *events, result = lines
        assert [e["event"] for e in events] == [
            {"ready": [1]}, {"progress": 0.5, "note": "bucket 1"},
            {"ready": [8]}, {"progress": 1.0, "note": "bucket 8"},
        ]
        manifest = result["ok"]
        assert manifest == json.loads((out / "program.json").read_text())
        assert (manifest["abi"], manifest["fingerprint"], manifest["state_spec_digest"]) == (
            1, "sha256:f", "sha256:s")
        assert manifest["files"] == ["graph.json", "bucket-1.json", "bucket-8.json"]
        assert (out / "graph.json").read_text() == graph.read_text()

        [bound], _ = ask(exe, {"op": "bind", "program": str(out), "manifest": manifest, "plan": {}})
        assert bound["ok"]["args"] == ["--program", str(out)]

        [error], code = ask(exe, {"op": "nope"})
        assert code == 1 and error == {"error": "unknown op nope"}
        [error], code = ask(exe, {"op": "fingerprint"})
        assert code == 1 and "error" in error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-include", default="/usr/include")
    trial(parser.parse_args().json_include)
    print("native device plugin protocol: ok")
