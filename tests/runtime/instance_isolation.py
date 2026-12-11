"""Check on-demand loading and worker process isolation through the service socket."""
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from tests.harness.service import call as control
from tests.harness import binaries

root = Path(__file__).resolve().parents[2]
example = root / "tests/fixtures/linear"
job = json.loads((example / "requests.jsonl").read_text())


def call(address, plan, ident):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(5)
        client.connect(str(address))
        client.sendall((json.dumps(dict(job, plan=plan, id=ident)) + "\n").encode())
        with client.makefile() as stream:
            return json.loads(stream.readline())


with tempfile.TemporaryDirectory() as temp:
    folder = Path(temp)
    catalog = json.loads((example / "catalog.json").read_text())
    start_log = folder / "started"
    wrapper = folder / "probe.py"
    wrapper.write_text("""import json, os, runpy, sys
from pathlib import Path

label, log, worker = sys.argv[1:]
with Path(log).open("a") as f:
    f.write(f"{label} {os.getpid()}\\n")

def inspect(lines):
    for line in lines:
        if label == "crash" and json.loads(line)["op"] in ("tick", "batch"):
            os._exit(17)
        yield line

sys.stdin = inspect(sys.stdin)
runpy.run_path(worker, run_name="__main__")
""")
    base = catalog["plans"][0]
    base["options"]["weights"] = str(example / "weights.json")
    catalog["plans"] = [dict(base, id=k, model=k, plugin=k) for k in ("ok", "crash")]
    catalog["plugins"] = {
        k: {"program": "python3", "args": [str(wrapper), k, str(start_log),
                                           str(example / "worker.py")]}
        for k in ("ok", "crash")
    }
    manifest = folder / "catalog.json"
    manifest.write_text(json.dumps(catalog))
    address = folder / "muxrt.sock"
    service = subprocess.Popen([binaries.muxrt(), "serve", manifest, address])
    try:
        for _ in range(200):
            if address.exists():
                break
            assert service.poll() is None
            time.sleep(0.01)
        assert address.exists() and not start_log.exists()
        first = call(address, "ok", "before")
        assert first["ok"]["vectors"] == [[1, 0], [0, 1]], first
        initial = start_log.read_text().splitlines()
        assert len(initial) == 1 and initial[0].startswith("ok ")
        rows = control(address, {"instances": True})["instances"]
        cpu = rows["ok"]["host_cpu"]
        pid = int(initial[0].split()[1])
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        assert cpu["pid"] == pid and cpu["threads"] == int(stat[17])
        assert cpu["user_ticks"] <= int(stat[11]) and cpu["system_ticks"] <= int(stat[12])
        assert "host_cpu" not in rows["crash"]
        fault = call(address, "crash", "fault")
        assert "error" in fault and fault["id"] == "fault", fault
        assert call(address, "ok", "after")["ok"] == first["ok"]
        final = start_log.read_text().splitlines()
        assert len(final) == 2 and final[0] == initial[0] and final[1].startswith("crash ")
        rows = control(address, {"instances": True})["instances"]
        assert rows["ok"]["host_cpu"]["pid"] == pid and "host_cpu" not in rows["crash"]
        assert service.poll() is None
    finally:
        service.terminate()
        service.wait(timeout=5)
