"""Install an out-of-tree descriptor and run its recurrent session through the service and SDK."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from service import ROOT, call


def verify():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        model = root / "custom-checkpoint"
        shutil.copytree(ROOT/"examples/recurrent_sensor", model)
        entry = model / "entry.py"
        entry.write_text("""from pathlib import Path
from . import adapter

load = adapter.load

def describe(*args):
    workers, plans = adapter.describe(*args)
    workers["sensor"]["args"][-1] = str(Path(__file__).resolve())
    return workers, plans
""")
        catalog = root / "catalog.json"
        catalog.write_bytes(subprocess.check_output([sys.executable, ROOT/"tools/catalog.py", model,
                                                    "--catalog-adapter", entry]))
        manifest = json.loads(catalog.read_text())
        plan, = manifest["plans"]
        assert plan["model"] == model.name and list(manifest["plugins"]) == ["sensor"]
        job = dict(id="monitor", task="filter", input={"initial":0.2}, trace=True)
        chunks = [dict(sequence=i, end=i==2, data={"observations":x})
                  for i,x in enumerate([[0.1,0.7],[-0.3],[0.6,0.2]])]
        raw = "".join(json.dumps(x)+"\n" for x in [job,*chunks])
        sdk = subprocess.run([ROOT/"target/release/examples/stream_input",catalog,plan["id"]],
                             input=raw, text=True, capture_output=True, check=True, timeout=20)
        direct = [json.loads(row) for row in sdk.stdout.splitlines()]
        sock = root / "engine.sock"
        proc = subprocess.Popen([ROOT/"target/release/edge","serve",catalog,sock])
        try:
            for _ in range(500):
                if sock.exists() or proc.poll() is not None:
                    break
                time.sleep(0.01)
            replies = [call(sock,job)]
            for chunk in chunks:
                replies.append(call(sock,dict(append_input=job["id"],chunk=chunk)))
            state = 0.2
            expected = [state]
            for chunk in chunks:
                for x in chunk["data"]["observations"]:
                    state = math.tanh(0.75*x - 0.5*state + 0.125)
                expected.append(state)
            for i,(a,b) in enumerate(zip(replies,direct,strict=True)):
                key = "ok" if i==3 else "partial"
                assert a[key]==b[key] and a[key]["estimate"]==expected[i], (a,b)
            trace = replies[-1]["trace"]
            assert [v["work"] for v in trace] == [dict(unit="observations",count=n) for n in [0,2,1,2]]
            assert all(t["phase"]=="filter_update" and t["tokens"]==0 for t in trace)
            return {"plugin":"external scalar recurrence", "service_equals_sdk":True,"estimates":expected,
                    "work":[t["work"] for t in trace],"final":replies[-1]["ok"]}
        finally:
            proc.terminate()
            proc.wait(timeout=20)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
