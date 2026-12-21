from pathlib import Path
from types import SimpleNamespace
from statistics import median
import json, sys
from replays.benchmarks.graph_baseline import panel, run, digest

host, source, root, out = map(Path, sys.argv[1:5])
cases = panel(source, 42)
names = sys.argv[5:] or ["native", "body"]
data = {}
for backend, order in (("onnx", names), ("pt2", names[::-1])):
    for name in order:
        folder = Path(str(root)+"-"+name)/backend
        args = SimpleNamespace(host=host, folder=folder, published_stream=True)
        manifest = folder/"package/muxrt_model.json"
        target = json.loads(manifest.read_bytes())["targets"]["cuda"]
        row = run(args, "muxrt", cases, out.parent/"cache")
        row.update(resident_mib=target["resident_mib"]["$device"], manifest=digest(manifest),
                   worker=digest(folder/"package/worker"), weights=digest(folder/"package/weights.bin"))
        data[backend+"-"+name] = row
        print(backend, name, row["peak_mib"], row["resident_mib"], [
            [round(median(s[k] for s in row["samples"] if s["length"] == n), 3)
             for k in ("first_ms", "remaining_ms")] for n in (16, 128, 512)], flush=True)
assert len({r["worker"] for r in data.values()}) == len({r["weights"] for r in data.values()}) == 1
for name in names:
    assert data["onnx-"+name]["manifest"] == data["pt2-"+name]["manifest"]
for key, r in data.items():
    print(key, "changed", sum(a["ids"] != b["ids"] for a,b in zip(
        data["onnx-native"]["samples"],r["samples"],strict=True)))
out.write_text(json.dumps(dict(host=digest(host), runs=data),indent=2)+"\n")
