"""Re-evaluate existing independent prompt panels without running a GPU."""
import json
from pathlib import Path

from axonmill.compilers.select_decoder import faster, measure, route

root = Path(__file__).resolve().parent.parent
summary = {}
for name in ("decoder-routes", "shared-worker", "multi-route", "opening-batches", "window/selection"):
    first, second = sorted((root / name).glob("panel*.json"))
    panels = [json.loads(path.read_bytes()) for path in (first, second)]
    metrics = [measure(panel) for panel in panels]
    pooled = sorted(int(n) for n in metrics[0] if all(faster(group[n]) for group in metrics))
    width = panels[0].get("batch_size", 1)
    budget = width * max(panels[0]["session_mib"])
    choice = route(*panels, budget, shared_worker=True, fallback_control=True)
    results = choice["screening"]["results"]
    summary[name] = dict(pooled=pooled, accepted=choice.get("lengths", []),
                         shared_session_mib=budget, selected_session_mib=choice["total_session_mib"],
                         rejected={n: results[str(n)]["rejected"] for n in pooled
                                   if results[str(n)]["rejected"]})
print(json.dumps(summary, indent=2))
