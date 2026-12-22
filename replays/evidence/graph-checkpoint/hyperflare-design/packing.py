"""Offline probe only. Run in a fresh process against the pinned reference checkout."""
import itertools
import json
from pathlib import Path
import subprocess
import sys

checkout = Path(sys.argv[1]).resolve()
revision = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
if revision != "b55f58a3a2f5ee031d70876a5376d1da3d74133e":
    raise ValueError("use the reference revision recorded in the design review")
sys.path.insert(0, str(checkout))
from scripts.scheduling_sim.model import Graph, Value, View
from scripts.scheduling_sim.scheduler import candidates

# Exhaust all ordered four-request lengths. No arrivals, queue age, resource
# contention, service-level objectives, speculation or GPU times are modeled.
value = Value(64)
cases = list(itertools.product(range(32, 257, 32), repeat=4))
report = dict(revision=revision, sizes=list(range(32, 257, 32)), cases=len(cases),
              batch=4, per_request=256, output_value=value.decode_value, by_budget={})
for budget in (256, 512, 768):
    graph = Graph("prefill", 1., prefill_capacity=256, prefill_batch_capacity=4,
                  packed_token_capacity=budget)
    feasible = missed = skips_first = 0
    worst = None
    for lengths in cases:
        views = [View(str(i), n, 16, ()) for i, n in enumerate(lengths)]
        actions = candidates(views, (graph,), value)
        options = [ids for width in range(2, 5) for ids in itertools.combinations(range(4), width)
                   if sum(lengths[i] for i in ids) <= budget]
        if not options:
            assert not actions
            continue
        feasible += 1
        action, = actions
        selected = tuple(sorted(int(lane.name) for lane in action.lanes))
        assert selected in options
        skips_first += 0 not in selected
        def score(ids):
            return sum(lengths[i]+value.decode_value for i in ids)
        best = max(options, key=score)
        obtained = sum(lane.useful_work(value) for lane in action.lanes)
        assert score(selected) == obtained <= score(best)
        if obtained < score(best):
            missed += 1
            gap = score(best) - obtained
            if worst is None or gap > worst["gap"]:
                worst = dict(lengths=lengths, chosen=selected, optimal=best, score=obtained,
                             maximum=score(best), gap=gap)
    report["by_budget"][budget] = dict(feasible=feasible, missed=missed,
                                        omitted_first=skips_first, worst=worst)
print(json.dumps(report, indent=2))
