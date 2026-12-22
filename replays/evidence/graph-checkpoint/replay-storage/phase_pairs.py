"""Audit possible phase handoffs in this recorded search, without predicting latency."""
from itertools import permutations
import json
from pathlib import Path

from verify import choices, data


def audit(root):
    result = {}
    for model, receipt in choices(root).items():
        plans = json.loads(data(root / model, "trials"))["plans"]
        scores = receipt["scores"]
        if set(plans) != set(scores):
            raise ValueError("missing plan measurements")
        groups = {}
        for first, decode in permutations(plans, 2):
            left, right = plans[first], plans[decode]
            delta = sorted(k for k in left.keys() | right.keys()
                           if k not in left or k not in right or left[k] != right[k])
            if any(k in delta for k in ("graph_sha256", "weights_sha256")):
                raise ValueError("mixed source identities")
            if "contiguous_history" in delta:
                reason = "history_layout"
            elif delta == ["reserved_session"]:
                reason = "same_execution"
            else:
                # Even a new, unknown difference needs a lowering proof.
                reason = "needs_joint_lowering"
            groups.setdefault(reason, []).append(dict(first=first, decode=decode, delta=delta))
        # These are diagnostic extrema, never a deployment decision or a composite score.
        leaders = {phase: max(scores, key=lambda name: scores[name][phase])
                   for phase in ("first", "decode")}
        result[model] = dict(selected=receipt["selected"], leaders=leaders,
                             counts={k: len(v) for k, v in groups.items()}, pairs=groups)
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
