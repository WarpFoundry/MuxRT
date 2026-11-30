"""Resolve the user's model placement before emitting runnable device plans."""

import json


def read_deployment(path, roots):
    if path is None:
        return list(roots), {}
    data = json.loads(path.read_text())
    if (
        not isinstance(data, dict)
        or set(data) != {"models"}
        or not isinstance(data["models"], list)
    ):
        raise ValueError("deployment requires a models array")
    settings = {}
    for row in data["models"]:
        if (
            not isinstance(row, dict)
            or "path" not in row
            or row.keys()
            - {"path", "device", "max_sessions", "outside_pool_mib", "prewarm"}
        ):
            raise ValueError("invalid model deployment fields")
        root = (path.parent / row["path"]).resolve()
        if root in settings:
            raise ValueError(f"duplicate model root {root}")
        if "prewarm" in row and type(row["prewarm"]) is not bool:
            raise ValueError(f"invalid prewarm for {root}")
        for key in ("max_sessions", "outside_pool_mib"):
            if key in row and (
                type(row[key]) is not int
                or row[key] < (1 if key == "max_sessions" else 0)
            ):
                raise ValueError(f"invalid {key} for {root}")
        settings[root] = row
    if roots:
        raise ValueError("give model paths in --deployment or as positional arguments")
    return list(settings), settings


def select(candidates, row):
    target = row.get("device", "gpu")
    if target in ("gpu", "npu"):
        prefix = "cuda:" if target == "gpu" else "npu:"
        return [
            p
            for p in candidates
            if len(p["compute"]) == 1 and p["compute"][0].startswith(prefix)
        ]
    if isinstance(target, str) and target.startswith(("cuda:", "npu:")):
        return [p for p in candidates if p["compute"] == [target]]
    raise ValueError(
        f"unsupported placement {target!r}; use gpu, npu or a physical queue ID"
    )


def fix_capacity(plan, row):
    concurrent = max(
        1,
        plan.get("decode_batch", 1),
        *plan.get("batch", {}).values(),
        *plan.get("step_batch", {}).values(),
    )
    plan["max_sessions"] = row.get("max_sessions", plan.get("max_sessions", concurrent))
    plan["fixed_memory"] = {"outside_pool_mib": row.get("outside_pool_mib", 192)}
