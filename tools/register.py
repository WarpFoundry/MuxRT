"""Publish an accepted MLP candidate as a new version of an existing deployment plan."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from publish import publish


def register(catalog_path, plan_id, measurement, directory, url, output):
    decision = json.loads((measurement / "decision.json").read_text())
    if not decision.get("accepted"):
        raise ValueError("candidate did not pass its declared thresholds")
    result = json.loads((measurement / "measurement/report.json").read_text())
    quality = dict(
        suite=result["score"]["panel_sha256"], score=result["score"]["score"]
    )
    if (
        quality != decision["plan_quality"]
        or quality["score"] < decision["target_score"]
        or decision["prefill_ratio"] > decision["max_prefill_ratio"]
    ):
        raise ValueError("decision and measured evidence disagree")
    catalog = json.loads(catalog_path.read_text())
    original = next(p for p in catalog["plans"] if p["id"] == plan_id)
    candidate = deepcopy(original)
    if candidate["options"].get("adapter"):
        raise ValueError("candidate requires an unadapted text model")
    artifacts = [
        f"variant/{p.name}={p}"
        for p in sorted((measurement / "weights").iterdir())
        if p.is_file()
    ]
    artifacts.extend(
        [
            f"measurement/report.json={measurement}/measurement/report.json",
            f"measurement/decision.json={measurement}/decision.json",
        ]
    )
    release = {**candidate.get("release", {}), **publish(directory, artifacts, url)}
    version = hashlib.sha256(json.dumps(release, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    candidate.update(
        id=original["id"] + "-" + version, quality=quality, release=release
    )
    candidate["options"]["variant"] = "@release/variant"
    if not any(p["id"] == candidate["id"] for p in catalog["plans"]):
        catalog["plans"].append(candidate)
    with output.open("x") as out:
        json.dump(catalog, out, indent=2)
    return candidate["id"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("catalog", "plan", "candidate", "objects", "url", "output"):
        p.add_argument(k, type=str if k in ("plan", "url") else Path)
    a = p.parse_args()
    print(register(a.catalog, a.plan, a.candidate, a.objects, a.url, a.output))
