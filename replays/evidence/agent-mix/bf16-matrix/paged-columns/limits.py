"""Exercise a four-request burst at the exact resolved GPU limit on two workers."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def run(cli, model, folder, previous=None):
    subprocess.run([cli, "import", model, folder, "--max-sessions", "4"],
                   stdout=subprocess.DEVNULL, check=True)
    deploy = folder / "deploy.json"
    original = json.loads(deploy.read_text())
    catalog = json.loads(subprocess.check_output([cli, "resolve", deploy]))
    plan, = catalog["plans"]
    queue, = plan["compute"]
    domain = catalog["compute_devices"][queue]["pool_domain"]
    assert plan["max_sessions"] == 4 and plan["options"]["paged_kv_dtype"] == "BF16"
    limit = plan["resident_mib"][domain] + plan["work_mib"][domain]
    if previous:
        assert limit > previous["limit_mib"]
        assert previous["domain"] == domain
    for cap in sorted({limit - 1, previous["limit_mib"] if previous else limit - 1}):
        deploy.write_text(json.dumps(dict(original, memory_limits_mib={domain: cap})))
        rejected = subprocess.run([cli, "resolve", deploy], capture_output=True, text=True)
        assert rejected.returncode and f"requires {limit} MiB on {domain}, capacity {cap} MiB" in rejected.stderr
    deploy.write_text(json.dumps(dict(original, memory_limits_mib={domain: limit})))
    resolved = json.loads(subprocess.check_output([cli, "resolve", deploy]))
    assert resolved["devices"][domain] == limit
    jobs = [dict(id=str(i), task="generate", model=plan["model"], trace=True,
                 input=dict(input_ids=[1, 2, 3, 4] * (n // 4) + [16+i] * (n % 4),
                            max_new_tokens=8)) for i, n in enumerate((17, 31, 64, 128))]
    raw = subprocess.check_output([cli, "run", deploy], input=json.dumps(jobs)+"\n", text=True, timeout=120)
    rows = list(map(json.loads, raw.splitlines()))
    assert len(rows) == 4 and all(row["trace"][0]["batch_width"] == 4 for row in rows), rows
    outputs = {r["id"]: r["ok"]["token_ids"] for r in rows}
    assert outputs.keys() == {j["id"] for j in jobs} and all(len(ids) == 8 for ids in outputs.values())
    if previous:
        assert outputs == previous["outputs"]
    return dict(domain=domain, limit_mib=limit, outputs=outputs)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("old", "new", "model"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        current = run(args.new, args.model, Path(tmp) / "current")
        prior = run(args.old, args.model, Path(tmp) / "prior", current)
        print(args.model.name, prior["limit_mib"], "->", current["limit_mib"], "MiB, all IDs matched")
