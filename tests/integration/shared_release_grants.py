"""Start two profiles of one release whose combined fixed grants exceed device capacity."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tests.integration.service import call
from tests.runtime.package_checkpoints import measured_service


def replay(binary, deployment, profiles, request, expected):
    with TemporaryDirectory() as tmp, measured_service(
        Path(tmp), deployment, dict(os.environ), binary=binary
    ) as (sock, digest):
        plans = call(sock, {"models": True})["plans"]
        active, sibling = (next(key for key, value in plans.items() if value["profile"] == profile)
                           for profile in profiles)
        assert plans[active]["revision"] == plans[sibling]["revision"]
        assert plans[active]["compute"] == plans[sibling]["compute"]

        def start(plan):
            return subprocess.run([binary, "start", sock, plan], capture_output=True, text=True, timeout=120)

        def owners():
            return [row for row in call(sock, {"resources": True})["owners"]
                    if row["kind"] == "resident" and row["plan"] in (active, sibling)]

        def infer(ident):
            reply = call(sock, dict(request, plan=active, id=ident))
            output = {field: reply["ok"][field] for field in expected}
            assert output == expected, reply
            return output

        started = start(active)
        assert started.returncode == 0, started.stderr
        instance = call(sock, {"instances": True})["instances"][active]
        fixed = instance["load_report"]["fixed_memory"]["reserved_mib"]
        before = infer("prior")
        (owner,) = owners()
        assert owner["plan"] == active and owner["reserved_mib"] == fixed
        declined = start(sibling)
        assert declined.returncode != 0, declined.stdout
        instances = call(sock, {"instances": True})["instances"]
        admission = instances[sibling]["lifecycle"]["prewarm"]
        assert admission["status"] == "skipped_capacity", admission
        assert instances[active]["host_cpu"]["pid"] == instance["host_cpu"]["pid"]
        assert owners() == [owner]
        after = infer("after")
        return dict(controller_sha256=digest, revision=plans[active]["revision"],
                    active=active, sibling=sibling, admission=admission,
                    worker_pid=instance["host_cpu"]["pid"], fixed=fixed,
                    before=before, after=after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "deployment", "case", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profiles", required=True, nargs=2, metavar=("ACTIVE", "SIBLING"))
    args = parser.parse_args()
    case = json.loads(args.case.read_bytes())
    report = replay(args.binary.resolve(), json.loads(args.deployment.read_bytes()),
                    args.profiles, case["request"], case["expected"])
    args.output.write_text(json.dumps(report, indent=2) + "\n")
