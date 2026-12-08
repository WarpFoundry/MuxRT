"""Install an external two-bit table package and verify a live weight loan through the SDK."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def replay(python):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "unknown-model"
        shutil.copytree(ROOT / "tests/fixtures/packed_lookup", package)
        payload = bytes(range(256)) * 512
        (package / "table.bin").write_bytes(payload)

        def catalog():
            return subprocess.run(
                [
                    sys.executable,
                    ROOT / "src/products/muxrt/tools/catalog.py",
                    package,
                    "--gpu-only",
                    "--python",
                    python,
                ],
                text=True,
                capture_output=True,
            )

        valid = catalog()
        assert valid.returncode == 0, valid.stderr
        cfg = json.loads(valid.stdout)
        (plan,) = cfg["plans"]
        (domain,) = plan["compute"]
        ids = [124083, 874, 524287, 301, 247]
        expected = sum((-7, 0, 3, 9)[payload[i // 4] >> (2 * (i % 4)) & 3] for i in ids)
        job = dict(id="path", task="score-path", input={"indices": ids}, trace=True)
        env = os.environ | {"MUXRT_CACHE": str(root / "cache")}
        with serve(root, cfg, env) as sock:
            row = call(sock, job)
            assert row.get("ok") == {"score": expected}, row.get("error")
            resources = row["trace"][0]["resources"]
            assert resources["reclaimable_mib"] == {domain: 2}
            pool = resources["resident_pool_bytes"][domain]
            assert pool["allocated"] == pool["quota"] == 2 << 20
            assert all(
                t["resources"]["resident_pool_bytes"][domain]["allocation_generation"]
                == pool["allocation_generation"]
                for t in row["trace"]
            )
        raw = subprocess.run(
            [
                ROOT / "target/release/examples/renew_resident",
                root / "catalog.json",
                plan["id"],
                domain,
            ],
            env=env,
            input=json.dumps(job),
            text=True,
            capture_output=True,
            check=True,
        )
        sdk = json.loads(raw.stdout)
        assert sdk["object"] == "weight/lookup" and sdk["granted_mib"] == 2
        assert sdk["output_equal"] and sdk["overgrant_and_duplicate_rejected"]
        assert sdk["ordinary"]["resident_pool_bytes"][domain]["allocated"] == 0
        assert sdk["resumed"]["resident_pool_bytes"][domain]["allocated"] == 2 << 20
        trimmed = sdk["ordinary"]["resident_pool_bytes"][domain][
            "allocation_generation"
        ]
        rebuilt = sdk["resumed"]["resident_pool_bytes"][domain]["allocation_generation"]
        initial = sdk["initial"]["resident_pool_bytes"][domain]["allocation_generation"]
        assert initial < trimmed < rebuilt
        entry = package / "muxrt_model.py"
        # The provider must account for even the narrowest declared phase's workspace.
        entry.write_text(
            entry.read_text().replace(
                '"provider_options":',
                '"phase_work_mib":{"lookup":{"$device":1}}, "provider_options":',
            )
        )
        rejected = catalog()
        assert (
            rejected.returncode
            and "stream window exceeds the dispatch workspace" in rejected.stderr
        )
        return dict(
            device=domain,
            packed_bytes=len(payload),
            indices=ids,
            reference_score=expected,
            service_output=row["ok"],
            work=[s["work"] for s in row["trace"]],
            sdk=sdk,
            rejected_underbudget_phase=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("python")
    p.add_argument("report", type=Path)
    args = p.parse_args()
    args.report.write_text(json.dumps(replay(args.python), indent=2) + "\n")
