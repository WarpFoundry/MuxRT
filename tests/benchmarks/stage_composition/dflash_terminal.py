"""Replay target-only speculative decoding requests against frozen greedy tokens through the service."""

import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from tests.benchmarks.stage_composition.panel import start_ready, worker_receipt
from tests.integration.service import call
from tests.runtime.package_checkpoints import measured_service


def replay(binary, deployment, rows, reverse, *, require_target_only=True):
    cases = ("one", "two", "first_stop")
    measurements = []
    with TemporaryDirectory() as tmp, measured_service(
        Path(tmp), deployment, dict(os.environ), binary=binary
    ) as (sock, digest):
        plan, = call(sock, {"instances": True})["instances"]
        activation = worker_receipt(start_ready(sock, plan))
        for index, row in enumerate([rows[0], *rows]):
            reference = row["token_ids"][0]
            assert len(reference) >= 2
            for case in reversed(cases) if (index + reverse) % 2 else cases:
                limit = {"one": 1, "two": 2, "first_stop": 64}[case]
                stops = [reference[0]] if case == "first_stop" else [151645, 151643]
                job = dict(id=f"{index}-{case}", plan=plan, task="spec-generate",
                           input=dict(input_ids=row["input_ids"][0], max_new_tokens=limit,
                                      stop_ids=stops, temperature=0))
                start = perf_counter_ns()
                response = call(sock, job)
                duration = (perf_counter_ns() - start) / 1e6
                output = response["ok"]
                expected = reference[:2] if case == "two" else reference[:1]
                assert output["token_ids"] == expected, (case, output, expected)
                assert output["verification_steps"] == len(expected) - 1
                if require_target_only:
                    assert output["proposed_tokens"] == 0
                if index:
                    measurements.append(dict(prompt=row["id"], case=case, token_ids=expected, proposed_tokens=output["proposed_tokens"], ms=duration))
    return dict(controller_sha256=digest, plan=plan, worker=activation, samples=measurements)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "previous", "candidate", "reference", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--control-may-draft", action="store_true",
                     help="allow a comparison release that also drafts the final output position")
    args = cli.parse_args()
    with gzip.open(args.reference, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    starts = []
    for index, arm in enumerate(("previous", "candidate", "candidate", "previous")):
        deployment = json.loads(getattr(args, arm).read_text())
        starts.append(dict(arm=arm, **replay(args.binary.resolve(), deployment, rows, index // 2,
                                           require_target_only=arm == "candidate" or not args.control_may_draft)))
    args.output.write_text(json.dumps(starts) + "\n")
