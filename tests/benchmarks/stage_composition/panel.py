"""Replay a frozen MuxRT winner through the public service with its original output budget."""

import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns, sleep

from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import call
from tests.runtime.package_checkpoints import serve


def generation_input(task, ids, limit, stops):
    if task == "rsi-generate":
        data = dict(input_ids=ids, output_tokens=limit)
    else:
        data = dict(input_ids=ids[0], max_new_tokens=limit, temperature=0)
    if stops:
        data["stop_ids"] = stops
    return data


def generated_tokens(task, output):
    return output["token_ids"][0] if task == "rsi-generate" else output["token_ids"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deployment", "reference", "binary", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--record-token-differences", action="store_true",
                        help="Record differing sequences when comparing distinct proposal profiles")
    parser.add_argument("--record-slices", action="store_true",
                        help="keep the package-reported verification rounds and duration per dispatch")
    parser.add_argument("--stop-id", type=int, action="append", default=[])
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--worker-cpus", type=int, nargs="+")
    args = parser.parse_args()
    config = json.loads(args.deployment.read_text())
    if args.worker_cpus:
        config["models"][0]["worker_cpus"] = args.worker_cpus
    package = Path(config["models"][0]["path"])
    model = json.loads((package / "muxrt_model.json").read_text())["model"]
    with gzip.open(args.reference, "rt") as stream:
        reference = [json.loads(line) for line in stream]
    with (
        TemporaryDirectory() as directory,
        serve(
            Path(directory), config, dict(os.environ), binary=args.binary.resolve()
        ) as sock,
    ):
        plans = call(sock, {"instances": True})["instances"]
        (plan,) = plans
        start = call(sock, {"start_model": plan})
        assert "error" not in start, start
        deadline = monotonic() + 240
        while True:
            instance = call(sock, {"instances": True})["instances"][plan]
            if instance["state"] == "ready":
                break
            admission = instance.get("lifecycle", {}).get("prewarm", {}).get("status")
            if (
                admission in ("skipped_capacity", "incompatible")
                or instance["recovery"]
                or monotonic() >= deadline
            ):
                raise RuntimeError(instance)
            sleep(0.1)

        def run(row, i):
            ids = row["input_ids"]
            task = "rsi-generate" if args.mtp else "spec-generate"
            data = generation_input(task, ids, args.tokens, args.stop_id)
            if "decode_elapsed_s" in row:
                data["measure_decode"] = True
            begin = perf_counter_ns()
            response = call(
                sock, dict(id=f"panel-{i}", model=model, task=task, input=data)
            )
            end = perf_counter_ns()
            assert "ok" in response, response
            result = response["ok"]
            tokens = generated_tokens(task, result)
            measured = dict(
                id=row["id"],
                repeat=row["repeat"],
                input_ids=ids,
                token_ids=tokens,
                elapsed_s=(end - begin) / 1e9,
                decode_tokens=len(tokens) - 1,
            )
            if args.record_slices:
                measured["slice_rounds"] = result.get("slice_rounds", [])
                measured["slice_ms"] = result.get("slice_ms", [])
                for counter in ("verification_steps", "accepted_tokens", "proposed_tokens"):
                    if counter in result:
                        measured[counter] = result[counter]
            if "decode_elapsed_s" in row:
                first = result["decode_started_ns"]
                assert begin <= first <= end
                measured["decode_elapsed_s"] = (end - first) / 1e9 if len(tokens) > 1 else 0
            return measured

        for i, row in enumerate(reference[: args.warmup]):
            run(row, -1 - i)
        if args.worker_cpus:
            instance = call(sock, {"instances": True})["instances"][plan]
            actual = os.sched_getaffinity(instance["host_cpu"]["pid"])
            assert actual == set(args.worker_cpus), actual
        with gzip.open(args.output, "xt") as stream:
            for i, row in enumerate(reference):
                measured = run(row, i)
                expected, actual = row["token_ids"][0], measured["token_ids"]
                if expected != actual:
                    index = next((j for j, pair in enumerate(zip(expected, actual))
                                  if pair[0] != pair[1]), min(len(expected), len(actual)))
                    difference = dict(id=row["id"], repeat=row["repeat"], position=index,
                                      expected=expected[index:index + 1], actual=actual[index:index + 1])
                    if not args.record_token_differences:
                        raise AssertionError(difference)
                    measured["first_token_difference"] = difference
                stream.write(json.dumps(measured) + "\n")

        stop = call(sock, {"stop_model": plan})
        if "error" in stop:
            raise RuntimeError(stop)
        wait_for_state(sock, plan, lambda row: row["state"] == "unloaded")


if __name__ == "__main__":
    main()
