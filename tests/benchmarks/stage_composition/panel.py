"""Replay a frozen MuxRT winner through the public service with its original output budget."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns, sleep

from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import call
from tests.runtime.package_checkpoints import measured_service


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


def validate_output_tokens(tokens, limit, stops):
    if len(tokens) > limit:
        raise ValueError(f"worker returned {len(tokens)} tokens for a limit of {limit}")
    for index, token in enumerate(tokens[:-1]):
        if token in stops:
            raise ValueError(f"worker continued beyond explicit stop ID {token} at output index {index}")
    if stops and len(tokens) < limit and (not tokens or tokens[-1] not in stops):
        raise ValueError("worker ended before the token limit without a requested stop ID")


def worker_receipt(instance):
    report = instance["load_report"]
    pid = instance["host_cpu"]["pid"]
    receipt = dict(pid=pid, cpu_affinity=sorted(os.sched_getaffinity(pid)), stage_bindings=report.get("stage_bindings", {}),
                   fixed_mib=report.get("fixed_memory", {}).get("reserved_mib"),
                   plugin_warmups=report.get("plugin_warmups", {}))
    if "plugin_warmup_cases" in report:
        receipt["plugin_warmup_cases"] = report["plugin_warmup_cases"]
    return receipt


def require_activation(expected, selected, worker):
    """A rate record may belong to a different compatible release on the same device."""
    for key in ("model", "revision", "profile", "compute"):
        if expected[key] != selected[key]:
            raise ValueError(f"historical {key} differs: {expected[key]} vs {selected[key]}")
    previous = expected["worker"]
    for key in ("fixed_mib", "stage_bindings", "cpu_affinity"):
        if key == "cpu_affinity" and key not in previous:
            continue  # Older receipts omit affinity. --worker-cpus still verifies this run.
        if previous[key] != worker[key]:
            raise ValueError(f"historical worker {key} differs: {previous[key]} vs {worker[key]}")


def start_ready(sock, plan):
    """Request fixed admission before sending a workload that can otherwise queue."""
    start = call(sock, {"start_model": plan})
    assert "error" not in start, start
    deadline = monotonic() + 240
    while True:
        instance = call(sock, {"instances": True})["instances"][plan]
        if instance["state"] == "ready":
            return instance
        admission = instance.get("lifecycle", {}).get("prewarm", {}).get("status")
        if (
            admission in ("skipped_capacity", "incompatible")
            or instance["recovery"]
            or monotonic() >= deadline
        ):
            raise RuntimeError(instance)
        sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deployment", "reference", "binary", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--record-token-differences", action="store_true",
                        help="Record differing sequences when comparing distinct proposal profiles")
    parser.add_argument("--match-activation", type=Path, help="require the release, device and bindings of a prior receipt before warmup requests")
    parser.add_argument("--receipt", type=Path, help="save the verified deployment and worker identity alongside the trace")
    parser.add_argument("--record-service-times", action="store_true",
                        help="save service admission and actor intervals already returned with each result")
    parser.add_argument("--trace-worker-steps", action="store_true",
                        help="trace each dispatch and its worker-side step interval for diagnosis")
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
    env = dict(os.environ)
    if args.trace_worker_steps:
        env["MUXRT_MEASURE_WORKER_STEPS"] = "1"
    with (
        TemporaryDirectory() as directory,
        measured_service(
            Path(directory), config, env, binary=args.binary.resolve()
        ) as (sock, controller_digest),
    ):
        plans = call(sock, {"instances": True})["instances"]
        (plan,) = plans
        start_requested = monotonic()
        instance = start_ready(sock, plan)
        if args.receipt or args.match_activation:
            ready_ms = (monotonic() - start_requested) * 1000
            started = worker_receipt(instance)
            if args.match_activation:
                selected = call(sock, {"models": True})["plans"][plan]
                require_activation(json.loads(args.match_activation.read_bytes()), selected, started)

        task = "rsi-generate" if args.mtp else "spec-generate"
        stops = set(args.stop_id)

        def run(row, i):
            ids = row["input_ids"]
            data = generation_input(task, ids, args.tokens, args.stop_id)
            if "decode_elapsed_s" in row:
                data["measure_decode"] = True
            begin = perf_counter_ns()
            job = dict(id=f"panel-{i}", model=model, task=task, input=data)
            if args.trace_worker_steps:
                job["trace"] = True
            response = call(sock, job)
            end = perf_counter_ns()
            assert "ok" in response, response
            result = response["ok"]
            tokens = generated_tokens(task, result)
            validate_output_tokens(tokens, args.tokens, stops)
            measured = dict(
                id=row["id"],
                repeat=row["repeat"],
                input_ids=ids,
                token_ids=tokens,
                elapsed_s=(end - begin) / 1e9,
                decode_tokens=len(tokens) - 1,
            )
            if args.trace_worker_steps:
                steps = []
                for event in response["trace"]:
                    resources = event.get("resources") or {}
                    step = dict(phase=event["phase"], dispatch_ms=event["ms"],
                                worker_us=resources.get("worker_step_us"))
                    if "dispatch_us" in event and "finish_us" in event:
                        step.update(dispatch_us=event["dispatch_us"], finish_us=event["finish_us"])
                    for key in ("worker_open_us", "worker_append_us"):
                        if key in resources:
                            step[key] = resources[key]
                    steps.append(step)
                if not any(step["worker_us"] is not None for step in steps):
                    raise ValueError("the selected worker did not report step timing")
                measured["worker_steps"] = steps
            if args.record_service_times:
                measured["service_ms"] = {key: response[key] for key in
                                          ("elapsed_ms", "first_dispatch_ms", "work_ms")}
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

        if args.receipt:
            current = call(sock, {"instances": True})["instances"][plan]
            if worker_receipt(current) != started:
                raise ValueError("worker identity or grant changed during the panel")
            selected = call(sock, {"models": True})["plans"][plan]
            if selected.get("stage_bindings", {}) != started["stage_bindings"]:
                raise ValueError("live worker bindings differ from the resolved plan")
            if started["fixed_mib"] is not None:
                owners = call(sock, {"resources": True})["owners"]
                grants = [r["reserved_mib"] for r in owners if r["plan"] == plan and r["kind"] == "resident"]
                if grants != [started["fixed_mib"]]:
                    raise ValueError("live worker grant differs from the scheduler reservation")
            receipt = dict(plan=plan, model=model, revision=selected["revision"], profile=selected["profile"],
                           compute=selected["compute"], requests=len(reference), worker=started, manual_start_to_ready_ms=ready_ms,
                           request_policy=dict(task=task, max_output_tokens=args.tokens, explicit_stop_ids=args.stop_id),
                           trace_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                           scheduler_policy=env.get("MUXRT_POLICY", env.get("EDGE_POLICY", "interactive")),
                           controller_sha256=controller_digest)
            if args.trace_worker_steps:
                receipt["request_policy"]["trace_worker_steps"] = True

        stop = call(sock, {"stop_model": plan})
        if "error" in stop:
            raise RuntimeError(stop)
        wait_for_state(sock, plan, lambda row: row["state"] == "unloaded")
        if args.receipt:
            with args.receipt.open("x") as stream:
                json.dump(receipt, stream, indent=2)
                stream.write("\n")


if __name__ == "__main__":
    main()
