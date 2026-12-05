"""Cooperative ABI 1 session driver. The plan's adapter owns its execution graph."""
from copy import deepcopy
import json
import os
from time import perf_counter_ns
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# ABI 1 extensions may import a bundled plugin by its original Python name.
sys.path.append(str(Path(__file__).resolve().parents[1] / "compat/plugin-paths"))
from runtime.activation import activate
from runtime.extension import SessionBusy, PlanInputMismatch, load_module


from runtime.forward import ModelOutputError, SingleForward, forward_result


def batch_row(row, *, step=False):
    if isinstance(row, dict):
        if "error" in row and "ok" not in row:
            return row
        if "error" not in row and "ok" in row and (not step or isinstance(row["ok"], dict)):
            return row
    return {"error": "model returned an invalid batch result row", "error_kind": "model_output_error"}


def encode_reply(op, request, reply, release, pool_report=None):
    def encode(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    try:
        return encode(reply)
    except (TypeError, ValueError, RecursionError) as exc:
        reason = f"worker result cannot be encoded as JSON: {exc}"

    if op == "tick":
        release(request["id"])
    if op not in ("batch", "tick_batch") or "ok" not in reply:
        return encode({"error": reason, "error_kind": "model_output_error"})

    # Valid batches take one encoding pass. Inspect individual rows only on failure.
    for index, row in enumerate(reply["ok"]):
        try:
            encode(row)
        except (TypeError, ValueError, RecursionError) as exc:
            ident = row["id"]
            if op == "tick_batch":
                release(ident)
            reply["ok"][index] = {"id": ident, "error_kind": "model_output_error",
                                  "error": f"worker result cannot be encoded as JSON: {exc}"}

    if pool_report is not None:
        report = pool_report()
        reply["batch_report"] = report
        for row in reply["ok"]:
            if "ok" in row:
                row["ok"].setdefault("telemetry", {}).update(report)
    return encode(reply)


class ActiveSession:
    def __init__(self, task, state, sequence=0, boundary=None):
        self.state = state
        self.task = task
        self.sequence = sequence
        self.boundary = boundary

    def release(self):
        state, self.state = self.state, None
        close = getattr(state, "close", None)
        if callable(close):
            close()

    def append(self, chunk):
        if self.boundary is None or chunk["sequence"] != self.sequence:
            raise ValueError(f"expected input sequence {self.sequence} at an input boundary")
        self.state.append(chunk)
        self.sequence += 1
        self.boundary = None

    def step(self, backend, budget_ms=None):
        if self.boundary is not None:
            return dict(phase="input_wait", input_boundary=self.boundary)
        limited = getattr(backend, "step_with_budget", None) if budget_ms is not None else None
        result = limited(self.state, budget_ms) if callable(limited) else backend.step(self.state)
        self.boundary = result.get("input_boundary")
        return result


def serve(load, *, output=None, checkpoint_factory=None, prepare_runner=None):
    from runtime import cooperation
    cooperation.attach()
    measure_steps = os.environ.get("MUXRT_MEASURE_WORKER_STEPS") == "1"
    sessions = {}
    backend = None
    fixed_pool = None
    device_receipt = None
    plugin_warmups = {}
    loaded_plan = None
    checkpoint = None
    read_pools = None
    resident_demand = None
    next_work = None

    def release(ident):
        session = sessions.pop(ident, None)
        if session is not None:
            session.release()

    def open_session(job):
        ident = job["id"]
        if ident in sessions:
            raise ValueError("duplicate session")
        sessions[ident] = ActiveSession(job["task"], backend.open(job["task"], job["input"]))
        return ident

    def report_session(ident, result, *, restored=False):
        bound = getattr(checkpoint, "staging_bound", None)
        if bound is None and next_work is None:
            return
        session = sessions[ident]
        updates = {}
        if bound is not None:
            try:
                size = bound(ident, session)
            except Exception:
                size = None
            if type(size) is int and 0 <= size < 1 << 64:
                updates["checkpoint_staging_bytes"] = size

        report = result if restored else result.get("telemetry")
        if report is not None and not isinstance(report, dict):
            return
        if next_work is not None and session.boundary is None and "next_work_mib" not in (report or {}):
            # Optional estimates must not invalidate a completed step or restore.
            try:
                work = next_work(session.state)
            except Exception:
                work = None
            if isinstance(work, dict) and all(
                type(k) is str and type(v) is int and 0 <= v < 1 << 64 for k, v in work.items()
            ):
                updates["next_work_mib"] = work
        if updates:
            if report is None:
                result["telemetry"] = updates
            else:
                report.update(updates)

    def pool_report():
        return {"resident_pool_bytes": read_pools()}

    def respond(line):
        nonlocal fixed_pool, device_receipt, plugin_warmups, loaded_plan, backend, checkpoint, read_pools, resident_demand, next_work
        req = None
        op = None
        try:
            req = json.loads(line)
            op = req["op"]
            if op == "open_tick":
                # The host already granted the first turn. Only open may decline the route.
                op = "open"
                ident = open_session(req["request"])
                op = "tick"
                req["id"] = ident
            elif op == "input_tick":
                # A rejected append keeps its boundary. Once accepted, a tick error is terminal.
                op = "input"
                sessions[req["id"]].append(req["chunk"])
                op = "tick"
            started = perf_counter_ns() if measure_steps and op in ("tick", "infer", "batch", "tick_batch") else None
            result = None
            if op == "hello":
                result = {"abi": 1, "open_tick": True, "step_budget": True, "bounded_snapshot_staging": checkpoint_factory is not None}
            elif op == "prepare_fixed_pool":
                from plugins.devices.cuda.fixed_pool import FixedPool
                fixed_pool = FixedPool(req["domain"], req["peak_mib"], req["outside_pool_mib"])
                result = {"prepared": True}
            elif op == "fixed_ready":
                verify = getattr(backend, "fixed_warmup", None)
                if fixed_pool is not None and not (verify or loaded_plan.get("memory_profile") or loaded_plan.get("warmup") is not None):
                    raise ValueError("fixed CUDA plan needs boundary inputs in memory_profile, warmup, or a model fixed_warmup hook")
                boundary = verify(deepcopy(loaded_plan)) if verify else None
                result = fixed_pool.receipt() if fixed_pool is not None else device_receipt
                if result is None:
                    report = getattr(backend, "fixed_memory_receipt", None)
                    if report is None:
                        raise ValueError("backend does not confirm a fixed device allocation")
                    result = report()
                if boundary is not None:
                    result["boundary"] = boundary
            elif op == "profile_memory":
                from plugins.devices.cuda.profile_memory import snapshot
                result = snapshot(req["domain"], req["reset"])
                if not req["reset"] and read_pools:
                    result["resident_pool"] = read_pools().get(req["domain"])
            elif op == "load":
                if sessions:
                    raise ValueError("cannot replace a runner with open sessions")
                plan = req["plan"]
                backend, checkpoint, result, device_receipt, plugin_warmups = activate(plan, load, prepare_runner, checkpoint_factory)
                loaded_plan = plan
                next_work = getattr(backend, "next_work_mib", None)
                read_pools = getattr(backend, "resident_pool_bytes", None)
                resident_demand = getattr(backend, "resident_demand", None)
            elif op == "trim_memory":
                result = backend.trim_memory(req["domain"], req["mib"], keep_page_quota=req.get("keep_page_quota", False))
            elif op == "renew_resident":
                accepted = backend.renew_resident(req["domain"], req["object"], req["mib"])
                result = {"object": req["object"], "granted_mib": 0 if accepted is False else req["mib"]}
            elif op == "revoke_pool":
                result = {"revoked_mib": backend.revoke_pool(req["domain"], req["mib"])}
            elif op == "grow_cache":
                backend.grow_cache(req["domain"], req["mib"])
                result = {"granted_mib": req["mib"]}
            elif op == "warmup_plugin":
                result = plugin_warmups[req["plugin"]](req["config"])
            elif op == "warmup":
                result = backend.warmup(req["config"])
            elif op == "infer":
                if type(backend) is not SingleForward:
                    raise ValueError("activated runner requires open and tick")
                job = req["request"]
                if job["id"] in sessions:
                    raise ValueError("duplicate session")
                result = forward_result(backend.predict(job["task"], job["input"]))
            elif op == "open":
                open_session(req["request"])
            elif op == "input":
                sessions[req["id"]].append(req["chunk"])
            elif op == "tick":
                ident = req["id"]
                try:
                    result = sessions[ident].step(backend, req.get("budget_ms"))
                    if result.get("output") is not None:
                        release(ident)
                    else:
                        report_session(ident, result)
                except Exception:
                    release(ident)
                    raise
            elif op == "batch":
                jobs = req["requests"]
                rows = backend.predict_batch(jobs[0]["task"], [job["input"] for job in jobs])
                result = []
                for job, row in zip(jobs, rows, strict=True):
                    row = batch_row(row)
                    if "error" in row:
                        result.append(dict(row, id=job["id"]))
                    else:
                        try:
                            item = {"ok": forward_result(row["ok"])}
                        except ModelOutputError as exc:
                            item = {"error": str(exc), "error_kind": "model_output_error"}
                        result.append(dict(item, id=job["id"]))
            elif op == "tick_batch":
                ids = req["ids"]
                states = [sessions[i] for i in ids]
                if any(s.boundary is not None for s in states):
                    raise ValueError("batched session is waiting for input")
                rows = backend.step_batch([s.state for s in states])
                result = []
                for ident, state, row in zip(ids, states, rows, strict=True):
                    row = batch_row(row, step=True)
                    if "error" in row or row["ok"].get("output") is not None:
                        release(ident)
                    else:
                        state.boundary = row["ok"].get("input_boundary")
                        report_session(ident, row["ok"])
                    result.append(dict(row, id=ident))
            elif op in ("export", "restore"):
                if checkpoint is None:
                    raise ValueError("model has no checkpoint codec")
                ident = req["id"]
                options = {}
                if "expected_boundary" in req:
                    if not getattr(checkpoint, "verified_input_snapshot", False):
                        raise ValueError("checkpoint codec cannot verify committed input")
                    options["expected_boundary"] = req["expected_boundary"]
                if op == "export":
                    result = checkpoint.export(ident, sessions[ident], req["directory"], req.get("staging_bytes"), **options)
                else:
                    if ident in sessions:
                        raise ValueError("duplicate session")
                    task, state, sequence, boundary, result = checkpoint.restore(ident, req["directory"], req.get("staging_bytes"), **options)
                    sessions[ident] = ActiveSession(task, state, sequence, boundary)
                    if isinstance(result, dict):
                        report_session(ident, result, restored=True)
            elif op == "cancel":
                release(req["id"])
            elif op == "unload":
                for ident in list(sessions):
                    release(ident)
                backend = None
            else:
                raise ValueError(f"unknown worker operation {op}")
            if started is not None:
                elapsed_us = (perf_counter_ns() - started) / 1000
                # A batch has one elapsed interval, shared by all successful rows.
                rows = [result] if op in ("infer", "tick") else [row["ok"] for row in result if "ok" in row]
                field = "worker_step_us" if op in ("infer", "tick") else "worker_batch_us"
                for row in rows:
                    if row.get("telemetry") is None:
                        row["telemetry"] = {}
                    if isinstance(row["telemetry"], dict):
                        row["telemetry"][field] = elapsed_us
            if op in ("load", "warmup", "restore", "cancel", "revoke_pool", "grow_cache",
                      "trim_memory", "renew_resident") and read_pools is not None:
                result = dict(result or {}, resident_pool_bytes=read_pools())
            elif op in ("tick", "infer", "batch", "tick_batch") and (read_pools or resident_demand):
                feedback = dict(resident_demand() or {}) if resident_demand else {}
                if read_pools:
                    feedback["resident_pool_bytes"] = read_pools()
                rows = [result] if op in ("infer", "tick") else [row["ok"] for row in result if "ok" in row]
                for row in rows:
                    row.setdefault("telemetry", {}).update(feedback)
            reply = {"ok": result}
            if op == "load":
                if type(backend) is SingleForward:
                    reply["stateless_infer"] = True
                if getattr(backend, "input_tick", False) is True:
                    reply["input_tick"] = True
            if op in ("batch", "tick_batch") and read_pools:
                reply["batch_report"] = {"resident_pool_bytes": feedback["resident_pool_bytes"]}
            wire = encode_reply(op, req, reply, release, pool_report if read_pools else None)
        except Exception as exc:
            if op == "tick" and req["op"] in ("open_tick", "input_tick"):
                release(req["id"])
            reply = {"error": str(exc)}
            if op == "input" and req["op"] == "input_tick":
                reply["error_kind"] = "input_rejected"
            elif isinstance(exc, ModelOutputError):
                reply["error_kind"] = "model_output_error"
            elif op == "open" and isinstance(exc, PlanInputMismatch):
                reply["error_kind"] = "plan_input_mismatch"
            elif isinstance(exc, SessionBusy) and (op == "open" or (op == "restore" and req["id"] not in sessions)):
                owner = exc.owner or next(iter(sessions), None)
                if owner is not None:
                    reply.update(error_kind="session_busy", owner=owner)
            if fixed_pool is not None:
                reply.update(fixed_pool.oom(exc))
            wire = json.dumps(reply, ensure_ascii=False)
        return op, wire

    for line in sys.stdin:
        op, wire = respond(line)
        print(wire, file=output, flush=True)
        del line, wire
        if op == "unload":
            break


if __name__ == "__main__":
    serve(load_module(sys.argv[1]).load)
