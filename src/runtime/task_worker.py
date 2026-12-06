"""Cooperative ABI 1 session driver. The plan's adapter owns its execution graph."""
import json
import os
import time
from time import perf_counter_ns
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# ABI 1 extensions may import a bundled plugin by its original Python name.
sys.path.append(str(Path(__file__).resolve().parents[1] / "compat/plugin-paths"))
from runtime.activation import activate
from runtime.worker_memory import bind_worker_memory
from runtime.extension import SessionBusy, PlanInputMismatch, load_module


from runtime.forward import ModelOutputError, SingleForward, forward_result
from runtime.worker_frames import encode_frame, encode_reply


def monotonic_domain():
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return f"{boot}/{os.readlink('/proc/self/ns/time')}"
    except OSError:
        return None


def batch_row(row, *, step=False):
    if isinstance(row, dict):
        if "error" in row and "ok" not in row:
            return row
        if "error" not in row and "ok" in row and (not step or isinstance(row["ok"], dict)):
            return row
    return {"error": "model returned an invalid batch result row", "error_kind": "model_output_error"}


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
    active = None
    fixed_pool = None
    memory_provider = bind_worker_memory()

    def release(ident):
        session = sessions.pop(ident, None)
        if session is not None:
            session.release()

    def open_session(job):
        ident = job["id"]
        if ident in sessions:
            raise ValueError("duplicate session")
        sessions[ident] = ActiveSession(job["task"], active.runner.open(job["task"], job["input"]))
        return ident

    def report_session(ident, result, *, restored=False):
        bound = getattr(active.checkpoint, "staging_bound", None)
        if bound is None and active.next_work is None:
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
        if active.next_work is not None and session.boundary is None and "next_work_mib" not in (report or {}):
            # Optional estimates must not invalidate a completed step or restore.
            try:
                work = active.next_work(session.state)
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
        return {"resident_pool_bytes": active.read_pools()}

    def respond(line):
        nonlocal fixed_pool, active
        req = None
        op = None
        try:
            req = json.loads(line)
            op = req["op"]
            setup_start = perf_counter_ns() if measure_steps and op in ("open_tick", "input_tick") else None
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
                clock = monotonic_domain()
                if clock is not None:
                    result["monotonic_clock"] = clock
                    result["tick_deadline"] = True
            elif op == "prepare_fixed_pool":
                domain = req["domain"]
                fixed_pool = memory_provider(domain).prepare_fixed_pool(
                    domain, req["peak_mib"], req["outside_pool_mib"])
                result = {"prepared": True}
            elif op == "fixed_ready":
                result = active.fixed_ready(fixed_pool)
            elif op == "profile_memory":
                domain = req["domain"]
                result = memory_provider(domain).profile_memory(domain, req["reset"])
                if not req["reset"] and active is not None and active.read_pools:
                    result["resident_pool"] = active.read_pools().get(req["domain"])
            elif op == "load":
                if sessions:
                    raise ValueError("cannot replace a runner with open sessions")
                plan = req["plan"]
                candidate, reply = activate(plan, load, prepare_runner, checkpoint_factory)
                wire = encode_frame(reply)
                active = candidate
                return op, wire
            elif op == "trim_memory":
                result = active.runner.trim_memory(req["domain"], req["mib"], keep_page_quota=req.get("keep_page_quota", False))
            elif op == "renew_resident":
                accepted = active.runner.renew_resident(req["domain"], req["object"], req["mib"])
                result = {"object": req["object"], "granted_mib": 0 if accepted is False else req["mib"]}
            elif op == "revoke_pool":
                result = {"revoked_mib": active.runner.revoke_pool(req["domain"], req["mib"])}
            elif op == "grow_cache":
                active.runner.grow_cache(req["domain"], req["mib"])
                result = {"granted_mib": req["mib"]}
            elif op == "warmup_plugin":
                result = active.warmups[req["plugin"]](req["config"])
            elif op == "warmup":
                result = active.runner.warmup(req["config"])
            elif op == "infer":
                if type(active.runner) is not SingleForward:
                    raise ValueError("activated runner requires open and tick")
                job = req["request"]
                if job["id"] in sessions:
                    raise ValueError("duplicate session")
                result = forward_result(active.runner.predict(job["task"], job["input"]))
            elif op == "open":
                open_session(req["request"])
            elif op == "input":
                sessions[req["id"]].append(req["chunk"])
            elif op == "tick":
                ident = req["id"]
                try:
                    budget = req.get("budget_ms")
                    cutoff = req.get("deadline_monotonic_ns")
                    if cutoff is not None:
                        budget = min(budget, max(0, cutoff - time.clock_gettime_ns(time.CLOCK_MONOTONIC)) / 1_000_000)
                    result = sessions[ident].step(active.runner, budget)
                    if result.get("output") is not None:
                        release(ident)
                    else:
                        report_session(ident, result)
                except Exception:
                    release(ident)
                    raise
            elif op == "batch":
                jobs = req["requests"]
                rows = active.runner.predict_batch(jobs[0]["task"], [job["input"] for job in jobs])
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
                rows = active.runner.step_batch([s.state for s in states])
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
                if active is None or active.checkpoint is None:
                    raise ValueError("model has no checkpoint codec")
                ident = req["id"]
                options = {}
                if "expected_boundary" in req:
                    if not getattr(active.checkpoint, "verified_input_snapshot", False):
                        raise ValueError("checkpoint codec cannot verify committed input")
                    options["expected_boundary"] = req["expected_boundary"]
                if op == "export":
                    result = active.checkpoint.export(ident, sessions[ident], req["directory"], req.get("staging_bytes"), **options)
                else:
                    if ident in sessions:
                        raise ValueError("duplicate session")
                    task, state, sequence, boundary, result = active.checkpoint.restore(ident, req["directory"], req.get("staging_bytes"), **options)
                    sessions[ident] = ActiveSession(task, state, sequence, boundary)
                    if isinstance(result, dict):
                        report_session(ident, result, restored=True)
            elif op == "cancel":
                release(req["id"])
            elif op == "unload":
                for ident in list(sessions):
                    release(ident)
                active = None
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
                        if setup_start is not None:
                            setup_field = "worker_open_us" if req["op"] == "open_tick" else "worker_append_us"
                            row["telemetry"][setup_field] = (started - setup_start) / 1000
            if op in ("warmup", "restore", "cancel", "revoke_pool", "grow_cache",
                      "trim_memory", "renew_resident") and active is not None and active.read_pools is not None:
                result = dict(result or {}, resident_pool_bytes=active.read_pools())
            elif op in ("tick", "infer", "batch", "tick_batch") and (active.read_pools or active.resident_demand):
                feedback = dict(active.resident_demand() or {}) if active.resident_demand else {}
                if active.read_pools:
                    feedback["resident_pool_bytes"] = active.read_pools()
                rows = [result] if op in ("infer", "tick") else [row["ok"] for row in result if "ok" in row]
                for row in rows:
                    row.setdefault("telemetry", {}).update(feedback)
            reply = {"ok": result}
            if op in ("batch", "tick_batch") and active.read_pools:
                reply["batch_report"] = {"resident_pool_bytes": feedback["resident_pool_bytes"]}
            wire = encode_reply(op, req, reply, release, pool_report if active is not None and active.read_pools else None,
                                encoder=active.result_encoder if active is not None else encode_frame)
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
            wire = json.dumps(reply, ensure_ascii=False).encode("utf-8", "replace").decode()
        return op, wire

    target = output if output is not None else sys.stdout
    for line in sys.stdin:
        op, wire = respond(line)
        target.write(wire + "\n")
        target.flush()
        del line, wire
        if op == "unload":
            break


if __name__ == "__main__":
    serve(load_module(sys.argv[1]).load)
