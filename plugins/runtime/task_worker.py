"""Cooperative ABI 1 session driver. The plan's adapter owns its execution graph."""
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.extension import SessionBusy, PlanInputMismatch, load_module


def forward_result(output):
    if output is None:
        raise ValueError("predict must return a JSON result")
    return {"phase": "forward", "work": {"unit": "calls", "count": 1}, "output": output}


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


def serve(load, *, output=None, checkpoint_factory=None):
    sessions = {}
    backend = None
    checkpoint = None
    read_pools = None
    resident_demand = None

    def release(ident):
        session = sessions.pop(ident, None)
        if session is not None:
            session.release()

    for line in sys.stdin:
        op = None
        try:
            req = json.loads(line)
            op = req["op"]
            result = None
            if op == "hello":
                result = {"abi": 1, "step_budget": True, "bounded_snapshot_staging": checkpoint_factory is not None}
            elif op == "load":
                backend = load(req["plan"])
                read_pools = getattr(backend, "resident_pool_bytes", None)
                resident_demand = getattr(backend, "resident_demand", None)
                result = getattr(backend, "load_report", None)
                if checkpoint_factory is not None:
                    checkpoint = checkpoint_factory(req["plan"], backend)
                    if isinstance(result, dict):
                        result = {k:v for k,v in result.items() if k not in ("snapshot_protocol","snapshot_group","host_checkpoint")}
                    if checkpoint is not None:
                        result = dict(result or {}, snapshot_group=checkpoint.group, snapshot_protocol=checkpoint.protocol, host_checkpoint="directory-v1")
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
            elif op == "warmup":
                result = backend.warmup(req["config"])
            elif op == "open":
                job = req["request"]
                if job["id"] in sessions:
                    raise ValueError("duplicate session")
                sessions[job["id"]] = ActiveSession(job["task"], backend.open(job["task"], job["input"]))
            elif op == "input":
                sessions[req["id"]].append(req["chunk"])
            elif op == "tick":
                ident = req["id"]
                try:
                    result = sessions[ident].step(backend, req.get("budget_ms"))
                    if result.get("output") is not None:
                        release(ident)
                except Exception:
                    release(ident)
                    raise
            elif op == "batch":
                jobs = req["requests"]
                rows = backend.predict_batch(jobs[0]["task"], [job["input"] for job in jobs])
                result = []
                for job, row in zip(jobs, rows, strict=True):
                    if "error" in row:
                        result.append({"id": job["id"], "error": row["error"]})
                    else:
                        result.append({"id": job["id"], "ok": forward_result(row["ok"])})
            elif op == "tick_batch":
                ids = req["ids"]
                states = [sessions[i] for i in ids]
                if any(s.boundary is not None for s in states):
                    raise ValueError("batched session is waiting for input")
                rows = backend.step_batch([s.state for s in states])
                result = []
                for ident, state, row in zip(ids, states, rows, strict=True):
                    if "error" in row or row["ok"].get("output") is not None:
                        release(ident)
                    else:
                        state.boundary = row["ok"].get("input_boundary")
                    result.append(dict(row, id=ident))
            elif op in ("export", "restore"):
                if checkpoint is None:
                    raise ValueError("model has no checkpoint codec")
                ident = req["id"]
                if op == "export":
                    result = checkpoint.export(ident, sessions[ident], req["directory"], req.get("staging_bytes"))
                else:
                    if ident in sessions:
                        raise ValueError("duplicate session")
                    task, state, sequence, boundary, result = checkpoint.restore(ident, req["directory"], req.get("staging_bytes"))
                    sessions[ident] = ActiveSession(task, state, sequence, boundary)
                    del state  # The session owns the restored payload between commands.
            elif op == "cancel":
                release(req["id"])
            elif op == "unload":
                for ident in list(sessions):
                    release(ident)
                backend = None
            else:
                raise ValueError(f"unknown worker operation {op}")
            if op in ("load", "warmup", "restore", "cancel", "revoke_pool", "grow_cache",
                      "trim_memory", "renew_resident") and read_pools is not None:
                result = dict(result or {}, resident_pool_bytes=read_pools())
            elif op in ("tick", "batch", "tick_batch") and (read_pools or resident_demand):
                feedback = dict(resident_demand() or {}) if resident_demand else {}
                if read_pools:
                    feedback["resident_pool_bytes"] = read_pools()
                rows = [result] if op == "tick" else [row["ok"] for row in result if "ok" in row]
                for row in rows:
                    row.setdefault("telemetry", {}).update(feedback)
            reply = {"ok": result}
            if op in ("batch", "tick_batch") and read_pools:
                reply["batch_report"] = {"resident_pool_bytes": feedback["resident_pool_bytes"]}
        except Exception as exc:
            reply = {"error": str(exc)}
            if op == "open" and isinstance(exc, PlanInputMismatch):
                reply["error_kind"] = "plan_input_mismatch"
            elif isinstance(exc, SessionBusy) and (op == "open" or (op == "restore" and req["id"] not in sessions)):
                owner = exc.owner or next(iter(sessions), None)
                if owner is not None:
                    reply.update(error_kind="session_busy", owner=owner)
        print(json.dumps(reply, ensure_ascii=False, allow_nan=False), file=output, flush=True)
        if op == "unload":
            break


if __name__ == "__main__":
    serve(load_module(sys.argv[1]).load)
