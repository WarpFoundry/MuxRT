"""Cooperative ABI 1 session driver. The plan's adapter owns its execution graph."""
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.extension import load_module


def forward_result(output):
    if output is None:
        raise ValueError("predict must return a JSON result")
    return {"phase": "forward", "work": {"unit": "calls", "count": 1}, "output": output}


class ActiveSession:
    def __init__(self, state):
        self.state = state
        self.sequence = 0
        self.boundary = None

    def append(self, chunk):
        if self.boundary is None or chunk["sequence"] != self.sequence:
            raise ValueError(f"expected input sequence {self.sequence} at an input boundary")
        self.state.append(chunk)
        self.sequence += 1
        self.boundary = None

    def step(self, backend):
        if self.boundary is not None:
            return dict(phase="input_wait", input_boundary=self.boundary)
        result = backend.step(self.state)
        self.boundary = result.get("input_boundary")
        return result


def serve(load, *, output=None):
    sessions = {}
    backend = None

    def release(ident):
        session = sessions.pop(ident, None)
        if session is not None:
            session.state.close()

    for line in sys.stdin:
        op = None
        try:
            req = json.loads(line)
            op = req["op"]
            result = None
            if op == "hello":
                result = {"abi": 1}
            elif op == "load":
                backend = load(req["plan"])
                result = getattr(backend, "load_report", None)
            elif op == "warmup":
                result = backend.warmup(req["config"])
            elif op == "open":
                job = req["request"]
                if job["id"] in sessions:
                    raise ValueError("duplicate session")
                sessions[job["id"]] = ActiveSession(backend.open(job["task"], job["input"]))
            elif op == "input":
                sessions[req["id"]].append(req["chunk"])
            elif op == "tick":
                ident = req["id"]
                try:
                    result = sessions[ident].step(backend)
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
            elif op == "cancel":
                release(req["id"])
            elif op == "unload":
                for ident in list(sessions):
                    release(ident)
                backend = None
            else:
                raise ValueError(f"unknown worker operation {op}")
            reply = {"ok": result}
        except Exception as exc:
            reply = {"error": str(exc)}
        print(json.dumps(reply, ensure_ascii=False, allow_nan=False), file=output, flush=True)
        if op == "unload":
            break


if __name__ == "__main__":
    serve(load_module(sys.argv[1]).load)
