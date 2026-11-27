"""Cooperative ABI 1 session driver. The plan's adapter owns its execution graph."""
import importlib.util
import json
from pathlib import Path
import sys


def load_module(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def serve(load):
    sessions = {}
    backend = None

    def release(ident):
        session = sessions.pop(ident, None)
        if session is not None:
            session.close()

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
            elif op == "open":
                job = req["request"]
                if job["id"] in sessions:
                    raise ValueError("duplicate session")
                sessions[job["id"]] = backend.open(job["task"], job["input"])
            elif op == "input":
                sessions[req["id"]].append(req["chunk"])
            elif op == "tick":
                ident = req["id"]
                try:
                    result = backend.step(sessions[ident])
                    if result.get("output") is not None:
                        release(ident)
                except Exception:
                    release(ident)
                    raise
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
        print(json.dumps(reply, ensure_ascii=False, allow_nan=False), flush=True)
        if op == "unload":
            break


if __name__ == "__main__":
    serve(load_module(sys.argv[1]).load)
