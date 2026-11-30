"""Protocol fixture with a numeric state and a nested, independently sized sidecar."""

import json
from pathlib import Path
import sys

states = {}
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    result = None
    if op == "hello":
        result = {"abi": 1, "bounded_snapshot_staging": True}
    elif op == "load":
        config = Path(req["plan"]["options"]["sidecar_length"])
        result = {"snapshot_group": "counter", "snapshot_protocol": "files"}
    elif op == "open":
        states[req["request"]["id"]] = req["request"]["input"]
    elif op == "tick":
        ident = req["id"]
        result = {"phase": "count", "input_boundary": {"update": states[ident]}}
    elif op == "input":
        states[req["id"]] += req["chunk"]["data"]
    elif op == "export":
        folder = Path(req["directory"])
        (folder / "value").write_bytes(bytes([states[req["id"]]]))
        (folder / "nested").mkdir()
        with (folder / "nested" / "history").open("wb") as f:
            f.truncate(int(config.read_text()))
        result = {"bytes": 1}  # Older exporters can omit sidecar bytes from receipts.
    elif op == "restore":
        with config.with_suffix(".imports").open("a") as attempts:
            attempts.write(req["id"] + "\n")
        states[req["id"]] = (Path(req["directory"]) / "value").read_bytes()[0]
    elif op == "cancel":
        del states[req["id"]]
    elif op != "unload":
        raise ValueError(op)
    print(json.dumps({"ok": result}), flush=True)
    if op == "unload":
        break
