"""A standalone CPU embedding plugin with an affine projection defined by a small JSON checkpoint."""

import json
import math
from pathlib import Path
import sys

sessions = {}
for line in sys.stdin:
    op = None
    try:
        request = json.loads(line)
        op = request["op"]
        result = None
        if op == "hello":
            result = {"abi": 1}
        elif op == "load":
            weights = json.loads(
                Path(request["plan"]["options"]["weights"]).read_text()
            )
        elif op == "open":
            r = request["request"]
            rows = r["input"]["vectors"]
            if (
                r["task"] != "embedding"
                or not rows
                or any(len(v) != len(weights[0]) for v in rows)
            ):
                raise ValueError("expected a batch of input vectors")
            if r["id"] in sessions:
                raise ValueError("duplicate session")
            sessions[r["id"]] = rows
        elif op == "tick":
            rows = sessions.pop(request["id"])
            output = []
            for v in rows:
                projection = [sum(w * x for w, x in zip(row, v)) for row in weights]
                norm = math.sqrt(sum(x * x for x in projection))
                output.append([x / norm if norm else 0 for x in projection])
            result = {
                "phase": "embedding",
                "tokens": len(rows),
                "output": {"vectors": output},
            }
        elif op == "cancel":
            sessions.pop(request["id"], None)
        elif op != "unload":
            raise ValueError("unknown operation")
        reply = {"ok": result}
    except (KeyError, TypeError, ValueError, OSError) as e:
        reply = {"error": str(e)}
    print(json.dumps(reply, allow_nan=False), flush=True)
    if op == "unload":
        break
