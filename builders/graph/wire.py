"""Read one timed stream reply and validate grouped decoder outputs."""
import json
import os
import select
from time import perf_counter_ns

from .batch import digest


def receive(proc, timeout=120):
    data = getattr(proc, "pending", b"")
    while b"\n" not in data:
        if not select.select([proc.stdout], [], [], timeout)[0]:
            proc.kill()
            raise TimeoutError("engine response")
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            raise RuntimeError("engine exited before reply")
        data += chunk
    stamp = perf_counter_ns()
    line, proc.pending = data.split(b"\n", 1)
    return json.loads(line), stamp


def outputs(rows, size, count):
    ids = {r["id"]: r["ok"]["token_ids"] for r in rows}
    if (len(rows) != size or set(ids) != {str(i) for i in range(size)}
            or any(not isinstance(tokens, list) or len(tokens) != count
                   or any(type(token) is not int or token < 0 for token in tokens)
                   for tokens in ids.values())):
        raise ValueError("missing or incomplete request")
    return digest(ids)
