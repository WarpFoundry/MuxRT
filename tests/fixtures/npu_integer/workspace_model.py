import hashlib
import tracemalloc
from array import array
from pathlib import Path


class Session:
    def __init__(self, data):
        self.values = array("i", range(256 * 1024))
        self.mode = None
        self.prepared = False
        self.report = data["report"]
        self.marker = data.get("marker")

    def append(self, chunk):
        self.mode = chunk["data"]


class Model:
    def __init__(self, context):
        self.graph = context["provider"]["graphs"]["permute"]
        self.consumer = context["provider"]["graphs"].get("consumer")

    def open(self, task, data):
        return Session(data)

    def step(self, session):
        if session.mode is None:
            return {
                "phase": "open",
                "next_phase": "receive",
                "input_boundary": {"update": "mode"},
            }
        source = memoryview(session.values)
        if session.mode == "readonly":
            source = source.toreadonly()
        inputs = {"x": source}
        chain = session.mode in ("copy-chain", "borrow-chain")
        outputs = {} if chain or session.mode == "fresh" else {"y": session.values}
        borrowed = ("y",) if session.mode == "borrow-chain" else ()
        size = self.graph.staging_bytes(
            inputs, outputs=outputs, borrow_outputs=borrowed
        )
        if not session.prepared:
            session.prepared = True
            telemetry = {}
            if session.report:
                # The graph helper counts tensor data. Allow another MiB for Python call overhead.
                telemetry["next_work_mib"] = {"cpu:0": 1 + (size + 1048575) // 1048576}
            if session.marker:
                Path(session.marker).touch()
            return {"phase": "select", "next_phase": "permute", "telemetry": telemetry}
        tracemalloc.start()
        try:
            result = self.graph(inputs, outputs=outputs, borrow_outputs=borrowed)["y"]
            if chain:
                result = self.consumer({"x": result}, outputs={"y": session.values})[
                    "y"
                ]
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        copies = (
            {
                "producer": self.graph.copy_bytes(),
                "consumer": self.consumer.copy_bytes(),
            }
            if chain
            else None
        )
        return {
            "phase": "permute",
            "telemetry": {"python_peak": peak},
            "output": {
                "digest": hashlib.sha256(result).hexdigest(),
                "same_buffer": result is session.values,
                "staging_bytes": size,
                **({"native_copy_bytes": copies} if chain else {}),
            },
        }


load_model = Model
