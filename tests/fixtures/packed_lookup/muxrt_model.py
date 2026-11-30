"""Out-of-tree regression package with its own two-bit codebook format."""

import torch

MUXRT_MODEL = {
    "abi": 1,
    "model": "packed-lookup",
    "tasks": ["score-path"],
    "files": ["table.bin"],
    "targets": {
        "cuda": {
            "requires": ["cuda"],
            "resident_mib": {"$device": 384, "cpu:0": 768},
            "session_mib": {"$device": 1},
            "work_mib": {"$device": 8},
            "provider_options": {
                "checkpoint_weights": {"cache_mib": 2, "stream_mib": 2}
            },
        }
    },
}


class PathScore:
    def __init__(self, weights):
        self.weights = weights
        self.resident_pool_bytes = weights.resident_pool_bytes
        self.trim_memory = weights.trim_memory
        self.renew_resident = weights.renew_resident
        self.resident_demand = weights.resident_demand

    def open(self, task, data):
        return {
            "indices": iter(data["indices"]),
            "remaining": len(data["indices"]),
            "sum": torch.zeros((), dtype=torch.int32, device="cuda"),
        }

    def step(self, state):
        self.weights.begin_step()
        table = self.weights["lookup"]
        state["sum"].add_(table[next(state["indices"])])
        torch.cuda.current_stream().synchronize()
        state["remaining"] -= 1
        result = {"phase": "lookup", "work": {"unit": "lookups", "count": 1}}
        if state["remaining"] == 0:
            result["output"] = {"score": int(state["sum"])}
        return result


def load_model(context):
    payload = bytearray((context["root"] / "table.bin").read_bytes())

    def unpack(name):
        encoded = torch.frombuffer(payload, dtype=torch.uint8)
        codes = (encoded[:, None] >> torch.arange(0, 8, 2, dtype=torch.uint8)) & 3
        codebook = torch.tensor([-7, 0, 3, 9], dtype=torch.int32)
        return codebook[codes.long()].flatten().to("cuda")

    store = context["provider"]["checkpoint_weights"](
        {"lookup": len(payload) * 16}, unpack, max_live=1
    )
    return PathScore(store)
