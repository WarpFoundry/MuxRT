"""ABI 1 worker for cooperative, single-device task plugins."""
import json
import os
from pathlib import Path
import resource
import sys


def load(plan):
    device, = plan["compute"]
    if not device.startswith("cuda:"):
        raise ValueError("expected one CUDA compute device")
    os.environ["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    import torch
    from safetensors import safe_open
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runtime.placement import Transfers, WeightResidency

    task, = plan["tasks"]
    if task == "embedding":
        from bge import Encoder as Model
    elif task == "asr":
        from whisper import Transcriber as Model
    else:
        raise ValueError(f"unknown task {task}")
    root = Path(plan["options"]["weights"])
    storage = WeightResidency({"cuda": plan["resident_mib"][device] * 1048576})
    transfers = Transfers()
    weights = {}
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        for name in checkpoint.keys():
            source = checkpoint.get_tensor(name)
            if source.numel() * source.element_size() > storage.remaining["cuda"]:
                raise ValueError("checkpoint exceeds the GPU resident budget")
            weights[name] = transfers.move(source, "cuda", "weights")
            storage.retain("cuda", name, {name: weights[name]})
    return Model(root, weights, transfers), storage, torch


def serve():
    sessions = {}
    model = None
    for line in sys.stdin:
        op = None
        try:
            req = json.loads(line)
            op = req["op"]
            result = None
            if op == "hello":
                result = {"abi": 1}
            elif op == "load":
                model, storage, torch = load(req["plan"])
            elif op == "open":
                job = req["request"]
                if job["task"] != model.task or job["id"] in sessions:
                    raise ValueError("invalid task or duplicate session")
                sessions[job["id"]] = model.steps(job["input"])
            elif op == "tick":
                key = req["id"]
                try:
                    with torch.inference_mode():
                        phase, tokens, metrics, output = next(sessions[key])
                    if output is not None:
                        sessions.pop(key).close()
                    torch.cuda.synchronize()
                    metrics.update(retained_weight_bytes=dict(storage.bytes_by_device),
                                   transfers=model.transfers.report(),
                                   cuda_allocated_mib=torch.cuda.memory_allocated()/1048576,
                                   cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/1048576,
                                   process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                    result = dict(phase=phase, tokens=tokens, telemetry=metrics, output=output)
                    if output is None:
                        result["next_phase"] = model.next_phase
                except Exception:
                    sessions.pop(key, None)
                    raise
            elif op == "cancel":
                stream = sessions.pop(req["id"], None)
                if stream is not None:
                    stream.close()
            elif op == "unload":
                sessions.clear()
                model = None
            else:
                raise ValueError(f"unknown operation {op}")
            reply = {"ok": result}
        except Exception as exc:
            reply = {"error": str(exc)}
        print(json.dumps(reply, ensure_ascii=False, allow_nan=False), flush=True)
        if op == "unload":
            break


if __name__ == "__main__":
    serve()
