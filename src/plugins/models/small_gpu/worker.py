"""ABI 1 worker for cooperative, single-device task plugins."""
import os
from pathlib import Path
import resource
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from runtime.task_worker import load_module, serve


def load(plan):
    device, = plan["compute"]
    if not device.startswith("cuda:"):
        raise ValueError("expected one CUDA compute device")
    os.environ["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    import torch
    from safetensors import safe_open
    from runtime.placement import Transfers, WeightResidency

    module = plan["options"].get("architecture_module")
    if module is None:
        # Resolve catalogs written before the architecture entry point was explicit.
        legacy = {"embedding": "bge.py", "asr": "whisper.py"}
        module = Path(__file__).with_name(legacy[plan["tasks"][0]])
    architecture = load_module(module)
    root = Path(plan["options"]["weights"])
    options = plan["options"]
    window = options.get("weight_stream_mib", 0)
    transfers = Transfers()
    managed = None
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        if window:
            from runtime.checkpoint_weights import CheckpointWeights
            live = getattr(architecture.Model, "max_live_weight_lookups", 0)
            # These CPU views keep the original mapped checkpoint alive across path replacements.
            sources = {name: checkpoint.get_tensor(name) for name in checkpoint.keys()}
            sizes = {name: tensor.numel() * tensor.element_size() for name, tensor in sources.items()}
            managed = CheckpointWeights.from_plan(plan, sizes, lambda name: transfers.move(sources[name], "cuda", "weights"), live)
            weights = managed
            storage = managed.storage
        else:
            resident = plan["resident_mib"][device]
            cache = options.get("weight_cache_mib", resident)
            if not 0 <= cache <= resident:
                raise ValueError("weight cache exceeds the GPU resident plan")
            storage = WeightResidency({"cuda": cache * 1048576})
            weights = {}
            for name in checkpoint.keys():
                source = checkpoint.get_tensor(name)
                if source.numel() * source.element_size() > storage.remaining["cuda"]:
                    raise ValueError("checkpoint exceeds the GPU resident budget")
                weights[name] = transfers.move(source, "cuda", "weights")
                storage.retain("cuda", name, {name: weights[name]})
    return GPUBackend(architecture.Model(root, weights, transfers), storage, torch, plan["tasks"], managed)


class GPUBackend:
    def __init__(self, model, storage, torch, tasks, managed):
        self.model = model
        self.storage = storage
        self.managed = managed
        if managed is not None:
            self.resident_pool_bytes = managed.resident_pool_bytes
            self.trim_memory = managed.trim_memory
            self.renew_resident = managed.renew_resident
        self.torch = torch
        self.openers = {name: getattr(model, model.entries[name]) for name in tasks}

    def fixed_warmup(self, plan):
        with self.torch.inference_mode():
            return self.model.fixed_warmup(plan)

    def predict_batch(self, task, rows):
        if self.managed is not None:
            self.managed.begin_step()
        with self.torch.inference_mode():
            return self.model.predict_batch(task, rows)

    def warmup(self, config):
        with self.torch.inference_mode():
            result = self.model.warmup(config)
        self.torch.cuda.synchronize()
        return dict(result=result, cuda_peak_allocated_mib=self.torch.cuda.max_memory_allocated()/1048576)

    def open(self, task, data):
        return self.openers[task](data)

    def step(self, session):
        if self.managed is not None:
            self.managed.begin_step()
        with self.torch.inference_mode():
            result = next(session)
        self.torch.cuda.synchronize()
        metrics = result.setdefault("telemetry", {})
        metrics.update(retained_weight_bytes=dict(self.storage.bytes_by_device),
                       transfers=self.model.transfers.report(),
                       cuda_allocated_mib=self.torch.cuda.memory_allocated()/1048576,
                       cuda_peak_allocated_mib=self.torch.cuda.max_memory_allocated()/1048576,
                       process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        if self.managed is not None:
            metrics.update(self.managed.resident_demand())
        return result


if __name__ == "__main__":
    serve(load)
