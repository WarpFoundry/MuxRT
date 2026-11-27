"""Read named checkpoint tensors lazily. Only the text tower is materialized."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open
from layout import TensorIndex


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.placement import Transfers, WeightResidency
from runtime.weight_renewal import WeightRenewal


def source_hashes(directory):
    result = {}
    for shard in sorted(Path(directory).glob("*.safetensors")):
        with shard.open("rb") as f:
            result[shard.name] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


class Weights:
    def __init__(self, directory, device, resident_mib, adapter=None, variant=None):
        self.directory = Path(directory)
        self.device = device
        budgets = (
            resident_mib if isinstance(resident_mib, dict) else {device: resident_mib}
        )
        self.storage = WeightResidency({name: value * 1048576 for name, value in budgets.items()})
        self.transfers = Transfers()
        self.graphs = None
        self.renewal = WeightRenewal(self.storage, "cuda", torch.cuda.synchronize)
        self.dequantized_bytes = 0
        self.quantized_source_bytes = 0
        self.dequant_ms = 0.
        self.dequant_events = []
        self.catalog = TensorIndex(directory,variant)
        self.index = self.catalog.tensors
        self.layers = self.catalog.layers
        if variant and adapter:
            raise ValueError("variant and unfused LoRA cannot share an MLP")
        expected = self.catalog.variant.get("base_sha256")
        if expected is not None and expected != source_hashes(self.directory):
            raise ValueError("variant was built for different checkpoint contents")
        self.adapter = Path(adapter) if adapter else None
        self.deltas = {}
        if adapter:
            conf = json.loads((self.adapter / "adapter_config.json").read_text())
            self.scale = conf["lora_alpha"] / conf["r"]
            with safe_open(
                self.adapter / "adapter_model.safetensors", framework="pt"
            ) as f:
                for name in f.keys():
                    self.deltas[name.removeprefix("base_model.model.")] = f.get_tensor(
                        name
                    )

    def get(self, key):
        info = self.index[key]
        with safe_open(info.file, framework="pt") as f:
            return f.get_tensor(info.key)

    def lookup(self, ids):
        table = self.get("embed_tokens.weight")
        return self.transfers.move(table[torch.tensor(ids, dtype=torch.long)], self.device, "embedding_rows")

    def block(self, number, device=None):
        device = device or self.device
        values = {}
        for name in self.layers[number]:
            if name.endswith(".scale"):
                continue
            key = f"layers.{number}.{name}"
            cached = self.storage.get(device, key)
            if cached is not None:
                values[name] = cached["weight"]
                continue
            self.renewal.record_miss(device, key)
            weight = self.materialize(key, device)
            values[name] = weight
            self.storage.retain(device, key, {"weight": weight})
        return values

    def materialize(self, key, device):
        weight = self.transfers.move(self.get(key), device, "weights")
        if weight.dtype == torch.int8:
            scale = self.transfers.move(self.get(key + ".scale"), device, "weights")
            number = int(key.split(".", 2)[1])
            activation = self.layers[number]["input_layernorm.weight"].dtype
            target_dtype = {"BF16":torch.bfloat16,"F16":torch.float16,"F32":torch.float32}[activation]
            self.quantized_source_bytes += weight.numel() + scale.numel()*scale.element_size()
            if weight.is_cuda:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
            else:
                start = perf_counter()
            weight = (weight.float() * scale[:, None]).to(target_dtype)
            if weight.is_cuda:
                end.record()
                self.dequant_events.append((begin,end))
            else:
                self.dequant_ms += (perf_counter()-start)*1000
            self.dequantized_bytes += weight.numel()*weight.element_size()
        prefix = key.removesuffix(".weight")
        left = self.deltas.get(prefix + ".lora_A.weight")
        if left is not None:
            right = self.deltas[prefix + ".lora_B.weight"]
            weight = torch.addmm(
                weight.float(),
                self.transfers.move(right, device, "weights").float(),
                self.transfers.move(left, device, "weights").float(),
                alpha=self.scale,
            ).to(weight.dtype)
        return weight

    def load_cuda_weight(self, key):
        if key.startswith("layers."):
            return self.materialize(key, "cuda")
        return self.transfers.move(self.get(key), "cuda", "weights")

    def dequant_report(self):
        pending = []
        for begin,end in self.dequant_events:
            if end.query():
                self.dequant_ms += begin.elapsed_time(end)
            else:
                pending.append((begin,end))
        self.dequant_events = pending
        return dict(source_bytes=self.quantized_source_bytes, materialized_bytes=self.dequantized_bytes,
                    kernel_ms=self.dequant_ms)

    def vocabulary(self, hidden):
        key = (
            "lm_head.weight"
            if "lm_head.weight" in self.index
            else "embed_tokens.weight"
        )
        cached = self.storage.get(self.device, key)
        if cached is None:
            self.renewal.record_miss(self.device, key)
            source = self.get(key)
            if source.numel() * source.element_size() <= self.storage.remaining[self.device]:
                full = self.transfers.move(source, self.device, "weights")
                if self.storage.retain(self.device, key, {"weight": full}):
                    cached = {"weight": full}
            if cached is None:
                logits = [
                    torch.nn.functional.linear(hidden, self.transfers.move(part, self.device, "weights"))
                    for part in source.split(8192)
                ]
                return torch.cat(logits, dim=-1)
        if self.graphs is not None:
            return self.graphs.project(hidden, cached["weight"])
        return torch.nn.functional.linear(hidden, cached["weight"])
