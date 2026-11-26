"""Read named checkpoint tensors lazily. Only the text tower is materialized."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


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
        self.free_bytes = {name: value * 1048576 for name, value in budgets.items()}
        self.resident = {}
        self.graphs = None
        self.index = {}
        self.layers = {}
        for shard in sorted(self.directory.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as f:
                for key in f.keys():
                    name = key.removeprefix("model.language_model.")
                    self.index[name] = (shard, key)
                    if name.startswith("layers."):
                        _, number, role = name.split(".", 2)
                        self.layers.setdefault(int(number), []).append(role)
        self.variant = Path(variant) if variant else None
        if self.variant:
            if adapter:
                raise ValueError("variant and unfused LoRA cannot share an MLP")
            meta = json.loads((self.variant / "variant.json").read_text())
            if "base_sha256" in meta and meta["base_sha256"] != source_hashes(
                self.directory
            ):
                raise ValueError("variant was built for different checkpoint contents")
            index = self.directory / "model.safetensors.index.json"
            if (
                meta["layers"] != len(self.layers)
                or meta["index_sha256"]
                != hashlib.sha256(index.read_bytes()).hexdigest()
            ):
                raise ValueError("incompatible variant index")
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
        shard, raw = self.index[key]
        with safe_open(shard, framework="pt") as f:
            return f.get_tensor(raw)

    def lookup(self, ids):
        table = self.get("embed_tokens.weight")
        return table[torch.tensor(ids, dtype=torch.long)].to(self.device)

    def block(self, number, device=None):
        device = device or self.device
        if number in self.resident:
            return self.resident[number]
        values = {}
        for name in self.layers[number]:
            if self.variant and name.startswith("mlp."):
                continue
            key = f"layers.{number}.{name}"
            weight = self.get(key).to(device)
            prefix = key.removesuffix(".weight")
            left = self.deltas.get(prefix + ".lora_A.weight")
            if left is not None:
                right = self.deltas[prefix + ".lora_B.weight"]
                weight = torch.addmm(
                    weight.float(),
                    right.to(device).float(),
                    left.to(device).float(),
                    alpha=self.scale,
                ).to(weight.dtype)
            values[name] = weight
        if self.variant:
            with safe_open(self.variant / f"{number}.safetensors", framework="pt") as f:
                for name in f.keys():
                    if name.endswith(".scale"):
                        continue
                    tensor = f.get_tensor(name).to(device)
                    if tensor.dtype == torch.int8:
                        scale = f.get_tensor(name + ".scale").to(device)
                        tensor = (tensor.float() * scale[:, None]).to(
                            values["input_layernorm.weight"].dtype
                        )
                    values[name] = tensor
        size = sum(t.numel() * t.element_size() for t in values.values())
        if size <= self.free_bytes[device]:
            self.free_bytes[device] -= size
            self.resident[number] = values
        return values

    def vocabulary(self, hidden):
        key = (
            "lm_head.weight"
            if "lm_head.weight" in self.index
            else "embed_tokens.weight"
        )
        if key not in self.resident:
            weight = self.get(key)
            size = weight.numel() * weight.element_size()
            if size <= self.free_bytes[self.device]:
                self.resident[key] = weight.to(self.device)
                self.free_bytes[self.device] -= size
            else:
                return torch.cat(
                    [
                        torch.nn.functional.linear(hidden, part.to(self.device))
                        for part in weight.split(8192)
                    ],
                    dim=-1,
                )
        if self.graphs is not None:
            return self.graphs.project(hidden, self.resident[key])
        return torch.nn.functional.linear(hidden, self.resident[key])
