"""The in-tree text execution graph. External dependencies are tensor and file primitives."""

import importlib.util
import json
from pathlib import Path
import torch
from weights import Weights


class TextGraph:
    def __init__(
        self,
        directory,
        library,
        device,
        resident_mib,
        adapter=None,
        variant=None,
        placement=None,
        kv_page_tokens=0,
        kv_pool_mib=0,
    ):
        torch.ops.load_library(str(Path(library).resolve()))
        config = json.loads((Path(directory) / "config.json").read_text())
        self.config = c = config.get("text_config", config)
        if c["model_type"] != "qwen3_5_text":
            raise ValueError("unsupported text architecture")
        self.device = device
        self.weights = Weights(directory, device, resident_mib, adapter, variant)
        self.types = c["layer_types"]
        self.placement = placement or [device] * len(self.types)
        if len(self.placement) != len(self.types) or not set(self.placement) <= set(
            self.weights.storage.remaining
        ):
            raise ValueError("layer placement and physical device budgets disagree")
        self.mlp_kernels = {}
        self.memory = None
        self.pages = None
        self.layer_page_bytes = {}
        if kv_page_tokens:
            from runtime.kv_pages import KVPagePool, PageTable
            from devices.paged_attention import attend
            if device != "cuda":
                raise ValueError("paged attention requires a CUDA plan")
            self.pages = KVPagePool(kv_page_tokens, kv_pool_mib * 1048576)
            self.empty_table = PageTable((), 0)
            self.attend = attend
        self.transfers = self.weights.transfers
        if set(self.weights.layers) != set(range(len(self.types))):
            raise ValueError("checkpoint layers do not match the model configuration")
        self.shape = [
            c[k]
            for k in (
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "linear_num_key_heads",
                "linear_num_value_heads",
                "linear_key_head_dim",
                "linear_value_head_dim",
            )
        ]
        self.eps = c["rms_norm_eps"]
        self.gain = self.transfers.move(self.weights.get("norm.weight"), device, "weights").float() + 1
        rope = c["rope_parameters"]
        width = int(self.shape[2] * rope["partial_rotary_factor"])
        self.frequencies = rope["rope_theta"] ** (
            -torch.arange(0, width, 2, device=device).float() / width
        )

    @property
    def transfer_bytes(self):
        return self.transfers.bytes_by_role["activation"]

    def register_mlp(self, config):
        spec = importlib.util.spec_from_file_location(
            "edge_mlp_operator", config["path"]
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        layers = config.get("layers", range(len(self.types)))
        for i in layers:
            if not 0 <= i < len(self.types):
                raise ValueError("invalid operator layer")
            self.mlp_kernels[i] = module.forward

    def paged_layer(self, layer):
        return self.pages is not None and self.placement[layer] == "cuda" and self.types[layer] == "full_attention"

    def read_page_sizes(self):
        # Cold growth must work before the first attention projection. Inspect
        # the actual checkpoint layout of both projections, including dtype.
        for i in range(len(self.types)):
            if self.paged_layer(i):
                size = 0
                for name in ("k_proj", "v_proj"):
                    projection = self.weights.get(f"layers.{i}.self_attn.{name}.weight")
                    size += projection.shape[0] * projection.element_size() * self.pages.width
                self.layer_page_bytes[i] = size

    def state_tensors(self, state, include_pages=True):
        for i, block in enumerate(state[1]):
            if self.paged_layer(i):
                if include_pages:
                    yield from (p.tensor for p in block.pages)
            else:
                yield from block

    def prepare_paged(self, layer, x, w, past, cos, sin, offset):
        table = past or self.empty_table
        if table.length != offset:
            raise ValueError("KV page table disagrees with the committed position")
        q, k, v, gate = torch.ops.edge_native.paged_inputs(x, w, self.shape, cos, sin, self.eps)
        table = self.pages.append(table, k, v)
        if layer not in self.layer_page_bytes:
            self.layer_page_bytes[layer] = table.pages[0].tensor.untyped_storage().nbytes()
        mixed = self.attend(q, table, self.pages)
        residual, norm = torch.ops.edge_native.paged_output(x, w, mixed, gate, self.eps)
        return residual, norm, table

    @torch.inference_mode()
    def forward(self, ids, state=None):
        offset, old = state[:2] if state is not None else (0, [[] for _ in self.types])
        tickets, history = ({}, [])
        if self.memory:
            tickets, history = self.memory.prepare(ids, state[2] if state else [])
        x = self.weights.lookup(ids)
        pos = torch.arange(offset, offset + len(ids), device=self.device)
        angles = torch.outer(pos.float(), self.frequencies).unsqueeze(1)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        phases = {self.device: (cos, sin)}
        updated = []
        for i, kind in enumerate(self.types):
            target = self.placement[i]
            if x.device.type != target:
                x = self.transfers.move(x, target, "activation")
            if i in tickets:
                x = self.memory.apply(i, x, tickets[i])
            if target not in phases:
                phases[target] = tuple(self.transfers.move(value, target, "rotary") for value in (cos, sin))
            local_cos, local_sin = phases[target]
            weights = self.weights.block(i, target)
            args = (
                x,
                weights,
                old[i],
                self.shape,
                local_cos,
                local_sin,
                self.eps,
                kind == "full_attention",
            )
            if self.paged_layer(i):
                residual, norm, cell = self.prepare_paged(i, x, weights, old[i], local_cos, local_sin, offset)
                kernel = self.mlp_kernels.get(i, torch.ops.edge_native.mlp)
                x = residual + kernel(norm, weights)
            elif i in self.mlp_kernels:
                residual, norm, cell = torch.ops.edge_native.prepare(*args)
                x = residual + self.mlp_kernels[i](norm, weights)
            else:
                x, cell = torch.ops.edge_native.block(*args)
            updated.append(cell)
        if x.device.type != self.device:
            x = self.transfers.move(x, self.device, "activation")
        h = x.float()
        norm = (
            h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps) * self.gain
        ).to(x.dtype)
        return norm, (offset + len(ids), updated, history)

    @torch.inference_mode()
    def decode_many(self, tokens, states):
        # Each attention/recurrence uses its private history. The MLP and
        # vocabulary projection see one matrix containing all the live rows.
        x = self.weights.lookup(tokens)
        positions = torch.tensor([state[0] for state in states], device=self.device)
        angles = torch.outer(positions.float(), self.frequencies).unsqueeze(1)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        cells = [[] for _ in states]
        phases = {self.device: (cos, sin)}
        for i, kind in enumerate(self.types):
            device = self.placement[i]
            if device != x.device.type:
                x = self.transfers.move(x, device, "activation")
            if device not in phases:
                phases[device] = tuple(self.transfers.move(v, device, "rotary") for v in (cos, sin))
            local_cos, local_sin = phases[device]
            w = self.weights.block(i, device)
            residuals = []
            norms = []
            for j, state in enumerate(states):
                row, rot_cos, rot_sin = x[j:j+1], local_cos[j:j+1], local_sin[j:j+1]
                if self.paged_layer(i):
                    residual, norm, cell = self.prepare_paged(i, row, w, state[1][i], rot_cos, rot_sin, state[0])
                else:
                    residual, norm, cell = torch.ops.edge_native.prepare(
                        row, w, state[1][i], self.shape, rot_cos, rot_sin, self.eps, kind == "full_attention")
                residuals.append(residual)
                norms.append(norm)
                cells[j].append(cell)
            kernel = self.mlp_kernels.get(i, torch.ops.edge_native.mlp)
            x = torch.cat(residuals) + kernel(torch.cat(norms), w)
        if x.device.type != self.device:
            x = self.transfers.move(x, self.device, "activation")
        h = x.float()
        h = (
            h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps) * self.gain
        ).to(x.dtype)
        next_ids = self.weights.vocabulary(h).argmax(-1).tolist()
        return next_ids, [(s[0] + 1, c, s[2]) for s, c in zip(states, cells)]
