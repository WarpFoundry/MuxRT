"""The in-tree text execution graph. External dependencies are tensor and file primitives."""

import importlib.util
import json
from pathlib import Path
import torch
from weights import Weights
from layout import describe, state_costs, page_supported, resolve_storage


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
        kv_format="native",
    ):
        torch.ops.load_library(str(Path(library).resolve()))
        self.ops = torch.ops.muxrt_native if hasattr(torch.ops.muxrt_native, "block") else torch.ops.edge_native
        config = json.loads((Path(directory) / "config.json").read_text())
        self.config = c = config.get("text_config", config)
        if c["model_type"] != "qwen3_5_text":
            raise ValueError("unsupported text architecture")
        self.device = device
        self.weights = Weights(directory, device, resident_mib, adapter, variant)
        self.layers = describe(c, self.weights.catalog)
        self.types = c["layer_types"]
        self.placement = placement or [device] * len(self.types)
        if len(self.placement) != len(self.types) or not set(self.placement) <= set(
            self.weights.storage.remaining
        ):
            raise ValueError("layer placement and physical device budgets disagree")
        self.layers = resolve_storage(self.layers,self.placement,kv_page_tokens,kv_format)
        self.head_maps = {
            i: torch.tensor(layer["q_to_kv"], dtype=torch.long, device=self.placement[i])
            for i, layer in enumerate(self.layers) if "q_to_kv" in layer
        }
        self.mlp_kernels = {}
        self.memory = None
        self.pages = None
        self.layer_page_bytes = {}
        if kv_page_tokens:
            from runtime.kv_pages import KVPagePool, PageTable
            from plugins.devices.paged_attention import attend
            if device != "cuda":
                raise ValueError("paged attention requires a CUDA plan")
            self.pages = KVPagePool(kv_page_tokens, kv_pool_mib * 1048576,kv_format)
            self.empty_table = PageTable((), 0)
            self.attend = attend
        self.transfers = self.weights.transfers
        self.costs = state_costs(self.layers,self.placement)
        self.eps = c["rms_norm_eps"]
        self.gain = self.transfers.move(self.weights.get("norm.weight"), device, "weights").float() + 1
        rope = c["rope_parameters"]
        self.frequencies = {}
        for i, layer in enumerate(self.layers):
            if layer["kind"] != "full_attention":
                continue
            dim = layer["operator_shape"][2]
            width = int(dim * rope["partial_rotary_factor"])
            if width > dim or width % 2:
                raise ValueError(f"layer {i} has incompatible rotary width {width}")
            if dim not in self.frequencies:
                self.frequencies[dim] = rope["rope_theta"] ** (
                    -torch.arange(0,width,2,device=device).float() / width)
            if self.paged_layer(i):
                self.layer_page_bytes[i] = self.pages.width * state_costs([layer],[device])[device]["bytes_per_position"]

    def rotations(self, positions, dtype):
        phases = {}
        for dim, freq in self.frequencies.items():
            angles = torch.outer(positions.float(),freq).unsqueeze(1)
            phases[dim,self.device] = (angles.cos().to(dtype), angles.sin().to(dtype))
        result = []
        for layer, target in zip(self.layers,self.placement):
            if layer["kind"] == "linear_attention":
                # The recurrent native block ignores rotary inputs.
                result.append((positions,positions))
                continue
            dim = layer["operator_shape"][2]
            if (dim,target) not in phases:
                phases[dim,target] = tuple(self.transfers.move(t,target,"rotary") for t in phases[dim,self.device])
            result.append(phases[dim,target])
        return result

    @property
    def transfer_bytes(self):
        return self.transfers.bytes_by_role["activation"]

    def register_mlp(self, config):
        spec = importlib.util.spec_from_file_location(
            "muxrt_mlp_operator", config["path"]
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        layers = config.get("layers", range(len(self.types)))
        for i in layers:
            if not 0 <= i < len(self.types):
                raise ValueError("invalid operator layer")
            self.mlp_kernels[i] = module.forward

    def paged_layer(self, layer):
        return self.pages is not None and self.placement[layer] == "cuda" and page_supported(self.layers[layer])

    def fork_state(self, state):
        """Persistent snapshots and sessions own separate views of writable page tails."""
        if not self.pages or state[0] % self.pages.width == 0:
            return state
        length, blocks, history = state
        views = [
            block.fork() if i in self.layer_page_bytes else block
            for i, block in enumerate(blocks)
        ]
        return length, views, history

    def reusable_tail_bytes(self, state):
        if not state or not self.pages or state[0] % self.pages.width == 0:
            return 0
        return sum(size for layer, size in self.layer_page_bytes.items() if state[1][layer].can_extend_tail())

    def state_tensors(self, state, include_pages=True, *, include_private=True):
        for i, block in enumerate(state[1]):
            if self.paged_layer(i):
                if include_pages:
                    yield from (p.tensor for p in block.pages)
            elif include_private:
                yield from block

    def block_args(self, layer, x, weights, past, cos, sin):
        args = (x, weights, past, self.layers[layer]["operator_shape"], cos, sin,
                self.eps, self.types[layer] == "full_attention")
        if layer in self.head_maps:
            return args + (self.head_maps[layer],)
        return args

    def prepare_paged(self, layer, x, w, past, cos, sin, offset, consume=False):
        table = past or self.empty_table
        if table.length != offset:
            raise ValueError("KV page table disagrees with the committed position")
        q, k, v, gate = self.ops.paged_inputs(x, w, self.layers[layer]["operator_shape"], cos, sin, self.eps)
        table = self.pages.append(table, k, v, consume=consume)
        mixed = self.attend(q, table, self.pages, self.head_maps.get(layer))
        residual, norm = self.ops.paged_output(x, w, mixed, gate, self.eps)
        return residual, norm, table

    @torch.inference_mode()
    def forward(self, ids, state=None, *, consume=False):
        offset, old = state[:2] if state is not None else (0, [[] for _ in self.types])
        tickets, history = ({}, [])
        if self.memory:
            tickets, history = self.memory.prepare(ids, state[2] if state else [])
        x = self.weights.lookup(ids)
        pos = torch.arange(offset, offset + len(ids), device=self.device)
        phases = self.rotations(pos,x.dtype)
        updated = []
        for i, target in enumerate(self.placement):
            if x.device.type != target:
                x = self.transfers.move(x, target, "activation")
            if i in tickets:
                x = self.memory.apply(i, x, tickets[i])
            local_cos, local_sin = phases[i]
            weights = self.weights.block(i, target)
            args = self.block_args(i, x, weights, old[i], local_cos, local_sin)
            if self.paged_layer(i):
                residual, norm, cell = self.prepare_paged(i, x, weights, old[i], local_cos, local_sin, offset, consume)
                kernel = self.mlp_kernels.get(i, self.ops.mlp)
                x = residual + kernel(norm, weights)
            elif i in self.mlp_kernels:
                residual, norm, cell = self.ops.prepare(*args)
                x = residual + self.mlp_kernels[i](norm, weights)
            else:
                x, cell = self.ops.block(*args)
            updated.append(cell)
        if x.device.type != self.device:
            x = self.transfers.move(x, self.device, "activation")
        h = x.float()
        norm = (
            h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps) * self.gain
        ).to(x.dtype)
        return norm, (offset + len(ids), updated, history)

    @torch.inference_mode()
    def decode_many(self, tokens, states, *, consume=False):
        # Each attention/recurrence uses its private history. The MLP and
        # vocabulary projection see one matrix containing all the live rows.
        x = self.weights.lookup(tokens)
        positions = torch.tensor([state[0] for state in states], device=self.device)
        phases = self.rotations(positions,x.dtype)
        cells = [[] for _ in states]
        for i, device in enumerate(self.placement):
            if device != x.device.type:
                x = self.transfers.move(x, device, "activation")
            local_cos, local_sin = phases[i]
            w = self.weights.block(i, device)
            residuals = []
            norms = []
            for j, state in enumerate(states):
                row, rot_cos, rot_sin = x[j:j+1], local_cos[j:j+1], local_sin[j:j+1]
                if self.paged_layer(i):
                    residual, norm, cell = self.prepare_paged(i, row, w, state[1][i], rot_cos, rot_sin, state[0], consume)
                else:
                    args = self.block_args(i, row, w, state[1][i], rot_cos, rot_sin)
                    residual, norm, cell = self.ops.prepare(*args)
                residuals.append(residual)
                norms.append(norm)
                cells[j].append(cell)
            kernel = self.mlp_kernels.get(i, self.ops.mlp)
            x = torch.cat(residuals) + kernel(torch.cat(norms), w)
        if x.device.type != self.device:
            x = self.transfers.move(x, self.device, "activation")
        h = x.float()
        h = (
            h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps) * self.gain
        ).to(x.dtype)
        next_ids = self.weights.vocabulary(h).argmax(-1).tolist()
        return next_ids, [(s[0] + 1, c, s[2]) for s, c in zip(states, cells)]
