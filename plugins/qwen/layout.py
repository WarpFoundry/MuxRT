"""Derive the Qwen text tower's executable shapes and state schema from its artifacts."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from math import prod
from pathlib import Path


ELEMENT_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1}
SHAPE_KEYS = ("num_attention_heads", "num_key_value_heads", "head_dim",
              "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim")


@dataclass(frozen=True)
class TensorInfo:
    file: Path
    key: str
    shape: tuple
    dtype: str


def headers(shard):
    # Safetensors stores one length-prefixed JSON descriptor ahead of the tensor payload.
    with shard.open("rb") as file:
        length = int.from_bytes(file.read(8), "little")
        if length > shard.stat().st_size - 8:
            raise ValueError(f"truncated safetensors header: {shard}")
        header = json.loads(file.read(length))
    return {key: TensorInfo(shard, key, tuple(t["shape"]), t["dtype"])
            for key, t in header.items() if key != "__metadata__"}


class TensorIndex:
    def __init__(self, directory, variant=None):
        self.tensors = {}
        self.layers = {}
        self.variant = {}
        directory = Path(directory)
        for shard in sorted(directory.glob("*.safetensors")):
            for raw, info in headers(shard).items():
                key = raw.removeprefix("model.language_model.")
                if key in self.tensors:
                    raise ValueError(f"duplicate tensor {key}")
                self.tensors[key] = info
                if key.startswith("layers."):
                    _, layer, role = key.split(".", 2)
                    self.layers.setdefault(int(layer), {})[role] = info
        if variant:
            variant = Path(variant)
            self.variant = meta = json.loads((variant / "variant.json").read_text())
            index = directory / "model.safetensors.index.json"
            if meta["layers"] != len(self.layers) or meta["index_sha256"] != hashlib.sha256(index.read_bytes()).hexdigest():
                raise ValueError("incompatible variant index")
            # Legacy variants replace each whole MLP; sparse overlays only replace the listed tensors.
            overlay = meta.get("tensor_overlays")
            numbers = self.layers if overlay is None else [int(i) for i in overlay]
            for number in numbers:
                layer = self.layers[number]
                if overlay is None:
                    for role in list(layer):
                        if role.startswith("mlp."):
                            del layer[role]
                            del self.tensors[f"layers.{number}.{role}"]
                additions = headers(variant / (f"{number}.safetensors" if overlay is None else overlay[str(number)]))
                for role, info in additions.items():
                    layer[role] = self.tensors[f"layers.{number}.{role}"] = info


def tensor(role, shape, dtype):
    return dict(role=role, shape=list(shape), dtype=dtype)


def layer_layout(number, kind, config, override, weights):
    hidden = config["hidden_size"]
    allowed = set(SHAPE_KEYS) | {"intermediate_size", "q_to_kv", "linear_conv_kernel_dim"}
    if override.keys() - allowed:
        raise ValueError(f"unknown layer {number} structural field: {override.keys() - allowed}")
    dims = [override.get(key, config.get(key, 0)) for key in SHAPE_KEYS]
    q, kv, dim, kh, vh, kd, vd = dims
    dtype = weights["input_layernorm.weight"].dtype
    if dtype not in ("BF16","F16","F32"):
        raise ValueError(f"unsupported activation dtype {dtype}")

    def check(name, shape, accepted=None):
        item = weights.get(name)
        if item is None or item.shape != tuple(shape) or item.dtype not in (accepted or (dtype,)):
            raise ValueError(f"layer {number} tensor {name} disagrees with expected {tuple(shape)} / {accepted or dtype}")
        return item

    check("input_layernorm.weight", (hidden,))
    check("post_attention_layernorm.weight", (hidden,))
    head_map = None
    if kind == "full_attention":
        if min(q, kv, dim) <= 0:
            raise ValueError(f"layer {number} requires positive attention dimensions")
        regular = [i // (q // kv) for i in range(q)] if q % kv == 0 else None
        mapping = override.get("q_to_kv", regular)
        if (not isinstance(mapping, list) or len(mapping) != q
                or any(type(i) is not int or not 0 <= i < kv for i in mapping)):
            raise ValueError(f"layer {number} needs one valid KV head index for each query head")
        if mapping != regular:
            head_map = mapping
        for role, shape in {"q_proj":(2*q*dim,hidden), "k_proj":(kv*dim,hidden), "v_proj":(kv*dim,hidden),
                            "o_proj":(hidden,q*dim), "q_norm":(dim,), "k_norm":(dim,)}.items():
            check(f"self_attn.{role}.weight", shape)
        states = [tensor(role,(kv,"positions",dim),dtype) for role in ("key","value")]
    elif kind == "linear_attention":
        channels = 2*kh*kd + vh*vd
        kernel = override.get("linear_conv_kernel_dim", config["linear_conv_kernel_dim"])
        if min(kh,vh,kd,vd,kernel) <= 0 or vh % kh:
            raise ValueError(f"layer {number} has incompatible recurrence dimensions")
        for role, shape in {"in_proj_qkv":(channels,hidden), "in_proj_z":(vh*vd,hidden),
                            "in_proj_a":(vh,hidden), "in_proj_b":(vh,hidden), "out_proj":(hidden,vh*vd),
                            "conv1d":(channels,1,kernel)}.items():
            check(f"linear_attn.{role}.weight",shape)
        for role, shape in [("norm.weight",(vd,)), ("A_log",(vh,)), ("dt_bias",(vh,))]:
            check(f"linear_attn.{role}",shape,(dtype,"F32"))
        states = [tensor("conv_history",(1,channels,kernel-1),dtype),tensor("delta_memory",(vh,kd,vd),"F32")]
    else:
        raise ValueError(f"unsupported layer {number} attention kind {kind}")

    down = weights["mlp.down_proj.weight"]
    intermediate = down.shape[1]
    if intermediate < 1 or override.get("intermediate_size",intermediate) != intermediate:
        raise ValueError(f"layer {number} MLP width disagrees with artifact")
    fused = "mlp.gate_up_proj.weight" in weights
    projections = {"mlp.down_proj.weight":(hidden,intermediate)}
    if fused:
        projections["mlp.gate_up_proj.weight"] = (2*intermediate,hidden)
    else:
        projections.update({f"mlp.{role}_proj.weight":(intermediate,hidden) for role in ("gate","up")})
    formats = {}
    for name, shape in projections.items():
        item = check(name,shape,(dtype,"I8"))
        if item.dtype == "I8":
            check(name+".scale",(shape[0],),("F32",))
        formats[name] = item.dtype
    return dict(layer=number, kind=kind, operator_shape=dims, states=states, activation_dtype=dtype,
                intermediate_size=intermediate, mlp_layout="gate_up_packed" if fused else "separate",
                mlp_storage=formats, **({"q_to_kv": head_map} if head_map is not None else {}))


def describe(config, index):
    kinds = config["layer_types"]
    if set(index.layers) != set(range(len(kinds))):
        raise ValueError("checkpoint layers do not match the model configuration")
    overrides = dict(config.get("layer_shapes", {}))
    for number, changes in index.variant.get("layer_shapes", {}).items():
        overrides[number] = {**overrides.get(number, {}), **changes}
    if overrides.keys() - {str(i) for i in range(len(kinds))}:
        raise ValueError("layer override outside the text tower")
    return [layer_layout(i, kind, config, overrides.get(str(i),{}), index.layers[i]) for i,kind in enumerate(kinds)]


def state_costs(layers, placement):
    costs = {}
    for layer, domain in zip(layers, placement, strict=True):
        entry = costs.setdefault(domain, Counter())
        for state in layer["states"]:
            shape = state["shape"]
            key = "bytes_per_position" if "positions" in shape else "fixed_bytes"
            entry[key] += prod(n for n in shape if n != "positions") * ELEMENT_BYTES[state["dtype"]]
    return {d:dict(c) for d,c in costs.items()}


def page_supported(layer):
    dim = layer["operator_shape"][2]
    return layer["kind"] == "full_attention" and dim > 0 and dim & (dim - 1) == 0


def resolve_storage(layers, placement, page_width, kv_format):
    if kv_format == "native":
        return layers
    if kv_format != "int8-token-head":
        raise ValueError(f"unsupported KV format {kv_format}")
    result = []
    matched = False
    for layer,domain in zip(layers,placement,strict=True):
        if page_width and domain.startswith("cuda") and page_supported(layer):
            states = layer["states"]
            values = [tensor(s["role"],s["shape"],"I8") for s in states]
            scales = [tensor(s["role"]+"_scale",s["shape"][:-1],"F32") for s in states]
            layer = dict(layer, states=values+scales, kv_format=kv_format)
            matched = True
        result.append(layer)
    if not matched:
        raise ValueError("INT8 KV needs a compatible paged GPU attention layer")
    return result


def memory_plan(layers, placement, context, page_width):
    """Charge growing dense state to the session and pooled pages to the shared instance pool."""
    budgets = {}
    for layer, domain in zip(layers, placement, strict=True):
        cost = state_costs([layer],[domain])[domain]
        row = budgets.setdefault(domain, {"session_state_bytes":0, "page_bytes_per_block":0})
        row["session_state_bytes"] += cost.get("fixed_bytes",0)
        growing = cost.get("bytes_per_position",0)
        if page_width and domain.startswith("cuda") and page_supported(layer):
            row["page_bytes_per_block"] += growing * page_width
        else:
            row["session_state_bytes"] += growing * context
    return budgets


def paged_session_mib(layers, state_bytes, context, chunk, hidden_size, *, decision):
    """Bound device storage held between ticks of a pure CUDA paged text session."""
    # A convolution tail can retain the source window's storage if the native slice
    # is already contiguous. Include the largest input chunk for each such view.
    for layer in layers:
        for state in layer["states"]:
            if state["role"] == "conv_history":
                channels = state["shape"][-2]
                window_bytes = channels * min(context, chunk) * ELEMENT_BYTES[state["dtype"]]
                state_bytes += window_bytes
    if decision:
        # Each marked position keeps a clone for the decision head until readout.
        # Every marker occupies an input position. FP32 bounds all supported activations.
        state_bytes += context * hidden_size * 4
    return (state_bytes + 1048575) // 1048576


def page_capacity_error(costs, pool_mib):
    maximum = pool_mib * 1048576
    for domain, row in costs.items():
        group_bytes = row["page_bytes_per_block"]
        if group_bytes > maximum:
            return (f"one KV page group on {domain} requires {group_bytes} bytes, "
                    f"pool ceiling is {maximum} bytes")
    return None


def max_input_positions(costs, context, page_width, pool_mib):
    """Necessary bound for a committed prompt when the full pool is available."""
    capacity = context
    for row in costs.values():
        group_bytes = row["page_bytes_per_block"]
        if group_bytes:
            groups = pool_mib * 1048576 // group_bytes
            capacity = min(capacity, groups * page_width)
    return capacity


def schema_id(layers):
    schema = []
    for layer in layers:
        row = (layer["kind"], layer["operator_shape"], layer["states"])
        # Preserve the existing signature for regular grouped-query checkpoints.
        if "q_to_kv" in layer:
            row += (layer["q_to_kv"],)
        schema.append(row)
    return hashlib.sha256(json.dumps(schema,sort_keys=True).encode()).hexdigest()


def grouped(layers):
    groups = {}
    for entry in layers:
        shape = {key:value for key,value in entry.items() if key != "layer"}
        key = json.dumps(shape,sort_keys=True)
        groups.setdefault(key,dict(shape,layers=[]))["layers"].append(entry["layer"])
    return list(groups.values())
