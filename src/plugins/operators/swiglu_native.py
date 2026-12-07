"""The same SwiGLU layer as swiglu.py, with its activation run by the native tvm-ffi plugin.

The three projections stay in the framework's GEMM. Only the elementwise tail moves to the
plugin, which loads once from the release (or MUXRT_SWIGLU_NATIVE_LIBRARY) when the operator
is registered. A host without the plugin, CUDA, or a matching dtype falls back to the framework
path, so this module is a drop-in replacement for swiglu.py.
"""

import os
from pathlib import Path

import torch
import torch.nn.functional as F

_LIBRARY = "native/swiglu_act.so"
_plugin = None
_loaded = False


def _load():
    """Load the plugin once. Returns the two entry points, or None when it cannot run here."""
    global _plugin, _loaded
    if _loaded:
        return _plugin
    _loaded = True
    path = os.environ.get("MUXRT_SWIGLU_NATIVE_LIBRARY") or str(Path(__file__).with_name(_LIBRARY))
    if not torch.cuda.is_available() or not Path(path).is_file():
        return None
    try:
        import tvm_ffi
        module = tvm_ffi.load_module(path)
        _plugin = (module.swiglu_fused, module.swiglu_pair)
    except Exception:
        _plugin = None
    return _plugin


def forward(norm, weights):
    plugin = _load() if norm.is_cuda and norm.dtype in (torch.bfloat16, torch.float16, torch.float32) else None
    if "mlp.gate_up_proj.weight" in weights:
        gate_up = F.linear(norm, weights["mlp.gate_up_proj.weight"])
        if plugin is None:
            gate, up = gate_up.chunk(2, -1)
            hidden = F.silu(gate) * up
        else:
            hidden = torch.empty(*gate_up.shape[:-1], gate_up.shape[-1] // 2, dtype=gate_up.dtype,
                                 device=gate_up.device)
            plugin[0](gate_up, hidden)
    else:
        gate = F.linear(norm, weights["mlp.gate_proj.weight"])
        up = F.linear(norm, weights["mlp.up_proj.weight"])
        if plugin is None:
            hidden = F.silu(gate) * up
        else:
            hidden = torch.empty_like(gate)
            plugin[1](gate, up, hidden)
    return F.linear(hidden, weights["mlp.down_proj.weight"])
