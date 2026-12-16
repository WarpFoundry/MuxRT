"""Single-GPU vLLM benchmark workers. No changes to model or scheduler code."""
import torch
from vllm.v1.worker.gpu_worker import Worker


class Observe(Worker):
    def reduction_profile(self):
        return dict(torch=str(torch.__version__),
                    bf16_reduced=bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction))


class Full(Observe):
    def init_device(self):
        super().init_device()
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


class Dispatch(Observe):
    """Record scheduler assignments on the host without touching CUDA."""
    def execute_model(self, scheduler_output):
        if not hasattr(self, "_dispatches"):
            self._dispatches = []
        work = scheduler_output.num_scheduled_tokens
        if work:
            self._dispatches.append(list(work.values()))
        return super().execute_model(scheduler_output)

    def take_dispatches(self):
        steps = getattr(self, "_dispatches", [])
        self._dispatches = []
        return steps


class Cache(Full):
    """Inspect single-request cache writes after a completed forward."""
    def start_capture(self):
        self._capture = True

    @torch.inference_mode()
    def execute_model(self, scheduler_output):
        import os
        result = super().execute_model(scheduler_output)
        n = scheduler_output.total_num_scheduled_tokens
        if not n or not getattr(self, "_capture", False):
            return result
        runner = self.model_runner
        state = runner.execute_model_state
        hidden = state.hidden_states[state.input_batch.logits_indices]
        if hidden.shape != (1, 2560) or hidden.dtype != torch.bfloat16:
            raise ValueError(f"unexpected hidden state {hidden.shape} {hidden.dtype}")
        blocks = []
        for layer in range(36):
            name = f"model.layers.{layer}.self_attn.attn"
            cache = runner.kv_caches_by_layer[name]
            if cache.shape[1:] != (8, 16, 256) or cache.dtype != torch.bfloat16:
                raise ValueError(f"unexpected flash cache {cache.shape}")
            slots = state.slot_mappings_by_layer[name][:n]
            blocks.append(cache[slots//16, :, slots%16, :])
        data = torch.stack(blocks).reshape(36, n, 8, 2, 128).permute(0, 3, 1, 2, 4)
        with open(os.environ["MUXRT_CACHE_FILE"], "ab") as stream:
            stream.write(hidden.float().cpu().numpy().tobytes())
            stream.write(data.contiguous().view(torch.uint16).cpu().numpy().tobytes())
        return result


class Attention(Full):
    """Record unpadded prefills at the first three FlashAttention boundaries."""
    def start_capture(self):
        import os
        import struct

        def observe(forward, index):
            def wrapped(layer, query, key, value, *args, **kwargs):
                result = forward(layer, query, key, value, *args, **kwargs)
                n = query.shape[0]
                if n > 4:
                    with open(os.environ["MUXRT_CACHE_FILE"], "ab") as stream:
                        stream.write(struct.pack("<II", n, index))
                        for matrix in (query, key, value, kwargs["output"]):
                            if matrix.dtype != torch.bfloat16:
                                raise ValueError("expected BF16 attention")
                            stream.write(matrix.contiguous().view(torch.uint16).cpu().numpy().tobytes())
                return result
            return wrapped

        context = self.model_runner.compilation_config.static_forward_context
        for i in range(3):
            impl = context[f"model.layers.{i}.self_attn.attn"].impl
            impl.forward = observe(impl.forward, i)


class Products(Full):
    """Read the first five BF16 projections of each short prefill."""
    def start_capture(self):
        import os
        from pathlib import Path
        from torch.utils._python_dispatch import TorchDispatchMode

        folder = Path(os.environ["MUXRT_PRODUCT_DIR"])

        class ObserveMM(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.index = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if self.index < 5 and func in (torch.ops.aten.mm.out, torch.ops.aten.mm.default):
                    for side, tensor in (("in", args[0]), ("out", result)):
                        if tensor.dtype != torch.bfloat16:
                            raise ValueError("unexpected projection precision")
                        path = folder/f"stock-{tensor.shape[0]}-{self.index}-{side}"
                        with path.open("ab") as stream:
                            stream.write(tensor.contiguous().view(torch.uint16).cpu().numpy().tobytes())
                    self.index += 1
                return result

        self._mode = ObserveMM

    def execute_model(self, scheduler_output):
        if hasattr(self, "_mode") and 4 < scheduler_output.total_num_scheduled_tokens <= 32:
            with self._mode():
                return super().execute_model(scheduler_output)
        return super().execute_model(scheduler_output)


class Boundaries(Attention):
    """Capture BF16 matrix arguments alongside the first attention layers."""
    def start_capture(self):
        import os
        from pathlib import Path
        from torch._inductor.select_algorithm import extern_kernels

        super().start_capture()
        original = extern_kernels.mm
        folder = Path(os.environ["MUXRT_PRODUCT_DIR"])
        index = 0

        def record(x, w, *args, **kwargs):
            nonlocal index
            result = original(x, w, *args, **kwargs)
            if index < 12:
                for tag, tensor in (("x", x), ("y", result)):
                    if tensor.dtype != torch.bfloat16:
                        raise ValueError("unexpected precision")
                    tensor.contiguous().view(torch.uint16).cpu().numpy().tofile(folder/f"{index}-{tag}")
                index += 1
            return result

        extern_kernels.mm = record
