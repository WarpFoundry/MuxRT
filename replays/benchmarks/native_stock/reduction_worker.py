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
