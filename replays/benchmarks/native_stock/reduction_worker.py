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
