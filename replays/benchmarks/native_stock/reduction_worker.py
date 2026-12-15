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
