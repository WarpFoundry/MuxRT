"""MNIST-12 regression model. The package supplies the same I/O contract on two devices."""

import numpy as np
import torch
from torch.nn import functional as F

MUXRT_MODEL = {
    "abi": 1,
    "model": "mnist-12",
    "tasks": ["classify-image", "image-features"],
    "files": ["weights.npz", "mnist.blob"],
    "targets": {
        "cuda": {
            "requires": ["cuda"],
            "quality": {"suite": "mnist-12-example0-logits-atol-1e-3", "score": 1.0},
            "resident_mib": {"$device": 384, "cpu:0": 768},
            "session_mib": {"$device": 1},
            "work_mib": {"$device": 64},
        },
        "intel-npu": {
            "tasks": ["classify-image"],
            # Controlled routing replay keeps a cold NPU more costly than the warm GPU.
            "load_ms": 5000,
            "requires": ["native-graph-v1"],
            "quality": {"suite": "mnist-12-example0-logits-atol-1e-3", "score": 0.0},
            "resident_mib": {"cpu:0": 96},
            "session_mib": {"cpu:0": 1},
            "work_mib": {"cpu:0": 16},
            "provider_options": {
                "blob": "mnist.blob",
                "pci_ids": ["0x8086:0xad1d"],
                "min_graph_version": "1.0",
                "ports": {
                    "Input3": {
                        "direction": "input",
                        "shape": [1, 1, 28, 28],
                        "dtype": "fp32",
                    },
                    "Plus214_Output_0": {
                        "direction": "output",
                        "shape": [1, 10],
                        "dtype": "fp32",
                    },
                },
            },
        },
    },
}


def load_model(context):
    with np.load(context["root"] / "weights.npz", allow_pickle=False) as arrays:
        weights = {key: torch.tensor(arrays[key], device="cuda") for key in arrays}
    torch.backends.cudnn.allow_tf32 = False

    def predict(task, data):
        image = data["tensors"]["Input3"]
        if image["shape"] not in ([1, 1, 28, 28], [2, 1, 28, 28]):
            raise ValueError("input shape mismatch")
        x = torch.tensor(image["values"], dtype=torch.float32, device="cuda").reshape(
            image["shape"]
        )
        for kernel, bias, pool in [
            ("Parameter5", "Parameter6", 2),
            ("Parameter87", "Parameter88", 3),
        ]:
            x = F.conv2d(x, weights[kernel], padding=2)
            x = F.max_pool2d((x + weights[bias]).relu(), pool)
        if task == "image-features":
            return {"features": x.flatten(1).tolist()}
        scores = (
            x.flatten(1) @ weights["Parameter193"].reshape(-1, 10)
            + weights["Parameter194"]
        )
        return {
            "tensors": {
                "Plus214_Output_0": {
                    "shape": list(scores.shape),
                    "values": scores.flatten().tolist(),
                }
            }
        }

    return predict
