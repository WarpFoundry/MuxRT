"""Two-dimensional DDIM sampler with a timestep-conditioned noise predictor, for ABI regression."""

import math
import struct

import torch

EDGE_MODEL = {
    "abi": 1,
    "model": "latent-denoiser",
    "tasks": ["sample-latent"],
    "files": ["weights.bin"],
    "targets": {
        "cuda": {
            "requires": ["cuda"],
            "resident_mib": {"$device": 384, "cpu:0": 768},
            "session_mib": {"$device": 1},
            "work_mib": {"$device": 32},
        }
    },
}

# Cumulative signal power, ordered from a noisy sample towards the clean estimate.
ALPHAS = (0.25, 0.49, 0.81, 1.0)


def read_weights(path):
    blob = path.read_bytes()
    encoding, width = struct.unpack_from("<BB", blob)
    count = width * 6
    payload = blob[2:]
    if encoding == 0:
        values = struct.unpack(f"<{count}f", payload)
    elif encoding == 3 and len(payload) == (count * 3 + 7) // 8:
        bits = int.from_bytes(payload, "little")
        values = [(((bits >> (3 * i)) & 7) - 4) / 8 for i in range(count)]
    else:
        raise ValueError("invalid denoiser checkpoint")
    if not width:
        raise ValueError("empty hidden dimension")
    return torch.tensor(values, dtype=torch.float32, device="cuda").reshape(width, 6)


class State:
    def __init__(self, noise):
        if len(noise) != 2:
            raise ValueError("expected two latent coordinates")
        self.x = torch.tensor(noise, dtype=torch.float32, device="cuda").reshape(2)
        self.index = 0

    def close(self):
        self.x = None


class Sampler:
    def __init__(self, weights):
        self.weights = weights
        self.load_report = {
            "device": str(weights.device),
            "hidden_channels": weights.shape[0],
        }

    def open(self, task, data):
        return State(data["noise"])

    def step(self, state):
        index = state.index
        alpha, following = ALPHAS[index : index + 2]
        w, x = self.weights, state.x
        hidden = torch.tanh(w[:, :2] @ x + w[:, 2] * (1 - alpha) + w[:, 3])
        eps = w[:, 4:].T @ hidden
        clean = (x - math.sqrt(1 - alpha) * eps) / math.sqrt(alpha)
        state.x = math.sqrt(following) * clean + math.sqrt(1 - following) * eps
        state.index += 1
        torch.cuda.current_stream().synchronize()
        result = {"phase": "denoise", "work": {"unit": "noise_steps", "count": 1}}
        if state.index == len(ALPHAS) - 1:
            result["output"] = {
                "latent": state.x.tolist(),
                "device": str(state.x.device),
                "hidden_channels": w.shape[0],
            }
        return result


def load_model(context):
    return Sampler(read_weights(context["root"] / "weights.bin"))
