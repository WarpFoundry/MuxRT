"""A two-class CUDA projection with a separately bound one-shot task runner."""


def load(context):
    import torch

    return torch.tensor([[1.0, -1.0], [-1.0, 1.0]], device="cuda")


def bind(weights, context, options):
    import torch

    def predict(task, data):
        value = torch.tensor(data["features"], device=weights.device)
        return int((value @ weights).argmax().item())

    def warmup(plan):
        return {"ready": predict("decision", {"features": [0.0, 1.0]}) == 1}

    predict.fixed_warmup = warmup
    return predict
