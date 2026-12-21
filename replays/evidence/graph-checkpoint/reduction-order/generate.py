"""Replay the timed requests with a trusted Torch export and AxonMill on PYTHONPATH."""
from pathlib import Path
import sys
import json
import torch
from replays.benchmarks.graph_baseline import panel
from axonmill.compilers.node_error import accumulation
from axonmill.compilers.capture_drift import rank_forward


def generate(root, name, checkpoint):
    cases = panel(checkpoint, 42)[6:]
    program = torch.export.load(root / name / 'decoder.pt2').module().cuda()
    prompts = [list(p) for _, p in cases]
    with accumulation(('cublas', False, True)) as settings:
        for _ in range(16):
            scores = rank_forward(program, prompts, 640)
            for p, row in zip(prompts, scores, strict=True):
                p.append(row[0][0])
    samples = [dict(case=i, length=n, ids=p[n:]) for i, ((n, _), p)
               in enumerate(zip(cases, prompts, strict=True), 6)]
    return dict(settings=settings, samples=samples)


if __name__ == '__main__':
    root, smol, qwen = map(Path, sys.argv[1:])
    for name, checkpoint in [('smol', smol), ('qwen', qwen)]:
        result = generate(root, name + '-src', checkpoint)
        (root / (name + '-generations.json')).write_text(json.dumps(result))
