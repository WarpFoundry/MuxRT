"""Offline integration exercise only. Run with both source roots on PYTHONPATH."""
from pathlib import Path
import sys

import torch

from axonmill.compilers import decoder_pair
from axonmill.compilers.standard_onnx import Writer
from builders.graph.check_shared_history import SharedHistory, ForkJoin


def prepare(host, root, topology):
    root.mkdir()
    pt, on = root/"decoder.pt2", root/"decoder.onnx"
    torch.manual_seed(13)
    model = topology().eval().bfloat16()
    with torch.no_grad():
        program = torch.export.export(model, (torch.arange(64),))
        torch.export.save(program, pt)
        Writer(program).save(on, external=True)
    decoder_pair.measured(host, [pt, on], root/"race", "auto", 128, prefill_rows="auto",
                          direct_stream=dict(turns=16, cpu_placement="inherit"), require_top_scores=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    torch.set_num_threads(1)
    for topology in (SharedHistory, ForkJoin):
        prepare(root/"bin/muxrt", root/topology.__name__, topology)
