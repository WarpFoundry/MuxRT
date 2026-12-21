"""Check a graph_sessions report against the captured module and its paired imports."""
import json
from pathlib import Path
import sys

import torch

from branch import Branch


@torch.no_grad()
def check(report, receipt):
    torch.manual_seed(37)
    model = Branch().bfloat16().eval()
    if report["host_sha256"] != receipt["host_sha256"]:
        raise ValueError("different host")
    for index, length in enumerate((15, 16, 17, 31)):
        ids = torch.arange(3+index, 3+index+length)[None]
        for _ in range(18):
            result = model(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, result], dim=1)
        for name in ("onnx", "pt2"):
            row = report["imports"][name]
            if row["isolated_ids"][str(index)] != ids[0, length:].tolist():
                raise ValueError(f"source disagrees at {length} rows on {name}")
    for name in ("onnx", "pt2"):
        row = report["imports"][name]
        if (row["matched_requests"] != 4 or row["remaining"] or row["batch_size"] != 2
                or row["max_sessions"] != 3 or row["direct_stream"]["turns"] != 16
                or row["mapping_sha256"] != receipt["mappings"][name]
                or row["before"] != ["0", "1", "2"] or row["after"] != ["0", "2", "3"]):
            raise ValueError("unexpected stream or session settings")
        for field, path in (("deploy", "deploy.json"), ("manifest", "package/muxrt_model.json"),
                            ("worker", "package/worker"), ("weights", "package/weights.bin")):
            if row[field+"_sha256"] != receipt["files"][path]:
                raise ValueError(f"different {field}")
        print(name, "72 IDs match, decode steps at width two",
              sum(widths.count(2) for widths in row["decode_widths"].values()))


if __name__ == "__main__":
    check(*(json.loads(Path(p).read_bytes()) for p in sys.argv[1:]))
