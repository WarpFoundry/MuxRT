"""Only apply to a disposable source tree for the two frozen native plans."""
import sys
from pathlib import Path

root = Path(sys.argv[1])/"extensions/graph-cuda"
for name, before, after in [
    ("worker.cu", "f.position>=prompt_size(f.request)",
     "(f.position>=prompt_size(f.request) || (f.position==0 && spec.shape()[0]==prompt_size(f.request)))"),
    ("decode_graph.cuh", "spec.shape()[0]!=1 || args.empty()", "args.empty()"),
]:
    path = root/name
    text = path.read_text()
    assert text.count(before) == 1
    path.write_text(text.replace(before, after))
