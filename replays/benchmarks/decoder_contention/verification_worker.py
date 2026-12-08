"""Capture completed CUDA graph intervals and verifier calls in a diagnostic worker."""

import json
from pathlib import Path
import runpy
import sys


def main():
    entry, recording, output = map(Path, sys.argv[1:4])
    timing = sys.argv[4:] == ["--graph-timing"]
    sys.path[:0] = [str(entry.parent), str(entry.parents[1])]
    from plugins.llm.decoding import verification

    if timing:
        import torch
        from weakref import WeakKeyDictionary
        labels = WeakKeyDictionary()
        pending = []
        replay = torch.cuda.CUDAGraph.replay

        def measured(graph):
            if not recording.exists():
                return replay(graph)
            if graph not in labels:
                frame = sys._getframe(1)
                names = []
                for _ in range(3):
                    if frame is None:
                        break
                    names.append(Path(frame.f_code.co_filename).name + ":" + frame.f_code.co_qualname)
                    frame = frame.f_back
                labels[graph] = names
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = replay(graph)
            end.record()
            pending.append((labels[graph], start, end))
            return result

        torch.cuda.CUDAGraph.replay = measured

    def observe(operation):
        original = getattr(verification, operation)
        def call(*args):
            result = original(*args)
            if recording.exists():
                if timing:
                    ready, waiting = [], []
                    for label, start, end in pending:
                        if end.query():
                            ready.append((label, start.elapsed_time(end)))
                        else:
                            waiting.append((label, start, end))
                    pending[:] = waiting
                    with output.with_suffix(".graphs").open("a") as stream:
                        stream.write(json.dumps(ready) + "\n")
                with output.open("a") as stream:
                    stream.write(json.dumps([operation, list(args[:-1]) + [sorted(args[-1])], result]) + "\n")
            return result
        setattr(verification, operation, call)

    for operation in ("greedy_commit", "greedy_tree_commit"):
        observe(operation)
    sys.argv = [str(entry)]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
