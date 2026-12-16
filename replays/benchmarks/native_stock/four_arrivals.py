"""Reissue traced first waves to the production MuxRT CLI."""
import json
from pathlib import Path
import sys

from check_four_locked import FOLDER, PANELS, dispatch_shape, four_panel, read, schedule_digest
from prefill_slice import run

MODES = {"mixed": (True, 0), "chunk": (False, 320), "plain": (False, 0)}


def arrivals(model, seed):
    panel = four_panel(model, seed)
    trace = read(FOLDER/"locked", f"{seed}-traced")
    if trace["schedule"] != schedule_digest(panel):
        raise ValueError("changed input schedule")
    return [len(dispatch_shape(group, steps)[0])
            for group, steps in zip(panel, trace["steps"], strict=True)]


if __name__ == "__main__":
    model, binary, folder = map(Path, sys.argv[1:])
    folder.mkdir()
    for seed in PANELS:
        waves = arrivals(model, seed)
        for mode, (mixed, chunk) in MODES.items():
            result = run(model, binary, slice_ms=0, staggered=True, quality=True, quality_seed=seed,
                         four=True, mixed=mixed, chunk=chunk, arrival_widths=waves)
            (folder/f"{seed}-{mode}.json").write_text(json.dumps(result)+"\n")
            print(seed, mode, flush=True)
