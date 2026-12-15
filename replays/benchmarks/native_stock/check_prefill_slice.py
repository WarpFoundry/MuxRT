"""Compare staggered prefill and decode at a fixed step grant."""
import json
from statistics import median

from check_long_prefill import ANCHORS, read
from prefill_slice import inputs

ROOT = ANCHORS.parent/"prefill-slice"
WORKERS = {
    "old": "397f6c3d3918d2427fe932f5ce651c289f1de57b8a399f9f4491c5d792f6aa7e",
    "host": "0dadbf8d973ffdd7afa66e0ba88446da662ad34ad1bb4ed72a7a1994c7c69a80",
    "final": "34403be8a2ba4e551899367334c70ea71d82f2bb0e88829f9c784c8257a63cf4",
}


def events(row, prompt, count, *, max_width=2):
    previous = row["accepted"]
    times = []
    layer = 0
    for phase, tokens, width, start, end, completed, cached in row["trace"]:
        if not (previous <= start < end and 1 <= width <= max_width):
            raise ValueError("invalid event timeline")
        previous = end
        if phase == "prefill_layers":
            if tokens or times or cached or not layer < completed < 36:
                raise ValueError("invalid paused prefill")
            layer = completed
        else:
            if (phase != ("decode" if times else "prefill")
                    or tokens != 1 or cached != prompt+len(times)):
                raise ValueError("invalid token progress")
            times.append(end)
    if len(times) != count or len(row["tokens"]) != count:
        raise ValueError("incomplete generation")
    return times


def check(mode):
    anchor = read(ANCHORS.parent/"long-grid", mode+"-native-group")
    tokenizer = anchor["files"]["tokenizer.json"]
    control = read(ROOT, mode+"-old")
    expected = [r["tokens"] for r in control["trials"][0]]
    results = {}
    for name, worker in WORKERS.items():
        run = read(ROOT, mode+"-"+name)
        if (run["worker"] != worker or run["device"] != control["device"]
                or run["resident"] != anchor["device_resident_mib"] or run["layout"] != anchor["resident_layout"]
                or run["slice_ms"] != 16 or run["tokenizer"] != tokenizer or run["prompts"] != inputs(tokenizer)
                or len(run["trials"]) != 5):
            raise ValueError("changed replay configuration")
        samples = []
        for i, (a, b) in enumerate(run["trials"]):
            if [a["id"], b["id"]] != [2*i+1, 2*i+2] or [a["tokens"], b["tokens"]] != expected:
                raise ValueError("continuations changed")
            ongoing = events(a, 32, 48)
            incoming = events(b, 960, 8)
            if not ongoing[0] < b["accepted"] < incoming[0] < ongoing[-1]:
                raise ValueError("requests did not overlap during decode")
            stops = len(b["trace"])-8
            if (name == "old") != (stops == 0):
                raise ValueError("unexpected pause count")
            first = b["trace"][0][3]
            during = sum(first < t < incoming[0] for t in ongoing)
            if stops and not during:
                raise ValueError("paused without making competing progress")
            samples.append(dict(max_gap_ms=max(y-x for x,y in zip(ongoing, ongoing[1:]))/1000,
                                incoming_first_ms=(incoming[0]-b["accepted"])/1000,
                                ongoing_total_ms=(ongoing[-1]-a["accepted"])/1000,
                                incoming_work_ms=sum(t[4]-t[3] for t in b["trace"][:stops+1])/1000,
                                pauses=stops, competing_tokens=during))
        results[name] = {k: median(s[k] for s in samples) for k in samples[0]}
    return results


if __name__ == "__main__":
    print(json.dumps({mode: check(mode) for mode in ("bf16", "nvfp4")}, indent=2))
