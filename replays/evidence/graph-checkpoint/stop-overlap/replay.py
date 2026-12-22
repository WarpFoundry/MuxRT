"""Measure direct commands with an active stop set and verify exact stop boundaries."""
from pathlib import Path
import json
import sys
from statistics import median
from tempfile import TemporaryDirectory

from builders.graph.wire import channel, receive
from replays.benchmarks.graph_baseline import digest, panel


def send(proc, packet):
    proc.stdin.write(json.dumps(packet).encode()+b"\n")
    proc.stdin.flush()
    return receive(proc)


def start(proc, prompt, n, stops, **kw):
    return send(proc, dict(id="sample", model="graph", task="forward",
                          input=dict(token_ids=prompt, max_new_tokens=n, stop_ids=stops, **kw)))


def extend(proc, n):
    return send(proc, dict(sequence=0, end=True, data=dict(max_new_tokens=n)))


def replay(host, folder, binary, cases):
    eos = json.loads((folder/"text.json").read_bytes())["eos_token_ids"]
    assert eos
    with TemporaryDirectory(dir=folder.parent) as tmp:
        root = Path(tmp)
        (root/"package").mkdir()
        for path in ("deploy.json", "package/muxrt_model.json", "package/weights.bin"):
            (root/path).hardlink_to(folder/path)
        (root/"package/worker").hardlink_to(binary)
        with channel([host, "stream", root/"deploy.json", "--reuse"]) as proc:
            def whole(prompt, n, stops):
                reply, _ = start(proc, prompt, n, stops)
                return reply["ok"]["token_ids"]
            # Choose reachable stop IDs at different positions from the unstopped run.
            prompt = cases[0][1]
            sequence = whole(prompt, 36, [])
            assert len(sequence) == 36
            positions = []
            for i, token in enumerate(sequence):
                if token in sequence[:i]:
                    continue
                stops = [sequence[-1], token] if sequence[-1] not in sequence[:i] else [token]
                assert whole(prompt, 36, stops) == sequence[:i+1]
                if i:
                    for delta in (False, True):
                        first, _ = start(proc, prompt, 1, stops, more_generation=True, stream_delta=delta)
                        assert first["partial"]["token_ids"] == sequence[:1]
                        final, _ = extend(proc, 35)
                        assert final["ok"]["token_ids"] == sequence[int(delta):i+1]
                positions.append(i+1)
            assert len(positions) >= 3 and whole(prompt, 36, []) == sequence
            samples = []
            for mode, stops in [("eos", eos), ("fixed", [])]:
                for index, (length, ids) in enumerate(cases):
                    first, stamp = start(proc, ids, 1, stops, more_generation=True)
                    if "partial" in first:
                        final, end = extend(proc, 15)
                        result = final["ok"]["token_ids"]
                        assert first["partial"]["token_ids"] == result[:1]
                    else:
                        result, end = first["ok"]["token_ids"], stamp
                    assert not set(result[:-1]).intersection(stops)
                    assert len(result) == 16 or result[-1] in stops
                    if index >= 6:
                        samples.append(dict(mode=mode, length=length, ids=result, next_ms=(end-stamp)/1e6))
            for a, b in zip(samples[:24], samples[24:], strict=True):
                assert a["ids"] == b["ids"][:len(a["ids"])]
        with channel([host, "stream", root/"deploy.json", "--reuse", "--turns", "2"]) as proc:
            # Third token ends exactly at the end of the first two-turn command.
            assert 3 in positions and whole(prompt, 36, [sequence[2]]) == sequence[:3]
            assert whole(prompt, 36, []) == sequence
    return dict(worker=digest(binary), eos=eos, sequence=sequence, positions=positions,
                manifest=digest(folder/"package/muxrt_model.json"), samples=samples)


if __name__ == "__main__":
    host, old, new, root, smol, qwen = map(Path, sys.argv[1:])
    for name, checkpoint in [("smol", smol), ("qwen", qwen)]:
        cases = panel(checkpoint, 42)
        records = {}
        for fmt, order in [("onnx", [old, new]), ("pt2", [new, old])]:
            for worker in order:
                key = fmt + ("-new" if worker == new else "-old")
                row = replay(host, root/name/fmt, worker, cases)
                if records:
                    control = records["onnx-old"]
                    for field in ("manifest", "positions", "sequence"):
                        assert row[field] == control[field]
                    assert [s["ids"] for s in row["samples"]] == [s["ids"] for s in control["samples"]]
                records[key] = row
                print(name, key, len(row["positions"]), [round(median(s["next_ms"] for s in row["samples"]
                      if s["mode"] == "eos" and s["length"] == n and len(s["ids"]) == 16), 3) for n in (16,128,512)], flush=True)
        (root/(name+"-stop.json")).write_text(json.dumps(dict(host=digest(host), runs=records), indent=2)+"\n")
