"""Compare incremental prompts and one-ID continuations with uninterrupted decoding."""
import json
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory
from statistics import median
import sys
from time import perf_counter_ns

from builders.graph.batch import sha
from builders.graph.wire import channel, receive


def send(proc, request):
    proc.stdin.write(json.dumps(request).encode() + b"\n")
    proc.stdin.flush()
    return receive(proc)


def run(host, deployment, expected):
    prompt = [i % 251 + 1 for i in range(512)]
    times = []
    with channel([host, "stream", deployment/"deploy.json", "--reuse", "--turns", "16"]) as proc:
        def start(ids, count, **options):
            return send(proc, dict(id="sample", model="graph", task="forward",
                                   input=dict(token_ids=ids, max_new_tokens=count, **options)))

        whole = start(prompt, 32)[0]["ok"]["token_ids"]
        assert len(whole) == 32 and (expected is None or whole == expected)
        # Keep prompt turn shapes identical for the uninterrupted control.
        reference = start(prompt, 32, prefill_rows=16)[0]["ok"]["token_ids"]
        row, _ = start(prompt[:16], 32, more_prompt=True, prefill_rows=16)
        for i in range(1, 32):
            assert row["partial"] == {"accepted_tokens": 16*i}
            row, _ = send(proc, dict(sequence=i-1, end=i == 31,
                                     data=dict(token_ids=prompt[16*i:16*(i+1)])))
        assert row["ok"]["token_ids"] == reference
        for trial in range(10):
            row, stamp = start(prompt, 1, stream_delta=True, more_generation=True)
            begin = perf_counter_ns()
            for i in range(31):
                assert row["partial"] == {"position": len(prompt)+i, "token_ids": whole[i:i+1]}
                row, stamp = send(proc, dict(sequence=i, end=i == 30, data=dict(max_new_tokens=1)))
            assert row["ok"]["token_ids"] == whole[-1:]
            if trial >= 2:
                times.append(stamp-begin)
    return dict(ids=whole, segmented=reference, next31_ns=times)


if __name__ == "__main__":
    host, old, new, root = map(Path, sys.argv[1:])
    for name in ("smol", "qwen"):
        result = dict(host=sha(host), old=sha(old), new=sha(new), runs=[])
        expected = segments = None
        for fmt, order in (("onnx", [old, new]), ("pt2", [new, old])):
            folder = root/(name+"-"+fmt)
            with TemporaryDirectory(dir=root) as tmp:
                staged = Path(tmp)
                (staged/"package").mkdir()
                for file in ["deploy.json", "package/muxrt_model.json", "package/weights.bin"]:
                    (staged/file).hardlink_to(folder/file)
                for binary in order:
                    copy(binary, staged/"package/worker")
                    data = run(host, staged, expected)
                    assert segments is None or segments == data["segmented"]
                    expected, segments = data["ids"], data["segmented"]
                    label = "new" if binary == new else "old"
                    result["runs"].append(dict(format=fmt, worker=label, **data))
                    print(name, fmt, label, median(data["next31_ns"])/1e6, flush=True)
        (root/(name+"-stream.json")).write_text(json.dumps(result, indent=2)+"\n")
