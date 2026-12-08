"""Exercise the same release tokenizer through ordinary requests and the batch entry."""
import argparse
import json
import os
from pathlib import Path
import sys


def check(package):
    target = json.loads((package / "muxrt_model.json").read_bytes())["targets"]["cuda"]
    options = {k: str(package / v.removeprefix("@release/")) if isinstance(v, str) and v.startswith("@release/") else v
               for k, v in target["worker_options"].items()}
    device = "cuda:" + os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    options["stage_entrypoints"] = target["stage_entrypoints"]
    plan = dict(compute=[device], tasks=["embedding"], resident_mib={device: target["resident_mib"]["$device"]},
                max_sessions=target["max_sessions"], options=options)
    sys.path[:0] = [str(package / "worker"), str(Path(__file__).resolve().parents[3] / "platform/python"),
                    str(Path(__file__).resolve().parents[3])]
    from embedding_stage_worker import load_staged

    selection = {stage: {slot: v["provider"] for slot, v in slots.items()}
                 for stage, slots in target["stage_composition"]["stages"].items()}
    backend = load_staged(dict(plan, stage_bindings=selection))
    assert "turn" not in selection["encode"]
    assert backend.bind_stages(selection) == selection
    rows = [dict(texts=["", "查询进度。"], return_usage=True), dict(texts=["Hello!"], return_usage=True)]
    def step(row):
        return backend.step(backend.open("embedding", row))["output"]
    expected = [step(row) for row in rows]
    expected_batch = backend.predict_batch("embedding", rows)
    calls = []
    prepare = backend.model.prepare_inputs
    def track(texts):
        calls.append(texts.copy())
        return prepare(texts)
    backend.model.prepare_inputs = track
    assert [step(row) for row in rows] == expected
    assert backend.predict_batch("embedding", rows) == expected_batch
    assert calls == [rows[0]["texts"], rows[1]["texts"], rows[0]["texts"] + rows[1]["texts"]]
    return dict(bindings=selection, input_groups=calls, compared_vectors=sum(len(r["vectors"]) for r in expected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args.package.resolve()), indent=2) + "\n")
