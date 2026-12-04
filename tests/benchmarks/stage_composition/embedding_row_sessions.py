"""Verify row order, work accounting and cancellation across reuse of one captured graph."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def check(package, body):
    meta = json.loads((package / "muxrt_model.json").read_text())
    target = meta["targets"]["cuda"]
    device = "cuda:" + os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    options = {k: str(package / v.removeprefix("@release/")) if isinstance(v, str) and v.startswith("@release/") else v
               for k, v in target["worker_options"].items()}
    plan = dict(tasks=meta["tasks"], compute=[device], resident_mib={device: target["resident_mib"]["$device"]},
                max_sessions=target["max_sessions"], options=options)
    sys.path[:0] = [str(package / "worker"), str(Path(__file__).resolve().parents[3] / "src")]
    from runtime import cooperation
    from embedding_stage_worker import load_staged

    backend = load_staged(plan)
    bindings = {stage: {name: slot["provider"] for name, slot in slots.items()}
                for stage, slots in target["stage_composition"]["stages"].items()}
    assert backend.bind_stages(bindings) == bindings
    texts = body["texts"]
    with TemporaryDirectory() as tmp, backend.torch.inference_mode():
        path = Path(tmp) / "yield"
        path.write_bytes(b"\0")
        os.environ["MUXRT_WORKER_YIELD_PAGE"] = str(path)
        cooperation.attach()
        requests = [dict(texts=texts[i:] + texts[:i], return_usage=True) for i in range(4)]
        controls = [backend.step(backend.open("embedding", row)) for row in requests]
        sessions = [backend.open("embedding", row) for row in requests]
        path.write_bytes(b"\1")
        first = [backend.step(session) for session in sessions[:3]]
        assert all(r["next_phase"] == "embedding" and r["work"]["count"] == options["row_shape"][0] for r in first)
        sessions[1].close()
        path.write_bytes(b"\0")
        receipts = []
        for i in (3, 2, 0):
            result = backend.step(sessions[i])
            assert result["output"] == controls[i]["output"]
            turns = [result] if i == 3 else [first[i], result]
            assert sum(r["tokens"] for r in turns) == result["output"]["usage"]["input_tokens"]
            assert sum(r["work"]["count"] for r in turns) == len(texts)
            receipts.append(dict(session=i, rows=len(result["output"]["vectors"]),
                                 turn_rows=[r["work"]["count"] for r in turns], tokens=result["output"]["usage"]["input_tokens"]))
            sessions[i].close()
        return dict(bindings=bindings, cancelled=1, checked=receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "input", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args.package.resolve(), json.loads(args.input.read_text())), indent=2)+"\n")
