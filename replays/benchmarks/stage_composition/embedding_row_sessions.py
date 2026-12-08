"""Verify row order, work accounting and cancellation across reuse of one captured graph."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def load_backend(package):
    meta = json.loads((package / "muxrt_model.json").read_text())
    target = meta["targets"]["cuda"]
    device = "cuda:" + os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    options = {k: str(package / v.removeprefix("@release/")) if isinstance(v, str) and v.startswith("@release/") else v
               for k, v in target["worker_options"].items()}
    options["stage_entrypoints"] = target.get("stage_entrypoints", {})
    plan = dict(tasks=meta["tasks"], compute=[device], resident_mib={device: target["resident_mib"]["$device"]},
                max_sessions=target["max_sessions"], options=options)
    sys.path[:0] = [str(package / "worker"), str(Path(__file__).resolve().parents[3] / "src/platform/python"),
                    str(Path(__file__).resolve().parents[3])]
    from embedding_stage_worker import load_staged

    bindings = {stage: {name: slot["provider"] for name, slot in slots.items()}
                for stage, slots in target["stage_composition"]["stages"].items()}
    backend = load_staged(dict(plan, stage_bindings=bindings))
    assert backend.bind_stages(bindings) == bindings
    return backend, bindings, options


def check(package, body, *, single_forward=False, host_result=False):
    backend, bindings, options = load_backend(package)
    from runtime import cooperation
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
        turns_by_session = [[backend.step(session)] for session in sessions]
        prepared = single_forward or host_result or bindings["encode"]["turn"] in (
            "embedding.cuda.prepared-row-turn", "embedding.cuda.prepared-input-turn", "embedding.cuda.host-delivery-turn")
        if prepared:
            for turns in turns_by_session:
                assert turns[0]["phase"] == "embedding_prepare" and turns[0]["tokens"] == 0
                assert turns[0]["work"] == {"unit": "texts", "count": 0}
        if host_result:
            for i in (0, 1, 2, 3):
                ready = backend.step(sessions[i])
                assert ready["phase"] == controls[i]["phase"] and ready["next_phase"] == "embedding_delivery"
                assert "output" not in ready and ready["work"] == controls[i]["work"]
                assert ready["tokens"] == controls[i]["tokens"]
                assert ready["telemetry"]["samples"] == controls[i]["telemetry"]["samples"]
                turns_by_session[i].append(ready)
        elif not single_forward:
            for i in (0, 2):
                if prepared:
                    turns_by_session[i].append(backend.step(sessions[i]))
                turn = turns_by_session[i][-1]
                assert turn["next_phase"] == "embedding" and turn["work"]["count"] == options["row_shape"][0]
        sessions[1].close()
        path.write_bytes(b"\0")
        receipts = []
        for i in (3, 2, 0):
            result = backend.step(sessions[i])
            assert result["output"] == controls[i]["output"]
            if host_result:
                assert result["phase"] == "embedding_delivery"
                assert result["work"] == {"unit": "texts", "count": 0} and result["tokens"] == 0
            elif single_forward:
                for field in ("phase", "tokens", "work"):
                    assert result[field] == controls[i][field]
                assert result["telemetry"]["samples"] == controls[i]["telemetry"]["samples"]
            turns = turns_by_session[i] + [result]
            assert sum(r["tokens"] for r in turns) == result["output"]["usage"]["input_tokens"]
            assert sum(r["work"]["count"] for r in turns) == len(texts)
            receipts.append(dict(session=i, rows=len(result["output"]["vectors"]),
                                 phases=[r["phase"] for r in turns], turn_rows=[r["work"]["count"] for r in turns], tokens=result["output"]["usage"]["input_tokens"]))
            sessions[i].close()
        return dict(bindings=bindings, cancelled=1, checked=receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "input", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--single-forward", action="store_true",
                        help="require a preparation boundary followed by the complete encoder result")
    parser.add_argument("--host-result", action="store_true",
                        help="hold complete host outputs across another session before delivery")
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args.package.resolve(), json.loads(args.input.read_text()), single_forward=args.single_forward, host_result=args.host_result), indent=2)+"\n")
