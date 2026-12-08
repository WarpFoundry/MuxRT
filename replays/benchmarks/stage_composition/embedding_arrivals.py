"""Replay decisions during a long embedding request, retaining actual device turn timestamps."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from replays.benchmarks.decoder_contention.replay import stage_decision
from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


def compare(actual, expected):
    assert actual["usage"] == expected["usage"]
    return max(abs(x-y) for a,b in zip(actual["vectors"], expected["vectors"], strict=True)
               for x,y in zip(a,b,strict=True))


def run(args, package, reference):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = {"models": [dict(path=str(package.resolve()), outside_pool_mib=192),
                             dict(path=str(stage_decision(root)), outside_pool_mib=768)]}
        env = dict(os.environ, MUXRT_POLICY="interactive", MUXRT_COOPERATIVE_YIELD="1",
                   MUXRT_MODEL_PYTHON=str(args.worker.resolve()), MUXRT_CACHE=str(root/"cache"),
                   MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"), OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
        with measured_service(root, config, env, binary=args.binary.resolve()) as (sock, digest):
            body = json.loads(args.input.read_text())
            embed = dict(model="bge-small-zh-v1.5", task="embedding", input=body, trace=True)
            urgent = dict(model="decision-probe", task="decision", trace=True, priority=8,
                          input=dict(features=[0., 1.]))
            initial = call(sock, dict(embed, id="encode"))
            expected = initial["ok"]
            decision = call(sock, dict(urgent, id="decide"))
            # Compare against the original package at the threshold, on partially
            # filled graphs, on eager fallback, and on the actual contention load.
            cases = [body["texts"], body["texts"][::-1], ["中"*254]*8, ["中"*253]*8,
                     ["中"*341]*7, ["中"*352]*8, ["短句"], ["中"*510]*8]
            outputs = []
            for i, texts in enumerate(cases):
                reply = call(sock, dict(embed, id=f"case-{i}", input=dict(texts=texts, return_usage=True)))
                outputs.append(reply["ok"])
            errors = [compare(out, ref) for out, ref in zip(outputs, reference or outputs, strict=True)]
            assert max(errors) <= 1e-6, errors
            rows = []
            offsets = args.offset_ms
            for repeat in range(args.repeats):
                for pos, delay in enumerate(offsets if repeat % 2 == 0 else reversed(offsets)):
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(30)
                        client.connect(str(sock))
                        client.sendall(json.dumps(dict(submit=dict(embed, id=f"e-{repeat}-{pos}"))).encode()+b"\n")
                        with client.makefile() as stream:
                            assert json.loads(stream.readline())["accepted"]
                            accepted = monotonic()
                            sleep(delay/1000)
                            start = monotonic()
                            peer = call(sock, dict(urgent, id=f"d-{repeat}-{pos}"))
                            peer_ms = (monotonic()-start)*1000
                            out = json.loads(stream.readline())
                    assert out["ok"] == expected and peer["ok"] == decision["ok"]
                    tick, = peer["trace"]
                    turns = [(x["dispatch_us"], x["finish_us"]) for x in out["trace"]]
                    rows.append(dict(repeat=repeat, delay_ms=delay, actual_offset_ms=1000*(start-accepted),
                                     decision_ms=peer_ms, decision_queue_ms=peer["first_dispatch_ms"],
                                     decision_turn=[tick["dispatch_us"], tick["finish_us"]],
                                     embedding_ms=out["elapsed_ms"], embedding_turns=turns,
                                     embedding_phases=[t["phase"] for t in out["trace"]]))
            instances=call(sock, {"instances":True})["instances"]
            return outputs, dict(controller_sha256=digest, input_sha256=sha256(args.input.read_bytes()).hexdigest(),
                                 plan=initial["plan"], bindings=instances[initial["plan"]]["load_report"]["stage_bindings"],
                                 grants=[instances[r["plan"]]["load_report"]["fixed_memory"]["reserved_mib"]
                                         for r in (initial, decision)], max_abs_error=errors, samples=rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("control","candidate","worker","binary","input","output"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--repeats",type=int,default=4)
    parser.add_argument("--offset-ms", type=float, nargs="+", default=(1, 5, 3, 7, 2, 6, 4, 8),
                        help="delays from embedding acceptance to foreground submission")
    args=parser.parse_args()
    if any(not 0 <= ms < float("inf") for ms in args.offset_ms):
        parser.error("offsets must be finite and nonnegative")
    reference=None
    starts=[]
    for arm in ("control","candidate","candidate","control"):
        outputs,row=run(args,getattr(args,arm),reference)
        if reference is None:
            reference=outputs
        else:
            assert row["grants"]==starts[0]["grants"]
        starts.append(dict(arm=arm,**row))
    args.output.write_text(json.dumps(starts,indent=2)+"\n")
