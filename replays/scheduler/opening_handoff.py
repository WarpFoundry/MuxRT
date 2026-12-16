"""Compare cooperative turn widths before and after a calibrated first result."""
import json
import os
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.harness.package_checkpoints import serve
from tests.harness.service import call
from tests.runtime.delayed_worker_reply import wait_file


def run(binary):
    worker = Path(__file__).resolve().with_name("replica_yield.py")
    plugin = dict(program=sys.executable, args=[str(worker), "--worker"])
    device = "cuda:0"
    plans = [dict(id=name, model=name, tasks=["compute"], plugin="counter",
                  compute=[device], resident_mib={device: 128}, session_mib={device: 1},
                  work_mib={device: 1}, max_sessions=4, step_batch={"compute": 4},
                  open_batch=["compute"], open_batch_limit={"compute": 2},
                  open_batch_expand={"compute": dict(pointer="/items", min_items=2, max_items=3)},
                  opening_slack_us={"compute": 0}) for name in ("owner", "peer")]
    catalog = dict(version=1, devices={device: 4096}, plugins={"counter": plugin}, plans=plans)
    env = dict(os.environ, MUXRT_COOPERATIVE_YIELD="1", MUXRT_POLICY="interactive")

    def job(name, ident, steps=1, **features):
        return dict(model=name, task="compute", id=ident, trace=True,
                    input=dict(items=[1, 2], steps=steps, **features))

    results = {}
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
        root = Path(tmp)
        with serve(root, catalog, env, binary=binary) as sock:
            for name in ("owner", "peer"):
                assert call(sock, job(name, name))["ok"]["value"] == 1
            for tokens in (0, 1):
                tag = str(tokens)
                request = job("owner", "back"+tag, 8, gate=tag, first_tokens=tokens)
                back = pool.submit(call, sock, request)
                wait_file(root / ("boundary-"+tag), 15)
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(20)
                    client.connect(str(sock))
                    submit = {"submit": job("peer", "front"+tag)}
                    client.sendall(json.dumps(submit).encode() + b"\n")
                    with client.makefile() as stream:
                        assert json.loads(stream.readline())["accepted"]
                        (root / ("admitted-"+tag)).touch()
                        peer = json.loads(stream.readline())
                owner = back.result()
                assert peer["ok"]["value"] == 1 and owner["ok"]["value"] == 8
                results[tag] = dict(turns=owner["ok"]["turns"],
                                    peer_before_finish=peer["trace"][0]["turn"] < owner["trace"][-1]["turn"])
    return results


if __name__ == "__main__":
    before, after, path = map(Path, sys.argv[1:])
    results = dict(before=run(before.resolve()), after=run(after.resolve()))
    path.write_text(json.dumps(results, indent=2) + "\n")
    full = dict(turns=[8], peer_before_finish=False)
    assert results["before"] == {"0": full, "1": full}
    assert results["after"] == {"0": full, "1": dict(turns=[1, 7], peer_before_finish=True)}
