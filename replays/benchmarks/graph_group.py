"""Compare a resident group against isolated CLI runs through the service socket."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from builders.graph.batch import sha
from tests.harness.service import call


@contextmanager
def serving(host, deploy, *, env=None):
    with tempfile.TemporaryDirectory() as tmp:
        sock = Path(tmp)/"service.sock"
        proc = subprocess.Popen([host, "serve", deploy, sock], start_new_session=True, env=env)
        try:
            for _ in range(3000):
                if sock.exists():
                    break
                if proc.poll() is not None:
                    raise RuntimeError("service failed")
                time.sleep(.01)
            else:
                raise TimeoutError("service socket not ready")
            yield sock, proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)


def exercise(host, group, sources):
    package = group/"package"
    manifest = json.loads((package/"muxrt_model.json").read_bytes())
    tasks = manifest["tasks"]
    prompts = [dict(token_ids=list(range(1024, 1024+n)), max_new_tokens=17) for n in (32, 64)]
    mapping = json.loads((group/"mapping.json").read_bytes())["members"]
    cases = []
    for source, task in zip(sources, tasks, strict=True):
        for filename, field in (("muxrt_model.json", "manifest"), ("weights.bin", "weights"), ("worker", "worker")):
            if sha(source/"package"/filename) != mapping[task][field+"_sha256"]:
                raise ValueError("isolated reference differs from group source")
        for prompt in prompts:
            request = dict(id=str(len(cases)), model="graph", task="forward", input=prompt)
            result = subprocess.run([host, "run", source/"deploy.json"], check=True, text=True,
                                    input=json.dumps(request)+"\n", stdout=subprocess.PIPE, timeout=90)
            cases.append(dict(request=dict(request, model=manifest["model"], task=task),
                              expected=json.loads(result.stdout)["ok"]["token_ids"]))
    with serving(host, group/"deploy.json") as (sock, _):
        for bad in (dict(task="unknown"), dict(input=dict(token_ids=[-1], max_new_tokens=1))):
            if "error" not in call(sock, dict(cases[0]["request"], id="bad", **bad)):
                raise ValueError("invalid request accepted")
        with ThreadPoolExecutor(4) as clients:
            def submit(c):
                return call(sock, dict(c["request"], trace=True))
            mixed = [dict(cases[i], request=dict(cases[i]["request"], id=f"mixed-{i}"))
                     for i in (0, 3)]
            results = list(clients.map(submit, cases))
            results.extend(clients.map(submit, mixed))
            cases.extend(mixed)
        for case, response in zip(cases, results, strict=True):
            if response.get("ok", {}).get("token_ids") != case["expected"]:
                raise ValueError(str(response)[:350])
            case["actual"] = response["ok"]["token_ids"]
            case["turns"] = [e["turn"] for e in response["trace"]]
    return dict(host_sha256=sha(host), worker_sha256=sha(package/"worker"),
                manifest_sha256=sha(package/"muxrt_model.json"), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("group", type=Path)
    parser.add_argument("sources", type=Path, nargs=2)
    args = parser.parse_args()
    print(json.dumps(exercise(args.host, args.group, args.sources), indent=2))
