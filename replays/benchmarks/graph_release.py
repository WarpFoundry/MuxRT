"""Exercise both installed graph importers and an external planner on a decoder."""
import argparse
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile

from builders.graph.batch import sha


def outputs(lines, requests):
    replies = [json.loads(line) for line in lines.splitlines()]
    results = {}
    for reply in replies:
        key = reply["id"]
        ids = reply.get("ok", {}).get("token_ids")
        if (key in results or key not in requests or not isinstance(ids, list)
                or len(ids) != requests[key]["max_new_tokens"]
                or any(type(i) is not int or i < 0 for i in ids)):
            raise ValueError("invalid native decoder reply")
        results[key] = ids
    if results.keys() != requests.keys():
        raise ValueError("missing native decoder reply")
    return results


def stream(host, deploy, env, prompt, expected):
    """Wait for each input boundary before sending the next line."""
    command = [host, "stream", deploy, "--reuse"]
    replies = []
    with subprocess.Popen(command, cwd=deploy.parent, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        def exchange(message, reply):
            print(json.dumps(message), file=proc.stdin, flush=True)
            if not select.select([proc.stdout], [], [], 60)[0]:
                raise TimeoutError("stream did not flush a reply")
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"stream closed before reply, exit {proc.wait(timeout=5)}")
            actual = json.loads(line)
            replies.append(actual)
            if json.dumps(actual, sort_keys=True) != json.dumps(reply, sort_keys=True):
                raise ValueError("streamed result differs from service")

        def start(**data):
            return dict(id="stream", model="graph", task="forward", input=data)

        count = len(expected)
        final = dict(ok=dict(token_ids=expected))
        try:
            if count > 1:
                exchange(start(token_ids=prompt, max_new_tokens=1, more_generation=True),
                         dict(partial=dict(position=len(prompt), token_ids=expected[:1])))
                exchange(dict(sequence=0, end=True, data=dict(max_new_tokens=count-1)), final)
            if len(prompt) > 1:
                exchange(start(token_ids=prompt[:1], max_new_tokens=count, more_prompt=True),
                         dict(partial=dict(accepted_tokens=1)))
                exchange(dict(sequence=0, end=True, data=dict(token_ids=prompt[1:])), final)
            exchange(start(token_ids=prompt, max_new_tokens=count), final)
            proc.stdin.close()
            if proc.wait(timeout=30) or proc.stdout.read():
                raise ValueError("unexpected stream termination")
        finally:
            if proc.poll() is None:
                proc.kill()
    return replies


def verify(host, planner, sources, prompt, count, *, diffusion=None, feedback=False, strategy=None, pipeline=None):
    if sum(map(bool, (strategy, feedback, pipeline))) > 1:
        raise ValueError("choose one strategy")
    if set(sources) != {"onnx", "pt2"}:
        raise ValueError("both decoder exports required")
    if not prompt or min(prompt) < 0 or count < 1:
        raise ValueError("invalid prompt or output length")
    requests = {name: dict(token_ids=prompt, max_new_tokens=count) for name in ("first", "repeat")}
    data = "".join(json.dumps(dict(id=k, model="graph", task="forward", input=v))+"\n"
                   for k, v in requests.items())
    source_hashes = {fmt: sha(path) for fmt, path in sources.items()}
    report = dict(host_sha256=sha(host), planner_sha256=sha(planner), inputs=requests, imports={})
    if strategy:
        strategy = strategy.resolve(strict=True)
        report["strategy_sha256"] = sha(strategy)
    if pipeline:
        pipeline = [path.resolve(strict=True) for path in pipeline]
        report["pipeline_sha256"] = list(map(sha, pipeline))
    with tempfile.TemporaryDirectory(prefix="graph-release-") as tmp:
        root = Path(tmp)
        env = dict(os.environ, MUXRT_CACHE=str(root/"cache"), CUDA_CACHE_PATH=str(root/"cuda"),
                   TRITON_CACHE_DIR=str(root/"triton"), TORCHINDUCTOR_CACHE_DIR=str(root/"inductor"),
                   TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1")
        for fmt, source in sources.items():
            package = root/fmt
            plan = package/"prefix-plan.json"
            command = [planner, "decoder-v1", "--muxrt", host, "--graph", source, "--output", package]
            if feedback:
                command.append("--feedback")
            if strategy:
                command.extend(["--propose-with", strategy, "--search-with", strategy, "--select-with", strategy])
            if pipeline:
                command.extend(["--pipeline", *pipeline])
            subprocess.run(command, check=True, cwd=root, env=env, stdout=subprocess.DEVNULL)
            if pipeline and list(map(sha, pipeline)) != report["pipeline_sha256"]:
                raise ValueError("pipeline changed during replay")
            if strategy and sha(strategy) != report["strategy_sha256"]:
                raise ValueError("strategy changed during replay")
            if sha(planner) != report["planner_sha256"]:
                raise ValueError("optimizer changed during replay")
            if sha(host) != report["host_sha256"] or sha(source) != source_hashes[fmt]:
                raise ValueError("host or source changed during import")
            files = package/"package"
            report["imports"][fmt] = dict(source_sha256=source_hashes[fmt], plan_sha256=sha(plan),
                                          worker_sha256=sha(files/"worker"),
                                          weights_sha256=sha(files/"weights.bin"),
                                          manifest_sha256=sha(files/"muxrt_model.json"))
            weights = report["imports"][fmt]["weights_sha256"]
            if json.loads(plan.read_bytes()).get("weights_sha256") != weights:
                raise ValueError("plan does not match deployed weights")
            if feedback or strategy or pipeline:
                choice = json.loads((package/"plan-choice.json").read_bytes())
                if choice.get("weights_sha256") != weights:
                    raise ValueError("choice does not match deployed weights")
                report["imports"][fmt]["choice"] = choice
        imports = report["imports"]
        if imports["onnx"]["worker_sha256"] != imports["pt2"]["worker_sha256"]:
            raise ValueError("different worker builds")
        report["matching_artifacts"] = {key: imports["onnx"][key] == imports["pt2"][key]
                                        for key in ("weights_sha256", "plan_sha256", "manifest_sha256")}
        if not report["matching_artifacts"]["weights_sha256"]:
            raise ValueError("different deployed weights across imports")
        # Only native executables are placed on PATH during deployment.
        binary = root/"bin"
        binary.mkdir()
        for file in (host, host.with_name("muxrt-cuda-probe")):
            shutil.copy2(file, binary/file.name)
        runtime = {k: v for k, v in env.items() if not k.startswith(("PYTHON", "AXONMILL"))}
        runtime["PATH"] = str(binary)
        expected = None
        for fmt, row in report["imports"].items():
            runtime["MUXRT_CACHE"] = str(root/("runtime-"+fmt))
            files = root/fmt/"package"
            for key, path in (("weights", "weights.bin"), ("manifest", "muxrt_model.json"), ("worker", "worker")):
                if sha(files/path) != row[key+"_sha256"]:
                    raise ValueError("package changed after import")
            run = subprocess.run([binary/host.name, "run", root/fmt/"deploy.json"], cwd=root,
                                 env=runtime, input=data, capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(f"{fmt} failed with exit {run.returncode}: {run.stderr}")
            ids = outputs(run.stdout, requests)
            if ids["first"] != ids["repeat"] or (expected is not None and expected != ids):
                raise ValueError("generation changed across requests or importers")
            expected = ids
            row["outputs"] = ids
            row["stream"] = stream(binary/host.name, root/fmt/"deploy.json", runtime, prompt, ids["first"])
            if diffusion:
                from .graph_mixed import exercise
                row["mixed"] = exercise(binary/host.name, root/fmt, diffusion/("joint-"+fmt),
                                        runtime, requests["first"], ids["first"], diffusion/"diffusion.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "planner", "onnx", "pt2"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prompt", type=int, nargs="+", default=[1, 8, 15])
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--diffusion", type=Path, help="directory containing matching DDPM plans and reference")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--feedback", action="store_true")
    mode.add_argument("--strategy", type=Path)
    mode.add_argument("--pipeline", nargs="+", type=Path)
    args = parser.parse_args()
    sources = {name: getattr(args, name).resolve() for name in ("onnx", "pt2")}
    print(json.dumps(verify(args.host.resolve(), args.planner.resolve(), sources, args.prompt, args.count,
                            diffusion=args.diffusion, feedback=args.feedback, strategy=args.strategy,
                            pipeline=args.pipeline), indent=2))
