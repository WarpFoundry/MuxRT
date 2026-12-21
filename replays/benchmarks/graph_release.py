"""Exercise both installed graph importers and an external planner on a decoder."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from builders.graph.batch import sha
from builders.graph.wire import channel, receive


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
    replies, replay = [], []
    with channel(command, cwd=deploy.parent, env=env) as proc:
        def exchange(message, reply, *, replay_step=None):
            proc.stdin.write((json.dumps(message)+"\n").encode())
            proc.stdin.flush()
            actual, _ = receive(proc, 60)
            if replay_step is None:
                replies.append(actual)
            else:
                replay.append(dict(step=replay_step, reply=actual))
            if json.dumps(actual, sort_keys=True) != json.dumps(reply, sort_keys=True):
                raise ValueError("streamed result differs from service")

        def start(**data):
            return dict(id="stream", model="graph", task="forward", input=data)

        count = len(expected)
        final = dict(ok=dict(token_ids=expected))
        if count > 1:
            exchange(start(token_ids=prompt, max_new_tokens=1, more_generation=True),
                     dict(partial=dict(position=len(prompt), token_ids=expected[:1])))
            exchange(dict(sequence=0, end=True, data=dict(max_new_tokens=count-1)), final)
        if len(prompt) > 1:
            exchange(start(token_ids=prompt[:1], max_new_tokens=count, more_prompt=True),
                     dict(partial=dict(accepted_tokens=1)))
            exchange(dict(sequence=0, end=True, data=dict(token_ids=prompt[1:])), final)
        # Rebuild each decode history as a new request in the same worker.
        # A stale session or an incorrect KV cursor can survive a simple repeat.
        for step in range(1, count):
            exchange(start(token_ids=prompt+expected[:step], max_new_tokens=1),
                     dict(ok=dict(token_ids=[expected[step]])), replay_step=step)
        exchange(start(token_ids=prompt, max_new_tokens=count), final)
    return replies, replay


def check_pair(root, report):
    """Recompute both installed file sets before running a prebuilt decoder pair."""
    receipt = json.loads((root/"pair.json").read_bytes())
    planned = receipt["planned_from"]
    imports = report["imports"]
    if planned not in imports or (root/"onnx").samefile(root/"pt2"):
        raise ValueError("expected two independent decoder packages")
    mappings = {fmt: row["mapping_sha256"] for fmt, row in imports.items()}
    sources = {fmt: row["source_sha256"] for fmt, row in imports.items()}
    if len(set(mappings.values())) != 2 or len(set(sources.values())) != 2:
        raise ValueError("independent source and mapping evidence required")
    for fmt, row in imports.items():
        files = {"package/worker": row["worker_sha256"], "package/weights.bin": row["weights_sha256"],
                 "package/muxrt_model.json": row["manifest_sha256"], "prefix-plan.json": row["plan_sha256"],
                 "deploy.json": row["deploy_sha256"]}
        expected = dict(schema="decoder-pair-v1", planned_from=planned, sources=sources,
                        host_sha256=report["host_sha256"], planner_sha256=report["planner_sha256"],
                        files=files, mappings=mappings)
        if receipt != expected:
            raise ValueError(f"{fmt} decoder pair receipt mismatch")
    return receipt


def verify(host, planner, sources, prompt, count, *, runtime_host=None, diffusion=None, feedback=False, strategy=None, pipeline=None, pair=None):
    if pair and (strategy or feedback or pipeline or diffusion):
        raise ValueError("prebuilt decoder replay cannot run a planner strategy or mixed suite")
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
        packages = pair.resolve(strict=True) if pair else root
        for fmt, source in sources.items():
            package = packages/fmt
            plan = package/"prefix-plan.json"
            if not pair:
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
            if pair:
                report["imports"][fmt].update(mapping_sha256=sha(package/"mapping.json"),
                                               deploy_sha256=sha(package/"deploy.json"))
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
        if pair:
            report["paired_import"] = check_pair(packages, report)
        # Only native executables are placed on PATH during deployment.
        binary = root/"bin"
        binary.mkdir()
        executable = runtime_host or host
        for file in (executable, executable.with_name("muxrt-cuda-probe")):
            shutil.copy2(file, binary/file.name)
        deployed_host = binary/executable.name
        if runtime_host:
            report["import_host_sha256"] = report["host_sha256"]
            report["host_sha256"] = sha(deployed_host)
            report["probe_sha256"] = sha(binary/"muxrt-cuda-probe")
        runtime = {k: v for k, v in env.items() if not k.startswith(("PYTHON", "AXONMILL"))}
        runtime["PATH"] = str(binary)
        expected = None
        for fmt, row in report["imports"].items():
            runtime["MUXRT_CACHE"] = str(root/("runtime-"+fmt))
            files = packages/fmt/"package"
            for key, path in (("weights", "weights.bin"), ("manifest", "muxrt_model.json"), ("worker", "worker")):
                if sha(files/path) != row[key+"_sha256"]:
                    raise ValueError("package changed after import")
            if pair and sha(packages/fmt/"deploy.json") != report["paired_import"]["files"]["deploy.json"]:
                raise ValueError("deployment changed before replay")
            run = subprocess.run([deployed_host, "run", packages/fmt/"deploy.json"], cwd=root,
                                 env=runtime, input=data, capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(f"{fmt} failed with exit {run.returncode}: {run.stderr}")
            ids = outputs(run.stdout, requests)
            if ids["first"] != ids["repeat"] or (expected is not None and expected != ids):
                raise ValueError("generation changed across requests or importers")
            expected = ids
            row["outputs"] = ids
            row["stream"], row["prefix_replay"] = stream(
                deployed_host, packages/fmt/"deploy.json", runtime, prompt, ids["first"])
            if diffusion:
                from .graph_mixed import exercise
                row["mixed"] = exercise(deployed_host, root/fmt, diffusion/("joint-"+fmt),
                                        runtime, requests["first"], ids["first"], diffusion/"diffusion.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "planner", "onnx", "pt2"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prompt", type=int, nargs="+", default=[1, 8, 15])
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--pair", type=Path, help="verify existing paired imports without rebuilding")
    parser.add_argument("--runtime-host", type=Path, help="serve both tasks with a separate native installation")
    parser.add_argument("--diffusion", type=Path, help="directory containing matching DDPM plans and reference")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--feedback", action="store_true")
    mode.add_argument("--strategy", type=Path)
    mode.add_argument("--pipeline", nargs="+", type=Path)
    args = parser.parse_args()
    sources = {name: getattr(args, name).resolve() for name in ("onnx", "pt2")}
    print(json.dumps(verify(args.host.resolve(), args.planner.resolve(), sources, args.prompt, args.count,
                            runtime_host=args.runtime_host, pair=args.pair, diffusion=args.diffusion, feedback=args.feedback, strategy=args.strategy,
                            pipeline=args.pipeline), indent=2))
