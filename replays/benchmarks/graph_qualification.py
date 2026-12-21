"""Qualify the exact measured decoder pair against two isolated reference engines."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .graph_quality import CAPACITY, LABELS, questions
from builders.graph.batch import sha
from .graph_release import check_pair, import_record

ENGINES = ("vllm", "sglang")


def snapshot(args):
    root = args.pair
    imports = {fmt: import_record(root/fmt, sha(root/"exports"/("decoder."+fmt)), paired=True)
               for fmt in ("onnx", "pt2")}
    receipt = check_pair(root, dict(imports=imports, host_sha256=sha(args.host),
                                    planner_sha256=sha(args.optimizer)))
    primary = root/receipt["planned_from"]
    evidence = primary/"competition"
    path = evidence/"policy.json"
    policy = json.loads(path.read_bytes())
    budget = policy["max_session_mib"]
    ranking = ["--decode-first"] if policy.get("ranking") == "decode-first" else []
    protected = policy.get("protected_graph_sha256")
    requested = getattr(args, "protected_graph", None)
    if requested is not None and protected != requested:
        raise ValueError("optimizer did not protect the requested graph")
    expected_weights = getattr(args, "protected_weights", None)
    if expected_weights is not None and imports["onnx"]["weights_sha256"] != expected_weights:
        raise ValueError("protected checkpoint weights differ from the imported pair")
    if protected is not None:
        ranking.extend(["--protect-graph", protected])
    subprocess.run([args.optimizer, "select-graph-v1", evidence/"run-0.json", "--repeat",
                    evidence/"run-1.json", "--max-session-mib", str(budget), "--min-speedup", "1",
                    *ranking, "--verify-policy", path], check=True, stdout=subprocess.DEVNULL)
    artifact = policy["artifact"]
    if any(artifact[k] != imports["onnx"][k]
           for k in ("manifest_sha256", "worker_sha256", "weights_sha256")):
        raise ValueError("selected artifact differs from the decoder pair")
    if artifact.get("direct_stream") != json.loads((primary/"deploy.json").read_bytes()).get("direct_stream"):
        raise ValueError("selected stream differs from deployment")
    trials = json.loads((evidence/"trials.json").read_bytes())
    if trials["plans"][policy["selected"]] != json.loads((primary/"prefix-plan.json").read_bytes()):
        raise ValueError("selected trial differs from deployment")
    questions(args.panel, args.source, args.converted_labels)
    trial = json.loads((evidence/"run-0.json").read_bytes())
    if trial["host_sha256"] != receipt["host_sha256"]:
        raise ValueError("optimizer measured another host")
    return dict(receipt=receipt, selection=policy, device_sha256=trial["device_sha256"],
                hardware=trial["hardware"], audit_sha256=sha(root/"weight-audit.json"),
                panel_sha256=sha(args.panel), labels_sha256=sha(args.converted_labels or LABELS))


def check_capture(build, report, kind):
    receipt = build["receipt"]
    if (report["host_sha256"] != receipt["host_sha256"]
            or any(report[k] != build[k] for k in ("hardware", "device_sha256"))):
        raise ValueError("measurement environment changed after plan selection")
    if kind == "answers":
        if (report["panel_sha256"] != build["panel_sha256"]
                or any(report[k] != receipt[k] for k in ("sources", "mappings"))):
            raise ValueError("unexpected questions or frontend sources")
        identities = [report["identities"][k] for k in ("onnx", "pt2")]
    else:
        identities = [report["identity"]]
    for identity in identities:
        if any(identity.get("plan_sha256" if k == "graph_sha256" else k) != v
               for k, v in build["selection"]["artifact"].items()):
            raise ValueError("comparison used another deployment")


def capture(args, engine, folder, build):
    pair = args.pair
    audit = pair/"weight-audit.json"
    python = getattr(args, engine)
    env = dict(os.environ, PATH=str(python.parent)+os.pathsep+os.environ["PATH"])
    env.pop("PYTHONPATH", None)
    if engine == "sglang" and args.sglang_path:
        env["PYTHONPATH"] = str(args.sglang_path)
    quality = ["graph_quality", args.host, args.source, args.panel, pair/"onnx", audit, pair/"pt2", audit,
               "--frontends", pair/"exports/decoder.onnx", pair/"exports/decoder.pt2"]
    if args.converted_labels:
        quality.extend(["--converted-labels", args.converted_labels])
    timing = ["graph_baseline", args.host, pair/"onnx", args.source, audit, "--capacity", str(CAPACITY)]
    if engine == "vllm":
        timing.append("--capture-lengths")
    for kind, (module, *argv) in (("answers", quality), ("perf", timing)):
        print(engine, kind, file=sys.stderr, flush=True)
        raw = subprocess.check_output([python, "-Bm", "replays.benchmarks."+module, *argv,
                                       "--reference", engine], env=env)
        check_capture(build, json.loads(raw), kind)
        (folder/f"{engine}-{kind}.json.gz").write_bytes(gzip.compress(raw, mtime=0))


def run(args):
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    before = snapshot(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp)/"reports"
        root.mkdir()
        evidence = args.pair/before["receipt"]["planned_from"]/"competition"
        (root/"build.json").write_text(json.dumps(before, indent=2)+"\n")
        for index in range(2):
            name = f"run-{index}.json"
            (root/(name+".gz")).write_bytes(gzip.compress((evidence/name).read_bytes(), mtime=0))
        for engine in ENGINES:
            capture(args, engine, root, before)
        if snapshot(args) != before:
            raise ValueError("decoder or panel changed during capture")
        files = [root/f"{engine}-{kind}.json.gz" for engine in ENGINES for kind in ("answers", "perf")]
        decision = subprocess.run([args.verifier or args.optimizer, "promote-decoder-v2", "--details",
                                   "--selection", "measured", root, "--labels",
                                   args.converted_labels or LABELS, "--candidate", "measured", *files],
                                  stdout=subprocess.PIPE)
        if decision.returncode not in (0, 1):
            decision.check_returncode()
        selected = json.loads(decision.stdout)["selected"]
        if selected != ("measured" if not decision.returncode else None):
            raise ValueError("inconsistent qualification result")
        (root/"decision.json").write_bytes(decision.stdout)
        root.rename(args.output)
    return decision.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "optimizer", "source", "pair", "panel", "vllm", "sglang", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--sglang-path", type=Path, help="optional Python module directory for SGLang")
    parser.add_argument("--verifier", type=Path, help="newer offline checker for an older planner executable")
    parser.add_argument("--converted-labels", type=Path)
    try:
        raise SystemExit(run(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
