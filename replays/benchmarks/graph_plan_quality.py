"""After selection, compare a measured seed and both published imports on frozen questions."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import tempfile

from builders.graph.batch import decoder_identity, digest, sha
from .graph_baseline import bind_stream
from .graph_quality import LABELS, questions, run


def replay(args):
    prompts = questions(args.panel, args.source, args.converted_labels)
    labels = json.loads(gzip.decompress((args.converted_labels or LABELS).read_bytes()))
    args.onnx, args.pt2 = args.pair/"onnx", args.pair/"pt2"
    primary = args.pair/args.graph.suffix[1:]
    evidence = primary/"competition"
    policy = json.loads((evidence/"policy.json").read_bytes())
    raw = evidence/"run-0.json"
    report = json.loads(raw.read_bytes())
    if (sha(raw) != policy["report_sha256"] or sha(args.host) != report["host_sha256"]
            or report["artifacts"][policy["selected"]] != policy["artifact"]):
        raise ValueError("unexpected measurement or selected artifact")
    used = set(report.get("check_cases", ())).union(*report["cases"].values())
    if used.intersection(digest(dict(token_ids=p)) for p in prompts):
        raise ValueError("release prompts used for candidate checks")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        args.seed = root/"seed"
        plan = json.loads((evidence/"trials.json").read_bytes())["plans"]["original"]
        path = root/"seed.json"
        path.write_text(json.dumps(plan))
        subprocess.run([args.host, "import", "--graph", args.graph, args.seed, "--plan", path],
                       check=True, stdout=subprocess.DEVNULL)
        # Match the direct stream settings used in the original measurement.
        (args.seed/"deploy.json").write_bytes((primary/"deploy.json").read_bytes())
        expected = dict(seed=report["artifacts"]["original"], onnx=policy["artifact"], pt2=policy["artifact"])
        bind_stream(args, *expected.values())
        answers = {}
        for name, identity in expected.items():
            # The timed capacity check reserves 17 predictions. Here the native
            # host checks each prompt with its actual one-token budget.
            if decoder_identity(getattr(args, name)) != identity:
                raise ValueError(f"{name} differs from the measured package")
            answers[name], _ = run(args, name, prompts, root/name)
    gold = [labels["letters"][row["answer"]] for row in labels["rows"]]
    correct = {k: sum(a == b for a, b in zip(tokens, gold, strict=True)) for k, tokens in answers.items()}
    return dict(selected=policy["selected"], panel_sha256=sha(args.panel), host_sha256=sha(args.host),
                report_sha256=sha(raw), orders=["forward", "reverse"], answers=answers, correct=correct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("host", "source", "graph", "pair", "panel"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--converted-labels", type=Path)
    result = replay(parser.parse_args())
    print(json.dumps(result, indent=2))
    if result["answers"]["seed"] != result["answers"]["onnx"] or result["answers"]["onnx"] != result["answers"]["pt2"]:
        raise SystemExit(1)
