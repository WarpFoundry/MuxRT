"""Check complete generated sequences and strict answers across a worker change."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from sequence_panel import prepare
from tokenizers import Tokenizer


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def execute(binary, catalog, cases):
    outputs = {}
    with subprocess.Popen([binary, "run", catalog], text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for model, panel in cases:
            for i in range(0, len(panel), 4):
                jobs = [dict(id=f"{model}/{r['id']}", model=model, task="generate",
                             input=dict(input_ids=r["tokens"], max_new_tokens=64))
                        for r in panel[i:i+4]]
                waiting = {j["id"] for j in jobs}
                print(json.dumps(jobs), file=proc.stdin, flush=True)
                for _ in jobs:
                    reply = json.loads(proc.stdout.readline())
                    if "error" in reply:
                        raise ValueError(reply["error"])
                    waiting.remove(reply["id"])
                    tokens = reply["ok"]["token_ids"]
                    if len(tokens) != 64 or any(type(t) is not int or t < 0 for t in tokens):
                        raise ValueError("invalid sequence")
                    outputs[reply["id"]] = tokens
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("service failed")
    return outputs


def main(binary, old, new, long, short, seed):
    catalogs = [json.loads(path.read_text()) for path in (old, new)]
    workers = [[p["release"].pop("worker")["sha256"] for p in c["plans"]] for c in catalogs]
    if catalogs[0] != catalogs[1] or workers[0] == workers[1]:
        raise ValueError("expected only a worker change")
    inputs = []
    grading = {}
    for model, variant in [(long, "qk-norm"), (short, "plain")]:
        profile = Path("extensions/dense-cuda")/variant/"plugin.json"
        panel = prepare(model, profile, seed=int(seed))
        tok = Tokenizer.from_file(str(model/"tokenizer.json"))
        stops = {tok.token_to_id(t) for t in json.loads(profile.read_text())["stops"]}
        if None in stops:
            raise ValueError("unknown stop token")
        inputs.append((model.name, panel["rows"]))
        grading[model.name] = tok, stops
    results = [execute(binary, c, inputs) for c in (old, new)]
    report = dict(seed=int(seed), inputs=digest(inputs), workers=workers, models={})
    for model, rows in inputs:
        tok, stops = grading[model]
        scores = []
        for r in rows:
            answers = []
            sequences = [res[f"{model}/{r['id']}"] for res in results]
            for tokens in sequences:
                end = next((i for i,t in enumerate(tokens) if t in stops), len(tokens))
                text = tok.decode(tokens[:end], skip_special_tokens=False).strip()
                answers.append(text.replace(", ", ",") == r["answer"])
            scores.append(dict(id=r["id"], correct=answers, hashes=list(map(digest, sequences))))
        report["models"][model] = scores
    print(json.dumps(report, indent=2))
    if results[0] != results[1]:
        raise ValueError("generated tokens changed")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:6]), sys.argv[6])
