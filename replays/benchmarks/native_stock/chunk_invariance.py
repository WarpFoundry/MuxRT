"""Generate each inventory answer with three prefill budgets in both orders."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from staggered_panel import reduction_receipt, identity, quality_rows


def tasks(model):
    original = quality_rows(model)[1][:16]
    independent = quality_rows(model, holdout=True)[1]
    rows = original+independent
    if len(set(tuple(t["tokens"]) for t in rows)) != 48:
        raise ValueError("expected 48 unique inventory prompts")
    return rows


def validate(model, run):
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = {tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    answers = {}
    rows = iter(run["trials"])
    for task in tasks(model):
        ids = task["tokens"]
        digest = sha256(json.dumps(ids).encode()).hexdigest()
        cases = answers[task["id"]] = {}
        for limit in (0, 128, 320, 320, 128, 0):
            row = next(rows)
            count = (len(ids)+limit-1)//limit if limit else 1
            size, extra = divmod(len(ids), count)
            expected = list(accumulate(size+int(i < extra) for i in range(count)))
            if (row["limit"] != limit or row["cached"] != expected or row["item"] != task["id"]
                    or row["prompt"] != digest):
                raise ValueError(f"wrong prompt or chunk sizes {row['cached']} vs {expected}")
            tokens = row["tokens"]
            if (not 1 <= len(tokens) <= 64 or any(t in stops for t in tokens[:-1])
                    or len(tokens) < 64 and tokens[-1] not in stops):
                raise ValueError("incomplete response")
            if cases.setdefault(limit, tokens) != tokens:
                raise ValueError("changed response at the same budget")
    if next(rows, None) is not None:
        raise ValueError("unexpected extra record")
    changed = [key for key, cases in answers.items() if len(set(map(tuple, cases.values()))) > 1]
    return answers, changed


def run(binary, model, folder, *, selection=None, env=None):
    target = folder/"model"
    subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = [tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
    result = dict(identity(model), worker=sha256((target/"package/worker").read_bytes()).hexdigest(),
                  trials=[])
    catalog = json.loads(subprocess.check_output([binary, "resolve", target/"deploy.json"]))
    plan, = catalog["plans"]
    result.update(reduction_receipt(target, plan))
    with subprocess.Popen([binary, "run", target/"deploy.json"], text=True, env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for task in (tasks(model) if selection is None else selection):
            ids = task["tokens"]
            for limit in (0, 128, 320, 320, 128, 0):
                key = str(len(result["trials"]))
                data = dict(input_ids=ids, max_new_tokens=64, stop_ids=stops)
                if limit:
                    data.update(prefill_chunk=limit)
                job = dict(id=key, model=model.name, trace=True, task="generate", input=data)
                print(json.dumps(job), file=proc.stdin, flush=True)
                row = json.loads(proc.stdout.readline())
                if row["id"] != key or "ok" not in row:
                    raise ValueError(row)
                steps = [step["resources"]["cached_tokens"] for step in row["trace"] if step["phase"] == "prefill"]
                result["trials"].append(dict(item=task["id"], prompt=sha256(json.dumps(ids).encode()).hexdigest(),
                                             limit=limit, cached=steps, tokens=row["ok"]["token_ids"]))
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("worker failed")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("binary", "model", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--require-invariance", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        result = run(args.binary, args.model, Path(folder))
    args.output.write_text(json.dumps(result)+"\n")
    _, changed = validate(args.model, result)
    print("changed answers", len(changed), changed)
    if args.require_invariance and changed:
        raise SystemExit("output depends on prefill budget")
