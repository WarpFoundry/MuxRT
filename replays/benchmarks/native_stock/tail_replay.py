"""Alternate native builds on one-token paired chat and long single prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dual import fixture
from length_panel import prepare
from staggered_panel import reduction_receipt


def prompts(tokenizer):
    chat = fixture("native")
    for i in range(0, len(chat), 2):
        yield [row[1] for row in chat[i:i+2]]
    for row in prepare(tokenizer)["rows"]:
        if len(row["tokens"]) >= 511:
            yield [row["tokens"]]


def short_prompts(tokenizer):
    # Include decode and the first GEMM width outside the optimized range.
    chat = fixture("native")
    for n in range(1, 18):
        yield [chat[n % len(chat)][1][-n:]]
        if n >= 2:
            left = n // 2
            yield [chat[0][1][-left:], chat[1][1][-(n-left):]]


def projection_prompts(tokenizer):
    # Check the two cutoffs, uneven spans and maximum one-token inputs.
    source = prepare(tokenizer)["rows"][-1]["tokens"]
    for lengths in ((511,), (512,), (895,), (1023,), (143, 144), (144, 144),
                    (463, 607), (751, 895), (1023, 1023)):
        yield [(source[i:]+source*(1+n//len(source)))[:n] for i, n in enumerate(lengths)]


def run(model, binary, panel=prompts):
    with TemporaryDirectory() as tmp:
        target = Path(tmp)/"deployment"
        subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
        catalog = subprocess.check_output([binary, "resolve", target/"deploy.json"])
        plan, = json.loads(catalog)["plans"]
        path = target/"resolved.json"
        path.write_bytes(catalog)
        worker = hashlib.sha256((target/"package/worker").read_bytes()).hexdigest()
        result = dict(worker=worker, layout=plan["options"]["muxrt_resident_layout"], trials=[])
        result.update(reduction_receipt(target, plan))
        tokenizer = hashlib.sha256((model/"tokenizer.json").read_bytes()).hexdigest()
        with subprocess.Popen([binary, "run", path], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            for _ in range(7):
                rows = []
                for pair in panel(tokenizer):
                    jobs = [dict(id=str(i), task="generate", model=model.name, trace=True,
                                 input=dict(input_ids=ids, max_new_tokens=1))
                            for i, ids in enumerate(pair)]
                    print(json.dumps(jobs if len(pair)==2 else jobs[0]), file=proc.stdin, flush=True)
                    replies = sorted((json.loads(proc.stdout.readline()) for _ in jobs), key=lambda r: r["id"])
                    assert all(len(r["trace"]) == 1 and r["trace"][0]["batch_width"] == len(pair)
                               for r in replies)
                    elapsed = max(r["trace"][0]["finish_us"] for r in replies) - min(
                        r["request_accepted_us"] for r in replies)
                    rows.append([list(map(len, pair)), [r["ok"]["token_ids"][0] for r in replies], elapsed])
                result["trials"].append(rows)
            proc.stdin.close()
            if proc.wait(timeout=60):
                raise RuntimeError("service failed")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "base", "candidate", "output"):
        parser.add_argument(name, type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--short", action="store_true")
    choice.add_argument("--projection", action="store_true")
    args = parser.parse_args()
    panel = projection_prompts if args.projection else short_prompts if args.short else prompts
    runs = []
    for binary in (args.base, args.candidate, args.candidate, args.base):
        runs.append(run(args.model, binary, panel))
        args.output.write_text(json.dumps(runs)+"\n")
