"""Exercise grouped stdin admission, failed opens and decode graph reuse."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def verify(binary, model):
    with TemporaryDirectory() as tmp:
        target = Path(tmp)/"model"
        subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
        with subprocess.Popen([binary, "run", target/"deploy.json"], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            def submit(*rows, sample=None):
                jobs = [dict(id=str(i), model=model.name, task="generate", trace=True,
                             input=dict(input_ids=prompt, max_new_tokens=length))
                        for i, (prompt,length) in enumerate(rows)]
                if sample is not None:
                    jobs[sample]["input"].update(temperature=0.7, top_k=1, seed=111)
                print(json.dumps(jobs if len(rows)>1 else jobs[0]), file=proc.stdin, flush=True)
                replies = [json.loads(proc.stdout.readline()) for _ in rows]
                return sorted(replies, key=lambda r:r["id"])

            # A bad second open cannot drop the valid session or leak its slot.
            first, bad = submit(([1, 2], 4), ([999999], 4))
            assert "error" in bad and len(first["ok"]["token_ids"]) == 4
            # Two independent one-token rows and a two-token prompt share a
            # token count but have different cache dependencies.
            a, b = submit(([1], 4), ([2], 2))
            assert [s["batch_width"] for s in a["trace"]] == [2, 2, 1, 1]
            assert [s["batch_width"] for s in b["trace"]] == [2, 2]
            # Force a full logits transfer on either side of a greedy
            # neighbor after the two-row graph has already been captured.
            for sample in (0, 1):
                left, right = submit(([1], 4), ([2], 2), sample=sample)
                assert left["ok"]["token_ids"] == a["ok"]["token_ids"]
                assert right["ok"]["token_ids"] == b["ok"]["token_ids"]
            again, = submit(([1, 2], 4))
            assert first["ok"]["token_ids"] == again["ok"]["token_ids"]
            proc.stdin.close()
            if proc.wait(timeout=60):
                raise RuntimeError("worker failed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    verify(args.binary, args.model)
