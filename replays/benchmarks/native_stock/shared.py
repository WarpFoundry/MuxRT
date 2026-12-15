"""Compare the shared scheduler with serial SDK outputs from each installed plugin."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model_root", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--prefill-chunk", type=int)
    args = parser.parse_args()
    models, jobs, expected = [], [], {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i, path in enumerate(args.runs):
            with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
                run = json.load(f)
            model = run["model"]
            if run["engine"] != "native" or model in ("", ".", "..") or Path(model).name != model:
                raise ValueError("expected a native SDK run")
            dest = root / str(i)
            subprocess.run([args.binary, "import", args.model_root/model, dest],
                           stdout=subprocess.DEVNULL, check=True)
            models.append(dict(path=f"{i}/package", device="gpu", prewarm=True))
            prompts = run["prompts"]
            for row in run["rows"]:
                if row["repeat"] != -1:
                    continue
                key = model+"/"+row["id"]
                expected[key] = row["tokens"]
                jobs.append(dict(id=key, model=model, task="generate", trace=True,
                                 input=dict(input_ids=prompts[row["id"]], max_new_tokens=64)))
        if args.prefill_chunk is not None:
            for job in jobs:
                job["input"]["prefill_chunk"] = args.prefill_chunk
        if len(models) < 2 or len(expected) != 16*len(models):
            raise ValueError("need distinct models and the full panel")
        deploy = root / "deploy.json"
        deploy.write_text(json.dumps(dict(models=models)))
        # Interleave requests from each model, preserving its serial input order.
        requests = "".join(json.dumps(job)+"\n" for i in range(16) for job in jobs[i::16])
        start = perf_counter()
        out = subprocess.check_output([args.binary, "run", deploy], input=requests, text=True)
        elapsed = perf_counter()-start
        widths, responses = {}, {}
        for line in out.splitlines():
            reply = json.loads(line)
            key = reply["id"]
            if "ok" not in reply:
                raise RuntimeError(f"{key}: {reply.get('error', 'missing output')}")
            target = expected.pop(key)
            if len(target) != 64 or target != reply["ok"]["token_ids"]:
                raise ValueError(f"serial and shared output differ on {key}")
            name = key.split("/",1)[0]
            width = max(step["batch_width"] for step in reply["trace"])
            widths[name] = max(widths.get(name, 0), width)
            responses[key] = dict(tokens=target, width=width)
            if args.prefill_chunk is not None:
                chunks = [s["work"]["count"] for s in reply["trace"] if s["phase"] == "prefill"]
                if not chunks or min(chunks) < 1 or max(chunks) > args.prefill_chunk:
                    raise ValueError("invalid prefill work")
                responses[key]["chunks"] = chunks
        if expected:
            raise ValueError("missing replies")
        print(json.dumps(dict(requests=len(jobs), tokens=64*len(jobs), seconds=elapsed,
                              max_batch_width=widths, all_match=True, responses=responses)))


if __name__ == "__main__":
    main()
