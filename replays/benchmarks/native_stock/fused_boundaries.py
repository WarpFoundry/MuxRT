"""Check single and queued W8 generation across the last-layer tile and chunk boundaries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dual import fixture


def jobs():
    prompts = fixture("native")
    lengths = (16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 273, 289, 512, 769, 1008)
    for n, (_, ids, _) in zip(lengths, prompts, strict=True):
        tokens = (ids*((n+len(ids)-1)//len(ids)))[:n]
        yield dict(id=str(n), model="Qwen3-4B", task="generate", trace=True,
                   input=dict(input_ids=tokens, max_new_tokens=8))


def run(binary, model, width):
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)/"installed"
        subprocess.run([binary, "import", model, dest], stdout=subprocess.DEVNULL, check=True)
        worker = sha256((dest/"package/worker").read_bytes()).hexdigest()
        results = {}
        requests = list(jobs())
        with subprocess.Popen([binary, "run", dest/"deploy.json"], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            for i in range(0, len(requests), width):
                batch = requests[i:i+width]
                proc.stdin.write("".join(json.dumps(job)+"\n" for job in batch))
                proc.stdin.flush()
                for _ in batch:
                    row = json.loads(proc.stdout.readline())
                    prefill = [s for s in row["trace"] if s["phase"] == "prefill"]
                    results[row["id"]] = dict(tokens=row["ok"]["token_ids"],
                                               chunks=[s["work"]["count"] for s in prefill],
                                               widths=[s["batch_width"] for s in prefill])
            proc.stdin.close()
            if proc.wait(timeout=60):
                raise RuntimeError("worker failed")
        return dict(worker=worker, results=results)


def check(data, control, candidate):
    keys = {job["id"] for job in jobs()}
    for name, worker in (("control",control), ("single",candidate), ("queued",candidate)):
        rows = data[name]["results"]
        if set(rows) != keys or data[name]["worker"] != worker:
            raise ValueError("unexpected worker or row set")
        for key, row in rows.items():
            if (len(row["tokens"]) != 8 or row["tokens"] != data["control"]["results"][key]["tokens"]
                    or not row["chunks"] or sum(row["chunks"]) != int(key)
                    or len(row["chunks"]) != len(row["widths"])
                    or not all(1 <= n <= 256 for n in row["chunks"])
                    or not set(row["widths"]) <= ({1,2} if name == "queued" else {1})):
                raise ValueError(f"{name} generation mismatch at length {key}")
    if not any(2 in r["widths"] for r in data["queued"]["results"].values()):
        raise ValueError("no joint prefill")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("control", "candidate", "model"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    data = dict(control=run(args.control,args.model,1), single=run(args.candidate,args.model,1),
                queued=run(args.candidate,args.model,2))
    print(json.dumps(data))
    check(data, data["control"]["worker"], data["single"]["worker"])
