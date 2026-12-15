"""Stagger two requests through a live CLI service under a 16 ms step slice."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import sleep

from length_panel import prepare


def inputs(tokenizer):
    rows = prepare(tokenizer)["rows"]
    return [rows[i]["tokens"] for i in (11, 10)]


def run(model, binary):
    tokenizer = sha256((model/"tokenizer.json").read_bytes()).hexdigest()
    prompts = inputs(tokenizer)
    with TemporaryDirectory() as tmp:
        target = Path(tmp)/"model"
        subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
        catalog = json.loads(subprocess.check_output([binary, "resolve", target/"deploy.json"]))
        catalog["step_slice_ms"] = 16
        plan, = catalog["plans"]
        device, = plan["compute"]
        path = target/"live.json"
        path.write_text(json.dumps(catalog))
        result = dict(worker=sha256((target/"package/worker").read_bytes()).hexdigest(),
                      device=sha256(device.encode()).hexdigest(), tokenizer=tokenizer,
                      layout=plan["options"]["muxrt_resident_layout"], resident=plan["resident_mib"][device],
                      slice_ms=catalog["step_slice_ms"], prompts=prompts, trials=[])
        with subprocess.Popen([binary, "run", path], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            def send(key, ids, length):
                job = dict(id=str(key), model=model.name, task="generate", trace=True,
                           input=dict(input_ids=ids, max_new_tokens=length))
                print(json.dumps(job), file=proc.stdin, flush=True)

            def read():
                row = json.loads(proc.stdout.readline())
                trace = [[t["phase"], t["tokens"], t["batch_width"], t["dispatch_us"], t["finish_us"],
                          t["resources"].get("completed_layers"), t["resources"].get("cached_tokens")]
                         for t in row["trace"]]
                return dict(id=int(row["id"]), accepted=row["request_accepted_us"],
                            tokens=row["ok"]["token_ids"], trace=trace)

            send(0, prompts[1], 4)
            read()
            for i in range(5):
                send(2*i+1, prompts[0], 48)
                sleep(0.110)
                send(2*i+2, prompts[1], 8)
                result["trials"].append(sorted([read(), read()], key=lambda r: r["id"]))
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError("service failed")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "binary", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.model, args.binary))+"\n")
