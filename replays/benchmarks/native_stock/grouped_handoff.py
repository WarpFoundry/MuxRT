"""Measure two resident Qwen3 pairs with an urgent arrival during initial prefill."""
import argparse
import json
import os
import subprocess
import time

SHAPES = [(768, 768), (512, 768), (768, 960), (959, 513)]


def burst(proc, index, isolated=False):
    prompts = (*SHAPES[index % len(SHAPES)], 33, 49)
    jobs = [dict(id=str(i), model="Qwen3-4B" + ("-NVFP4" if i >= 2 else ""),
                 task="generate", priority=4 if i >= 2 else 0, trace=True,
                 input=dict(input_ids=list(range(1+i, n+1+i)), max_new_tokens=8))
            for i, n in enumerate(prompts)]
    rows = [None]*4

    def send(pair):
        print(json.dumps(pair), file=proc.stdin, flush=True)

    def receive(count):
        for _ in range(count):
            r = json.loads(proc.stdout.readline())
            if "ok" not in r:
                raise RuntimeError(r)
            trace = [[s["phase"], s["dispatch_us"], s["finish_us"], s["batch_width"],
                      s.get("yield_requested_us"), (s.get("work") or {}).get("count")]
                     for s in r["trace"]]
            rows[int(r["id"])] = [r["request_accepted_us"], r["ok"]["token_ids"], trace]

    start = time.monotonic_ns()
    send(jobs[:2])
    if isolated:
        receive(2)
    else:
        time.sleep(.035)
    send(jobs[2:])
    receive(2 if isolated else 4)
    return dict(shape=index % len(SHAPES), wall_us=(time.monotonic_ns()-start)//1000, rows=rows)


def run(binary, catalog, output):
    with open(output, "w") as out:
        for block, enabled in enumerate((0, 1, 1, 0)):
            env = dict(os.environ, MUXRT_COOPERATIVE_YIELD=str(enabled))
            with subprocess.Popen([binary, "run", catalog], text=True, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                for i in range(-len(SHAPES), 50):
                    record = burst(proc, i, isolated=i < 0)
                    record.update(block=block, enabled=enabled, index=i)
                    print(json.dumps(record, separators=(",", ":")), file=out, flush=True)
                proc.stdin.close()
                if proc.wait(timeout=60):
                    raise RuntimeError("service failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "catalog", "output"):
        parser.add_argument(name)
    run(**vars(parser.parse_args()))
