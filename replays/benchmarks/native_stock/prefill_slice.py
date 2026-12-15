"""Stagger two requests through a live CLI service with an optional step slice."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep

from staggered_panel import extended_panel, reduction_receipt, identity, inputs, schedule, schedule_digest, serial_panel


def run(model, binary, *, slice_ms=16, chunk=0, staggered=False, mixed=False, quality=False, holdout=False, validation=False, quality_seed=None, extended=False,
        solo=False, serial=False, peers=False):
    if extended and not serial:
        raise ValueError("extended context requires serial timing")
    if (quality_seed is not None or validation) and not quality:
        raise ValueError("seeded panels require quality mode")
    if peers:
        if serial or solo or quality or holdout or chunk or slice_ms:
            raise ValueError("paired length replay requires --slice-ms 0 and default budgets")
        staggered = True
    if serial and (solo or staggered or mixed or quality or holdout or chunk or slice_ms):
        raise ValueError("serial timing requires --slice-ms 0 and the unmodified length panel")
    if solo and (mixed or quality or staggered or holdout):
        raise ValueError("solo requires a standalone timing run")
    if quality and not staggered:
        raise ValueError("quality requires --staggered")
    tokenizer = sha256((model/"tokenizer.json").read_bytes()).hexdigest()
    prompts = inputs(tokenizer)
    if extended:
        panel = extended_panel(model)
    elif peers:
        from staggered_panel import paired_lengths
        panel = paired_lengths(tokenizer)
    else:
        panel = serial_panel(tokenizer) if serial else schedule(model, quality, holdout=holdout, validation=validation, quality_seed=quality_seed)
    if solo:
        panel = [[b] for _, b in panel]
    with TemporaryDirectory() as tmp:
        target = Path(tmp)/"model"
        subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
        catalog = json.loads(subprocess.check_output([binary, "resolve", target/"deploy.json"]))
        if slice_ms:
            catalog["step_slice_ms"] = slice_ms
        plan, = catalog["plans"]
        device, = plan["compute"]
        path = target/"live.json"
        path.write_text(json.dumps(catalog))
        result = dict(worker=sha256((target/"package/worker").read_bytes()).hexdigest(),
                      device=sha256(device.encode()).hexdigest(), tokenizer=tokenizer,
                      layout=plan["options"].get("muxrt_resident_layout"), resident=plan["resident_mib"][device],
                      slice_ms=catalog.get("step_slice_ms"), prompts=prompts, trials=[])
        result.update(reduction_receipt(target, plan))
        if staggered or solo or serial:
            if quality:
                del result["prompts"]
            result.update(identity(model), chunk=chunk, mixed=mixed, schedule=schedule_digest(panel),
                          version=subprocess.check_output([binary, "--version"], text=True).strip())
        with subprocess.Popen([binary, "run", path], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            def send(key, ids, length):
                job = dict(id=str(key), model=model.name, task="generate", trace=True,
                           input=dict(input_ids=ids, max_new_tokens=length))
                if mixed:
                    job["input"]["mix_prefill_decode"] = True
                if chunk and len(ids) > chunk:
                    job["input"]["prefill_chunk"] = chunk
                print(json.dumps(job), file=proc.stdin, flush=True)

            def read():
                row = json.loads(proc.stdout.readline())
                trace = [[t["phase"], t["tokens"], t["batch_width"], t["dispatch_us"], t["finish_us"],
                          t["resources"].get("completed_layers"), t["resources"].get("cached_tokens")]
                         for t in row["trace"]]
                return dict(id=int(row["id"]), accepted=row["request_accepted_us"],
                            tokens=row["ok"]["token_ids"], trace=trace)

            if not (staggered or solo or serial):
                send(0, prompts[1], 4)
                read()
            warm = staggered or solo or serial
            cases = [panel[0]]+panel if warm else panel
            for i, case in enumerate(cases, -1 if warm else 0):
                if solo or serial:
                    origin = perf_counter_ns()
                    send(i+1, *case[0])
                    row = read()
                    if serial:
                        row["wall_us"] = (perf_counter_ns()-origin)//1000
                    if i >= 0:
                        result["trials"].append([row])
                    continue
                a, b = case
                send(2*i+1, *a)
                sleep(0.250 if peers else 0.110)
                send(2*i+2, *b)
                pair = sorted([read(), read()], key=lambda r: r["id"])
                if i >= 0:
                    result["trials"].append(pair)
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError("service failed")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "binary", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--staggered", action="store_true",
                        help="warm the full pair and record GPU and checkpoint hashes")
    parser.add_argument("--slice-ms", type=int, default=16, help="zero disables the deployment slice")
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--serial", action="store_true", help="one request at a time, forward and reverse")
    parser.add_argument("--peers", action="store_true", help="rotate the serial prompts through both arrival roles")
    parser.add_argument("--solo", action="store_true", help="only run the long prompt, with warmup")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--holdout", action="store_true", help="run the independent quality panel")
    parser.add_argument("--validation", action="store_true", help="run the fixed 20261216 quality panel")
    parser.add_argument("--quality-seed", type=int, help="seed for short tasks, seed+1 for long tasks")
    parser.add_argument("--extended", action="store_true", help="4096-token serial lookup panel")
    args = parser.parse_args()
    if args.holdout or args.validation or args.quality_seed is not None:
        args.quality = args.staggered = True
    args.output.write_text(json.dumps(run(args.model, args.binary, slice_ms=args.slice_ms,
                                          chunk=args.chunk, staggered=args.staggered,
                                          solo=args.solo, serial=args.serial, extended=args.extended, peers=args.peers, mixed=args.mixed,
                                          quality=args.quality, holdout=args.holdout, validation=args.validation, quality_seed=args.quality_seed))+"\n")
