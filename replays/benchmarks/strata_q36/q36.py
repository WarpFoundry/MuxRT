"""Drive the strata-q36 step program through the CUDA step worker for the E1 evidence.

Subcommands:
  prompt   write the synthetic benchmark prompt (std::mt19937 tokens, as Strata's --bench-pp)
  generate run one request and optionally dump its full logits (float32, one row per position)
  bench    prefill and decode throughput over repeated requests in one loaded worker
  switch   logits of prompt A before and after serving prompt B, and after an unload and reload (A after the
           reload must be byte-identical; A after B must keep every top-1 token)
  budget   decode tick latency before, during and after a concurrent build command
  kl       compare two float32 logits dumps

Every path, the GPU and the memory grant are arguments. Nothing here is specific to one host.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time


def mt19937(seed):
    """32-bit Mersenne Twister with std::mt19937's seeding, as an endless generator."""
    state = [seed & 0xFFFFFFFF]
    for i in range(1, 624):
        state.append((1812433253 * (state[-1] ^ (state[-1] >> 30)) + i) & 0xFFFFFFFF)
    index = 624
    while True:
        if index == 624:
            for i in range(624):
                y = (state[i] & 0x80000000) | (state[(i + 1) % 624] & 0x7FFFFFFF)
                state[i] = state[(i + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            index = 0
        y = state[index]
        index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        yield y


def synthetic_prompt(n, seed=1234, modulus=200000):
    gen = mt19937(seed)
    return [next(gen) % modulus for _ in range(n)]


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    rank = q / 100 * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def latency_summary(ticks_ms):
    if not ticks_ms:
        return dict(n=0)
    return dict(n=len(ticks_ms), mean_ms=round(statistics.fmean(ticks_ms), 3),
                p50_ms=round(percentile(ticks_ms, 50), 3), p99_ms=round(percentile(ticks_ms, 99), 3),
                max_ms=round(max(ticks_ms), 3), tok_s=round(len(ticks_ms) / (sum(ticks_ms) / 1000), 2))


def compare_logits(base_path, new_path, vocab):
    """KL(base||new) per row in nats, top-1 agreement and the largest absolute difference."""
    import numpy as np

    with open(base_path, "rb") as a, open(new_path, "rb") as b:
        raw_a, raw_b = a.read(), b.read()
    rows_a = np.frombuffer(raw_a, np.float32).reshape(-1, vocab).astype(np.float64)
    rows_b = np.frombuffer(raw_b, np.float32).reshape(-1, vocab).astype(np.float64)
    if rows_a.shape != rows_b.shape:
        raise ValueError("dumps differ in shape: %s vs %s" % (rows_a.shape, rows_b.shape))

    def log_softmax(x):
        m = x.max(1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))

    p, q = log_softmax(rows_a), log_softmax(rows_b)
    kl = (np.exp(p) * (p - q)).sum(1)
    top1 = rows_a.argmax(1) == rows_b.argmax(1)
    return dict(rows=int(len(kl)), identical=raw_a == raw_b, mean_kl=float(kl.mean()), max_kl=float(kl.max()),
                top1=float(top1.mean()), first_top1_mismatch=None if top1.all() else int((~top1).argmax()),
                max_abs=float(np.abs(rows_a - rows_b).max()))


def cuda_domain(gpu):
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.split()
    return "cuda:" + out[0]


class Worker:
    """One step worker process holding the program for its lifetime."""

    def __init__(self, args, stderr):
        self.args = args
        self.domain = args.domain or cuda_domain(args.gpu)
        self.proc = subprocess.Popen([args.worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                     text=True)
        self.ask(dict(op="hello"))
        self.ask(dict(op="prepare_fixed_pool", domain=self.domain, peak_mib=args.peak_mib,
                      outside_pool_mib=args.outside_mib))
        started = time.perf_counter()
        options = dict(entry=args.worker, program=args.program, model=args.model)
        self.receipt = self.ask(dict(op="load", plan=dict(options=options)))["ok"]["program"]
        self.load_s = time.perf_counter() - started
        self.ask(dict(op="fixed_ready", peak_mib={self.domain: args.peak_mib}))
        self.serial = 0

    def ask(self, message):
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise SystemExit("worker exited with status %s" % self.proc.wait())
        reply = json.loads(line)
        if "error" in reply:
            raise SystemExit("worker refused %s: %s" % (message.get("op"), reply["error"]))
        return reply

    def generate(self, tokens, max_tokens, logits_path=None):
        """Returns the final output and the wall time of every tick (the first is prefill)."""
        self.serial += 1
        rid = "q36-%d" % self.serial
        request = dict(tokens=tokens, max_tokens=max_tokens)
        if logits_path:
            request["logits_path"] = logits_path
        self.ask(dict(op="open", request=dict(id=rid, task="generate", input=request)))
        ticks = []
        while True:
            started = time.perf_counter()
            output = self.ask(dict(op="tick", id=rid))["ok"]["output"]
            ticks.append((time.perf_counter() - started) * 1000)
            if output is not None:
                return output, ticks

    def close(self):
        self.ask(dict(op="unload"))
        self.proc.stdin.close()
        return self.proc.wait()


def tokens_arg(text):
    if os.path.exists(text):
        with open(text) as f:
            text = f.read()
    return [int(t) for t in text.replace("\n", ",").split(",") if t.strip()]


def emit(report, path):
    text = json.dumps(report, indent=2)
    if path:
        with open(path, "w") as f:
            f.write(text + "\n")
    print(text)


def worker_info(worker):
    memory = worker.receipt.get("memory", {})
    return dict(domain=worker.domain, peak_mib=worker.args.peak_mib, outside_mib=worker.args.outside_mib,
                load_s=round(worker.load_s, 1), vocab=worker.receipt.get("vocab"),
                library_digest=worker.receipt.get("library_digest"),
                grant_mib=round(memory.get("grant_bytes", 0) / 2**20, 1),
                high_water_mib=round(memory.get("high_water_bytes", 0) / 2**20, 1))


def cmd_generate(args, stderr):
    worker = Worker(args, stderr)
    output, ticks = worker.generate(args.tokens, args.max_tokens, args.dump)
    report = dict(worker=worker_info(worker), output=output, prefill_ms=round(ticks[0], 2),
                  decode=latency_summary(ticks[1:]))
    report["worker_status"] = worker.close()
    emit(report, args.out)


def cmd_bench(args, stderr):
    worker = Worker(args, stderr)
    runs = []
    for _ in range(args.reps):
        output, ticks = worker.generate(args.tokens, args.tg + 1)
        decode = ticks[1:]
        runs.append(dict(pp_tok_s=round(len(args.tokens) / (ticks[0] / 1000), 2),
                         pp_worker_ms=output.get("prefill_ms"), tg_tok_s=latency_summary(decode)["tok_s"],
                         tg_worker_tok_s=round(len(decode) / (output["decode_ms"] / 1000), 2)
                         if output.get("decode_ms") else None))
        print(json.dumps(runs[-1]), file=sys.stderr, flush=True)
    report = dict(worker=worker_info(worker), pp=len(args.tokens), tg=args.tg, runs=runs)
    report["worker_status"] = worker.close()
    emit(report, args.out)


def cmd_switch(args, stderr):
    work = args.dump_dir or tempfile.mkdtemp(prefix="q36-switch-")
    os.makedirs(work, exist_ok=True)
    path = lambda name: os.path.join(work, name + ".f32")
    worker = Worker(args, stderr)
    first = worker_info(worker)
    a1, _ = worker.generate(args.a, args.max_tokens, path("a-first"))
    b, _ = worker.generate(args.b, args.max_tokens, path("b"))
    a2, _ = worker.generate(args.a, args.max_tokens, path("a-after-b"))
    worker.close()
    worker = Worker(args, stderr)
    a3, _ = worker.generate(args.a, args.max_tokens, path("a-after-reload"))
    worker.close()
    vocab = first["vocab"]
    report = dict(worker=first, dumps=work, a=args.a, b=args.b, max_tokens=args.max_tokens,
                  tokens=dict(a_first=a1.get("tokens"), b=b.get("tokens"), a_after_b=a2.get("tokens"),
                              a_after_reload=a3.get("tokens")),
                  a_after_b=compare_logits(path("a-first"), path("a-after-b"), vocab),
                  a_after_reload=compare_logits(path("a-first"), path("a-after-reload"), vocab))
    # The engine's hybrid expert cache follows routing counts across requests (as in its own server), so A after B
    # may run with another placement: same tokens, a different summation order. A reload starts the cache afresh.
    report["pass"] = report["a_after_reload"]["identical"] and report["a_after_b"]["top1"] == 1.0
    emit(report, args.out)
    return 0 if report["pass"] else 1


def cmd_budget(args, stderr):
    if not args.command:
        raise SystemExit("budget needs a build command after --")
    worker = Worker(args, stderr)
    worker.generate(args.tokens, args.max_tokens)  # warm-up
    phases = dict(before=[], during=[], after=[])
    prefill = dict(before=[], during=[], after=[])

    def serve(phase, until):
        while not until():
            _, ticks = worker.generate(args.tokens, args.max_tokens)
            prefill[phase].append(ticks[0])
            phases[phase].extend(ticks[1:])

    count = lambda phase, n: (lambda: len(prefill[phase]) >= n)
    serve("before", count("before", args.requests))
    with open(args.build_log or os.devnull, "w") as log:
        started = time.perf_counter()
        build = subprocess.Popen(args.command, stdout=log, stderr=subprocess.STDOUT)
        serve("during", lambda: build.poll() is not None)
        build_s = time.perf_counter() - started
    serve("after", count("after", args.requests))
    report = dict(worker=worker_info(worker), command=args.command, build_status=build.returncode,
                  build_s=round(build_s, 1), max_tokens=args.max_tokens, prompt_tokens=len(args.tokens),
                  decode={k: latency_summary(v) for k, v in phases.items()},
                  prefill={k: latency_summary(v) for k, v in prefill.items()})
    before, during = report["decode"]["before"], report["decode"]["during"]
    if before.get("n") and during.get("n"):
        report["tpot_change_during_build"] = round(during["mean_ms"] / before["mean_ms"] - 1, 4)
    report["worker_status"] = worker.close()
    emit(report, args.out)
    if args.max_tpot_change is not None and report.get("tpot_change_during_build", 0) > args.max_tpot_change:
        return 1
    return 0 if build.returncode == 0 else 1


def cmd_prompt(args, stderr):
    text = ",".join(map(str, synthetic_prompt(args.n, args.seed)))
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    else:
        print(text)


def cmd_kl(args, stderr):
    report = compare_logits(args.base, args.new, args.vocab)
    emit(report, args.out)
    gates = (args.max_kl is not None and report["max_kl"] > args.max_kl,
             args.min_top1 is not None and report["top1"] < args.min_top1,
             args.identical and not report["identical"])
    return 1 if any(gates) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    def with_worker(p):
        p.add_argument("--worker", required=True, help="step_so_worker executable")
        p.add_argument("--program", required=True, help="directory holding program.json and the library")
        p.add_argument("--model", required=True)
        p.add_argument("--peak-mib", type=int, required=True, help="fixed-pool peak; it decides expert placement")
        p.add_argument("--outside-mib", type=int, default=512, help="device memory used outside the pool")
        p.add_argument("--gpu", default="0", help="nvidia-smi index used to find the domain UUID")
        p.add_argument("--domain", help="explicit cuda:<uuid> domain")
        p.add_argument("--worker-log", help="file for the worker's stderr")
        p.add_argument("--out", help="also write the JSON report here")
        return p

    p = with_worker(sub.add_parser("generate"))
    p.add_argument("--tokens", type=tokens_arg, required=True, help="comma-separated ids or a file of them")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--dump", help="float32 logits dump path")
    p = with_worker(sub.add_parser("bench"))
    p.add_argument("--tokens", type=tokens_arg, required=True)
    p.add_argument("--tg", type=int, default=128)
    p.add_argument("--reps", type=int, default=3)
    p = with_worker(sub.add_parser("switch"))
    p.add_argument("--a", type=tokens_arg, required=True)
    p.add_argument("--b", type=tokens_arg, required=True)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--dump-dir")
    p = with_worker(sub.add_parser("budget"))
    p.add_argument("--tokens", type=tokens_arg, required=True)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--requests", type=int, default=3, help="requests served before and after the build")
    p.add_argument("--build-log")
    p.add_argument("--max-tpot-change", type=float, help="fail when decode slows by more than this fraction")
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- build command")
    p = sub.add_parser("prompt")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out")
    p = sub.add_parser("kl")
    p.add_argument("base")
    p.add_argument("new")
    p.add_argument("--vocab", type=int, required=True)
    p.add_argument("--max-kl", type=float)
    p.add_argument("--min-top1", type=float)
    p.add_argument("--identical", action="store_true", help="fail unless the dumps are byte-identical")
    p.add_argument("--out")

    args = parser.parse_args(argv)
    if getattr(args, "command", None) and args.command[0] == "--":
        args.command = args.command[1:]
    log = getattr(args, "worker_log", None)
    with open(log or os.devnull, "a") as stderr:
        return {"generate": cmd_generate, "bench": cmd_bench, "switch": cmd_switch, "budget": cmd_budget,
                "prompt": cmd_prompt, "kl": cmd_kl}[args.cmd](args, stderr) or 0


if __name__ == "__main__":
    sys.exit(main())
