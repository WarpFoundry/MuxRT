"""Run every automated Python test module: ``python3 -m tests [-j N] [FILTER ...]``.

Each module under ``tests/{boundaries,plugins,runtime,scheduler}`` and each
``replays/**/test_*.py`` unit test runs in its own interpreter, because many of them
start worker processes or patch process-global state. A module that fails only because
an optional heavy dependency or system header is absent is reported as skipped, not
passed; a module may also exit with ``SKIP`` (77) after printing why, for hardware or
toolkits it cannot find. Modules that drive the real host binary get ``--binary`` (default
``target/debug/muxrt``); build it first with ``cargo build``. Rust tests run separately
with ``cargo test --workspace --locked``.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("boundaries", "plugins", "runtime", "scheduler")
OPTIONAL = {"torch", "onnx", "onnxruntime", "aiohttp", "anthropic", "transformers", "openvino", "deepspec"}
MISSING = re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'")
SKIP = 77  # exit status a module uses to report that its environment is missing
HEADER = re.compile(r"fatal error: ([\w/.+-]+\.h(?:pp)?): ")
# Modules that replay scheduler traffic through the built host binary, and how they take it.
BINARY = {
    "tests.runtime.delayed_worker_reply": lambda b: ["--binary", b],
    "tests.scheduler.arrival_yield": lambda b: [b],
    "tests.scheduler.terminal_handoff": lambda b: [b],
}


def modules():
    files = [f for s in SUITES for f in sorted((ROOT / "tests" / s).glob("*.py"))]
    files += sorted((ROOT / "replays").rglob("test_*.py"))
    for f in files:
        if f.name != "__init__.py":
            yield ".".join(f.relative_to(ROOT).with_suffix("").parts)


def run(module, timeout, binary):
    start = time.monotonic()
    extra = []
    if module in BINARY:
        if not binary.is_file():
            return module, "skip", f"needs {binary} (run cargo build)", 0.0, ""
        extra = BINARY[module](str(binary))
    try:
        p = subprocess.run(
            [sys.executable, "-m", module, *extra], cwd=ROOT, capture_output=True, text=True,
            timeout=timeout, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except subprocess.TimeoutExpired:
        return module, "FAIL", f"timed out after {timeout}s", time.monotonic() - start, ""
    took = time.monotonic() - start
    if p.returncode == 0:
        return module, "ok", "", took, ""
    log = p.stdout + p.stderr
    if p.returncode == SKIP:
        reason = [line for line in log.strip().splitlines() if line.strip()][-1:] or ["environment missing"]
        return module, "skip", reason[0][:200], took, ""
    missing = MISSING.findall(log)
    if missing and missing[-1].split(".")[0] in OPTIONAL:
        return module, "skip", f"needs {missing[-1].split('.')[0]}", took, ""
    if header := HEADER.search(log):
        return module, "skip", f"needs system header {header.group(1)}", took, ""
    tail = [line for line in log.strip().splitlines() if line.strip()][-1:] or [f"exit {p.returncode}"]
    return module, "FAIL", tail[0][:200], took, log


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("filter", nargs="*", help="substrings; run only matching modules")
    cli.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    cli.add_argument("--timeout", type=int, default=300)
    cli.add_argument("--binary", type=Path, default=ROOT / "target/debug/muxrt",
                     help="host binary for scheduler replay tests (default: %(default)s)")
    cli.add_argument("--strict", action="store_true", help="treat skipped modules as failures")
    args = cli.parse_args()
    selected = [m for m in modules() if not args.filter or any(f in m for f in args.filter)]
    counts = {"ok": 0, "skip": 0, "FAIL": 0}
    with ThreadPoolExecutor(args.jobs) as pool:
        failures = []
        for module, status, note, took, log in pool.map(lambda m: run(m, args.timeout, args.binary.resolve()), selected):
            counts[status] += 1
            print(f"{status:4} {module} ({took:.1f}s){'  ' + note if note else ''}", flush=True)
            if log:
                failures.append((module, log))
    for module, log in failures:
        print(f"\n--- {module} output ---\n{log.rstrip()}")
    print(f"\n{counts['ok']} passed, {counts['skip']} skipped, {counts['FAIL']} failed")
    return 1 if counts["FAIL"] or (args.strict and counts["skip"]) else 0


if __name__ == "__main__":
    sys.exit(main())
