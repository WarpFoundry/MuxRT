"""Time publication, observation and return of a cooperative prefill on one CUDA worker."""

import argparse
import gzip
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic_ns, sleep
from unittest.mock import patch

import torch

from .composed_prefill_states import cooperation, load_decoder


def publish(path, channel):
    with open(path, "r+b", buffering=0) as page, channel:
        channel.send("ready")
        while (target := channel.recv()) is not None:
            delay = (target - monotonic_ns()) / 1e9
            if delay > 0:
                sleep(delay)
            begin = monotonic_ns()
            os.pwrite(page.fileno(), b"\1", 0)
            channel.send((begin, monotonic_ns()))


def measure(package, reference, delays_us, repeats, idle_ms):
    with gzip.open(reference, "rt") as stream:
        ref = json.loads(next(stream))
    ids = ref["input_ids"][0]
    expected = ref["token_ids"][0][:4]
    data = dict(input_ids=[ids], output_tokens=4)
    poll = cooperation.yield_requested
    observed = None

    def timed_poll():
        nonlocal observed
        raised = poll()
        if raised and observed is None:
            observed = monotonic_ns()
        return raised

    rows = []
    with NamedTemporaryFile() as page, torch.inference_mode():
        os.pwrite(page.fileno(), b"\0", 0)
        with patch.dict(os.environ, MUXRT_WORKER_YIELD_PAGE=page.name):
            cooperation.attach()
        ctx = multiprocessing.get_context("spawn")
        channel, sender = ctx.Pipe()
        publisher = ctx.Process(target=publish, args=(page.name, sender))
        publisher.start()
        sender.close()
        try:
            assert channel.recv() == "ready"
            with patch.object(cooperation, "yield_requested", timed_poll):
                decoder, selected, _ = load_decoder(package)
                # Complete a warmup before measuring a first turn or an idle arrival.
                def finish(state, reply):
                    while "output" not in reply:
                        reply = decoder.step_with_budget(state, 60000)
                    assert reply["output"]["token_ids"] == [expected]

                warm = decoder.open("rsi-generate", data)
                finish(warm, {})
                for iteration in range(repeats):
                    delays = delays_us if iteration % 2 == 0 else reversed(delays_us)
                    for delay in delays:
                        state = decoder.open("rsi-generate", data)
                        torch.cuda.synchronize()
                        if idle_ms:
                            sleep(idle_ms / 1000)
                        observed = None
                        start = monotonic_ns()
                        channel.send(start + delay * 1000)
                        reply = decoder.step_with_budget(state, 60000)
                        end = monotonic_ns()
                        begin_write, end_write = channel.recv()
                        os.pwrite(page.fileno(), b"\0", 0)
                        row = dict(delay_us=delay, write_begin_us=(begin_write-start)/1000,
                                   write_end_us=(end_write-start)/1000, return_us=(end-start)/1000,
                                   observed_us=None if observed is None else (observed-start)/1000,
                                   phase=reply["phase"], work=reply["work"])
                        if observed is not None:
                            assert begin_write <= observed <= end
                        rows.append(row)
                        finish(state, reply)
        finally:
            channel.send(None)
            channel.close()
            publisher.join()
            cooperation.attach()
        assert publisher.exitcode == 0
    return dict(package=package.name, bindings=selected, prompt_tokens=len(ids),
                expected_tokens=expected, idle_ms=idle_ms, samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "reference", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--delays-us", type=int, nargs="+", default=[0, 800, 2500, 5000])
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--idle-ms", type=int, default=0)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.delays_us) < 0 or args.idle_ms < 0:
        parser.error("repeats must be positive and delays nonnegative")
    result = measure(args.package.resolve(), args.reference, args.delays_us, args.repeats, args.idle_ms)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
