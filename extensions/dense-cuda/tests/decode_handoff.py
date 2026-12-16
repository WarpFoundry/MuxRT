"""Interrupt prefill and four-session decode, reuse a slot, then resume survivors in reverse order."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile


def check(plan):
    worker = plan["release"]["worker"]["source"]
    plan["options"]["entry"] = plan["release"]["muxrt_model.json"]["source"]
    domain, = plan["compute"]
    peak = plan["resident_mib"][domain] + plan["work_mib"][domain]
    with NamedTemporaryFile() as hint, subprocess.Popen(
            [worker], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env=dict(os.environ, MUXRT_WORKER_YIELD_PAGE=hint.name)) as proc:
        def ask(op, **fields):
            print(json.dumps(dict(op=op, **fields)), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            if "ok" not in reply:
                raise ValueError(reply)
            return reply["ok"]

        def submit(i):
            ask("open", request=dict(id=str(i), task="generate",
                input=dict(input_ids=[1, 2, 3, 4]*8 + [11+i], max_new_tokens=8)))

        def solo(i):
            submit(i)
            for _ in range(8):
                result = ask("tick", id=str(i))
            return result["output"]["token_ids"]

        def batch(ids):
            replies = ask("tick_batch", ids=[str(i) for i in ids])
            assert len(replies) == len(ids)
            return [r["ok"] for r in replies]

        ask("prepare_fixed_pool", domain=domain, peak_mib=peak,
            outside_pool_mib=plan["fixed_memory"]["outside_pool_mib"])
        ask("load", plan=plan)
        before = ask("fixed_ready", peak_mib={domain: peak})
        expected = [solo(i) for i in range(4)]
        # An already raised hint must save the just-submitted layer,
        # even if the device has not finished it when the worker polls.
        for i in (0, 1):
            submit(i)
        os.pwrite(hint.fileno(), b"\x01", 0)
        for count in (1, 2, 3):
            for row in batch([0, 1]):
                assert row["phase"] == "prefill_layers" and row["next_phase"] == "prefill"
                assert row["work"] == {"unit": "layers", "count": 1}
                assert row["telemetry"]["completed_layers"] == count
                assert row["telemetry"]["cached_tokens"] == 0
                assert not row.get("tokens") and "output" not in row and "delta" not in row
        os.pwrite(hint.fileno(), b"\x00", 0)
        ask("cancel", id="1")
        assert solo(1) == expected[1]
        for _ in range(8):
            resumed = ask("tick", id="0")
        assert resumed["output"]["token_ids"] == expected[0]

        for keep in (4, 3, 2, 1):
            for i in range(4):
                submit(i)
                assert ask("tick", id=str(i))["tokens"] == 1
            os.pwrite(hint.fileno(), b"\x01", 0)
            paused = batch(range(4))
            assert len({r["batch_key"] for r in paused}) == 1
            for row in paused:
                assert row["phase"] == "decode_layers" and row["next_phase"] == "decode"
                assert row["telemetry"]["cached_tokens"] == 33
                assert not row.get("tokens") and "output" not in row and "delta" not in row
            os.pwrite(hint.fileno(), b"\x00", 0)
            for i in range(keep, 4):
                ask("cancel", id=str(i))
            if keep < 4:
                assert solo(3) == expected[3]
            ids = list(reversed(range(keep)))
            for _ in range(7):
                replies = batch(ids) if keep > 1 else [ask("tick", id="0")]
            assert [r["output"]["token_ids"] for r in replies] == [expected[i] for i in ids]
        after = ask("fixed_ready", peak_mib={domain: peak})
        assert before["used_bytes"] == after["used_bytes"]
        ask("unload")
    assert proc.returncode == 0
    print(plan["model"], "resumed widths 4, 3, 2, 1 with stable pool", before["used_bytes"])


if __name__ == "__main__":
    for plan in json.loads(Path(sys.argv[1]).read_text())["plans"]:
        check(plan)
