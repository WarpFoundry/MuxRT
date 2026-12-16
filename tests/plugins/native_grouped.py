"""Exercise grouped stdin admission, failed opens and decode graph reuse."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def verify_resume(root):
    """Overwrite the next layer input while one session is suspended."""
    entry = root/"muxrt_model.json"
    plan = json.loads(entry.read_text())["targets"]["cuda"]
    if isinstance(plan, list):
        plan, = [p for p in plan if p["profile"] == "resident"]
    policy = json.loads((root/"plugin.json").read_text()).get("bf16_reduction")
    resolved = plan.get("worker_options", {}).get("bf16_reduction")
    if policy == "auto":
        assert resolved in (None, "full")
        policy = resolved
    else:
        assert resolved == policy
    plan["options"] = dict(entry=str(entry))
    # A stale resolution must fail before allocating the model pool.
    wrong = dict(plan["options"])
    if policy is None:
        wrong["bf16_reduction"] = "full"
    else:
        plan["options"]["bf16_reduction"] = policy
    load = dict(op="load", plan=dict(plan, options=wrong))
    reply = subprocess.check_output([root/"worker"], input=json.dumps(load)+"\n", text=True)
    assert json.loads(reply)["error"] == "BF16 reduction policy differs from package"
    if "bf16_projection_bytes" in plan.get("worker_options", {}):
        reply = subprocess.check_output([root/"worker"], input=json.dumps(dict(op="load", plan=plan))+"\n", text=True)
        assert json.loads(reply)["error"] == "BF16 projection layout differs from package"
        plan["options"]["bf16_projection_bytes"] = plan["worker_options"]["bf16_projection_bytes"]
    if "bf16_vocab_bytes" in plan.get("worker_options", {}):
        reply = subprocess.check_output([root/"worker"], input=json.dumps(dict(op="load", plan=plan))+"\n", text=True)
        assert json.loads(reply)["error"] == "BF16 vocabulary layout differs from package"
        plan["options"]["bf16_vocab_bytes"] = plan["worker_options"]["bf16_vocab_bytes"]
    if "bf16_post_norm" in plan.get("worker_options", {}):
        stale = dict(op="load", plan=plan)
        reply = subprocess.check_output([root/"worker"], input=json.dumps(stale)+"\n", text=True)
        assert json.loads(reply)["error"] == "BF16 post normalization differs from package"
        plan["options"]["bf16_post_norm"] = plan["worker_options"]["bf16_post_norm"]
    peak = sum(plan[k]["$device"] for k in ("resident_mib", "work_mib"))
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                  text=True).splitlines()[0]
    hint = root.parent/"yield"
    hint.write_bytes(bytes([0]))
    with subprocess.Popen([root/"worker"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(os.environ, MUXRT_WORKER_YIELD_PAGE=str(hint))) as proc:
        def ask(op, **args):
            print(json.dumps(dict(op=op, **args)), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            if "ok" not in reply:
                raise RuntimeError(reply)
            return reply["ok"]

        def submit(key, length):
            ask("open", request=dict(id=key, task="generate",
                                     input=dict(input_ids=list(range(1, length+1)), max_new_tokens=4)))

        def finish(key):
            for _ in range(4):
                row = ask("tick", id=key)
                if "output" in row:
                    return row["output"]["token_ids"]
            raise AssertionError("missing output")

        ask("prepare_fixed_pool", domain="cuda:"+gpu, peak_mib=peak, outside_pool_mib=192)
        ask("load", plan=plan)
        if "bf16_projection_bytes" in plan["options"]:
            # Exercise short GEMM validation, timing and reuse, then
            # compare a first full tail against its cached decision.
            for length in (64, 257):
                outputs = []
                for turn in range(3):
                    key = f"restored-{length}-{turn}"
                    submit(key, length)
                    outputs.append(finish(key))
                assert outputs[0] == outputs[1] == outputs[2]
        submit("control", 129)
        expected = finish("control")
        submit("long", 129)
        submit("short", 15)
        hint.write_bytes(bytes([1]))
        paused = ask("tick_batch", ids=["long", "short"])
        assert len(paused) == 2
        for row in paused:
            assert row["ok"]["telemetry"]["completed_layers"] == 4
        ask("cancel", id="short")
        hint.write_bytes(bytes([0]))
        submit("other", 191)
        finish("other")
        assert finish("long") == expected

        # An expired grant still advances one complete layer. The hint is
        # clear, so this path must be driven by the explicit budget alone.
        submit("timed", 129)
        for layer in (1, 2):
            step = ask("tick", id="timed", budget_ms=0)
            assert step["phase"] == "prefill_layers" and not step.get("tokens")
            assert step["telemetry"]["completed_layers"] == layer
            assert step["telemetry"]["cached_tokens"] == 0
        assert finish("timed") == expected

        # Independently paused requests must not alias. Replace the second
        # session while the first remains paused, then resume in reverse order.
        submit("ref", 191)
        other = finish("ref")
        submit("left", 129)
        submit("cancelled", 191)
        for key in ("left", "cancelled"):
            assert ask("tick", id=key, budget_ms=0)["phase"] == "prefill_layers"
        ask("cancel", id="cancelled")
        submit("right", 191)
        for key in ("right", "left", "right"):
            assert ask("tick", id=key, budget_ms=0)["phase"] == "prefill_layers"
        assert finish("right") == other
        assert finish("left") == expected

        def pair(interrupt):
            keys = ["a", "b"]
            for key, length in zip(keys, (129, 47)):
                submit(key, length)
            previous = None
            if interrupt:
                timed = interrupt == "budget"
                if not timed:
                    hint.write_bytes(bytes([1]))
                for layer in ((1, 2) if timed else (4, 8)):
                    extra = dict(budget_ms=0.001) if timed else {}
                    rows = [r["ok"] for r in ask("tick_batch", ids=keys, **extra)]
                    for row in rows:
                        assert row["phase"] == "prefill_layers" and not row.get("tokens")
                        assert row["telemetry"]["cached_tokens"] == 0
                        assert row["telemetry"]["completed_layers"] == layer
                    if "batch_key" in rows[0]:
                        assert rows[0]["batch_key"] == rows[1]["batch_key"] != previous
                        previous = rows[0]["batch_key"]
                        assert [r["telemetry"]["next_batch_work"]["units"] for r in rows] == [129, 47]
                hint.write_bytes(bytes([0]))
            for _ in range(4):
                rows = ask("tick_batch", ids=keys)
            return [r["ok"]["output"]["token_ids"] for r in rows]

        assert pair(False) == pair(True) == pair("budget")
        if plan.get("chunk") == 1024:
            # Fill both residual leases and exercise the full 2048-row
            # workspace. Resume after four layers and force both logits
            # through the host sampler instead of the greedy readout.
            def saturated(pause):
                keys = ["first", "second"]
                for i, key in enumerate(keys):
                    options = dict(input_ids=[1+(j+101*i)%257 for j in range(1024)], max_new_tokens=1)
                    if pause:
                        options.update(temperature=0.7, top_k=1, seed=111)
                    ask("open", request=dict(id=key, task="generate", input=options))
                if pause:
                    hint.write_bytes(bytes([1]))
                    paused = ask("tick_batch", ids=keys)
                    assert len(paused) == 2
                    for row in paused:
                        assert row["ok"]["telemetry"]["completed_layers"] == 4
                        assert row["ok"]["telemetry"]["cached_tokens"] == 0
                    hint.write_bytes(bytes([0]))
                rows = ask("tick_batch", ids=keys)
                assert len(rows) == 2
                return [row["ok"]["output"]["token_ids"] for row in rows]

            assert saturated(False) == saturated(True)

            def chunks(lengths, sample=False):
                keys = ["left", "right"]
                for i, (key, length) in enumerate(zip(keys, lengths)):
                    options = dict(input_ids=[i+1]*length, prefill_chunk=64, max_new_tokens=1)
                    if sample:
                        options.update(temperature=0.7, top_k=1, seed=111)
                    ask("open", request=dict(id=key, task="generate", input=options))
                rows = [r["ok"] for r in ask("tick_batch", ids=keys)]
                result = []
                for key, length, row in zip(keys, lengths, rows):
                    if length == 128:
                        assert not row.get("tokens") and "output" not in row
                        assert row["telemetry"]["cached_tokens"] == 64
                        row = ask("tick", id=key)
                    token, = row["output"]["token_ids"]
                    result.append(token)
                return result

            # Identical first 64 tokens per row. Check both compacted score
            # slots and the KV-only last layer against the full readout.
            short = chunks((64, 64))
            long = chunks((128, 128))
            for sample in (False, True):
                assert chunks((64, 128), sample) == [short[0], long[1]]
                assert chunks((128, 64), sample) == [long[0], short[1]]
        ask("unload")


def verify_open_budget(binary, model, target):
    catalog = json.loads(subprocess.check_output([binary, "resolve", target/"deploy.json"]))
    plan, = catalog["plans"]
    if "generate" not in plan.get("open_batch", []):
        return
    jobs = [dict(id=str(i), model=model.name, task="generate", trace=True,
                 input=dict(input_ids=list(range(n)), max_new_tokens=4))
            for i, n in enumerate((480, 513))]
    path = target/"paired.json"
    answers = []
    for timed in (False, True):
        path.write_text(json.dumps(dict(catalog, step_slice_ms=2) if timed else catalog))
        raw = subprocess.check_output([binary, "run", path], input=json.dumps(jobs)+"\n", text=True)
        rows = sorted(map(json.loads, raw.splitlines()), key=lambda r: r["id"])
        assert len(rows) == len(jobs)
        answers.append([r["ok"]["token_ids"] for r in rows])
        for row in rows:
            first = row["trace"][0]
            assert first["batch_width"] == 2
            if timed:
                assert first["phase"] == "prefill_layers" and first["tokens"] == 0
                assert first["resources"]["cached_tokens"] == 0
            else:
                assert first["phase"] == "prefill" and first["tokens"] == 1
    assert answers[0] == answers[1]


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
        verify_resume(target/"package")
        verify_open_budget(binary, model, target)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    verify(args.binary, args.model)
