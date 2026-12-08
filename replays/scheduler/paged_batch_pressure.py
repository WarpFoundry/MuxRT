"""Verify private-tail batching at the fixed ceiling and splitting when new pages need a grant."""
import argparse
import json
from pathlib import Path
import subprocess

from transformers import AutoTokenizer


def run(catalog, fixed=False):
    config = json.loads(catalog.read_text())
    plan, = config["plans"]
    device, = plan["compute"]
    opts = plan["options"]
    assert opts["kv_pool_mib"] == 8 and opts["kv_page_tokens"] == 8
    prompt_tokens = 201 if fixed else 208
    if fixed:
        opts["kv_pool_mib"] = 5
        plan["resident_mib"][device] -= 3
    plan["decode_batch"] = 2
    tok = AutoTokenizer.from_pretrained(opts["tokenizer"], local_files_only=True)
    jobs = []
    for word in ("red", "blue"):
        for length in range(170, 210):
            messages = [{"role": "user", "content": "Copy exactly: " + (" " + word) * length}]
            encoded = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
            if len(tok.encode(encoded, add_special_tokens=False)) == prompt_tokens:
                break
        else:
            raise AssertionError(f"cannot construct a {prompt_tokens}-token templated prompt")
        jobs.append(dict(id=word, task="chat", input=dict(messages=messages, max_tokens=8,
                                                          chat_template_kwargs=dict(enable_thinking=False))))

    plugin = config["plugins"][plan["plugin"]]
    proc = subprocess.Popen([plugin["program"], *plugin["args"]], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    def call(op, **args):
        proc.stdin.write(json.dumps(dict(op=op, **args)) + "\n")
        proc.stdin.flush()
        reply = json.loads(proc.stdout.readline())
        assert "ok" in reply, reply
        return reply["ok"]

    def finish(ident):
        while True:
            step = call("tick", id=ident)
            if step["phase"] == "cache_wait":
                call("grow_cache", domain=device, mib=step["telemetry"]["requested_cache_mib"])
            if step["output"] is not None:
                return step["output"]

    try:
        call("hello")
        call("load", plan=plan)
        references = []
        for job in jobs:
            call("open", request=job)
            references.append(finish(job["id"]))
        trim = None
        if not fixed:
            call("open", request=dict(id="long", task="next-token", input=dict(input_ids=list(range(610)), k=1)))
            finish("long")
            trim = call("trim_memory", domain=device, mib=3)
            assert trim["page_released_mib"] == 3, trim
        ids = [j["id"] for j in jobs]
        for job in jobs:
            call("open", request=job)
            total = 0
            while True:
                tick = call("tick", id=job["id"])
                assert tick["phase"] == "prefill", tick
                total += tick["tokens"]
                if tick["telemetry"]["decode_batch_ready"]:
                    break
            assert total == prompt_tokens, total
        initial = call("tick_batch", ids=ids)
        wait = None
        resumed_batch = None
        if fixed:
            assert all(s["ok"]["phase"] == "decode_batch" for s in initial), initial
        else:
            assert all(s["ok"]["phase"] == "split_batch" and s["ok"]["tokens"] == 0 for s in initial), initial
            assert call("tick", id=ids[0])["phase"] == "decode"
            wait = call("tick", id=ids[1])
            assert wait["phase"] == "cache_wait" and wait["tokens"] == 0, wait
            call("grow_cache", domain=device, mib=wait["telemetry"]["requested_cache_mib"])
            following = call("tick_batch", ids=ids)
            assert all(s["ok"]["phase"] == "decode_batch" for s in following)
            resumed_batch = len(following)
        outputs = [finish(key) for key in ids]
        assert outputs == references
        return dict(prompt_lengths=[prompt_tokens] * 2, trim=trim, initial_batch=initial, wait=wait, resumed_batch=resumed_batch,
                    equals_independent=True, outputs=outputs)
    finally:
        proc.stdin.close()
        proc.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--fixed", action="store_true", help="also exercise a full pool at its original plan ceiling")
    args = p.parse_args()
    args.report.write_text(json.dumps(run(args.catalog, args.fixed), indent=2) + "\n")
