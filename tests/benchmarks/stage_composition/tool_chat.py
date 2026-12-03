"""Replay the original Qwen4B exact-answer and tool-call checks on a public service."""

import argparse
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

from transformers import AutoTokenizer

from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import call
from tests.runtime.package_checkpoints import serve


def replay(package, tokenizer_path, reference, binary):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    deployment = {"models": [{"path": str(package.resolve()), "prewarm": False}]}
    requests = []
    with TemporaryDirectory() as tmp, serve(Path(tmp), deployment, dict(os.environ), binary=binary) as sock:
        (plan,) = call(sock, {"models": True})["plans"]

        def generate(messages, tools=None):
            data = dict(messages=messages, tools=tools, max_tokens=64,
                        chat_template_kwargs={"enable_thinking": False})
            start = perf_counter()
            reply = call(sock, dict(id=f"turn-{len(requests)}", plan=plan, task="chat", input=data))
            elapsed = perf_counter() - start
            if "ok" not in reply:
                raise RuntimeError(reply)
            ids = reply["ok"]["token_ids"]
            requests.append(dict(roles=[m["role"] for m in messages], token_ids=ids, wall_s=elapsed))
            return tokenizer.decode(ids, skip_special_tokens=False).strip()

        answers = []
        for item in reference["answers"]:
            text = generate([dict(role="user", content=item["prompt"])])
            answers.append(dict(prompt=item["prompt"], expected=item["expected"], answer=text,
                                correct=text == item["expected"]))
        function = dict(name="get_code", description="Look up the current pickup code for an order.",
                        parameters=dict(type="object", properties={"order_id": {"type": "string"}},
                                        required=["order_id"]))
        tools = [dict(type="function", function=function)]
        episodes = []
        for item in reference["episodes"]:
            order, secret = item["order"], item["expected"]
            messages = [dict(role="user", content=(
                f"Use get_code for order {order}. After the tool returns, reply with the pickup code and nothing else."
            ))]
            text = generate(messages, tools)
            match = re.search(r"<tool_call>\s*<function=get_code>\s*<parameter=order_id>\s*([^<>]+?)"
                              r"\s*</parameter>\s*</function>\s*</tool_call>\s*$", text)
            valid = bool(match and match[1] == order)
            answer = None
            if valid:
                messages.append(dict(role="assistant", content="", tool_calls=[dict(
                    type="function", function=dict(name="get_code", arguments={"order_id": order}))]))
                messages.append(dict(role="tool", name="get_code", content=json.dumps({"pickup_code": secret})))
                answer = generate(messages, tools)
            episodes.append(dict(order=order, call=text, valid_call=valid, answer=answer, expected=secret,
                                 success=valid and answer == secret))
        stopped = call(sock, {"stop_model": plan})
        if "error" in stopped:
            raise RuntimeError(stopped)
        wait_for_state(sock, plan, lambda row: row["state"] == "unloaded")
    result = dict(exact_match=sum(a["correct"] for a in answers) / len(answers),
                  closed_loop_success=sum(e["success"] for e in episodes) / len(episodes),
                  answers=answers, episodes=episodes)
    return dict(plan=plan, matches_archive=result == reference, result=result, requests=requests)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "tokenizer", "reference", "binary", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    result = replay(args.package, args.tokenizer, json.loads(args.reference.read_text()), args.binary.resolve())
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if not result["matches_archive"]:
        raise SystemExit("Service task results differ from the archived outputs")
