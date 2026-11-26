"""Separate exact-answer and closed-loop task measures for the Qwen tool grammar."""

import argparse
import json
from pathlib import Path
import re
import sys
from time import perf_counter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "plugins/qwen"))
from runner import Instance


def generate(worker, messages, tools=None):
    worker.open(
        dict(
            id="task",
            task="chat",
            input=dict(
                messages=messages,
                tools=tools,
                max_tokens=64,
                chat_template_kwargs={"enable_thinking": False},
            ),
        )
    )
    while True:
        result = worker.tick("task")
        if result["output"] is not None:
            break
    del worker.sessions["task"]
    return worker.tok.decode(
        result["output"]["token_ids"], skip_special_tokens=False
    ).strip()


def evaluate(path, variant):
    opts = dict(
        weights=str(path), library=str(root / "build/edge_native.so"), keep_mib=9500
    )
    if variant:
        opts["variant"] = str(variant)
    w = Instance(
        dict(options=opts, compute=["cuda:0"], tasks=["chat"], context=1024, chunk=96)
    )
    answers = []
    for prompt, key in [
        ("What is 6 times 7? Reply with digits only.", "42"),
        ("What is 13 plus 19? Reply with digits only.", "32"),
        ("三十减八是多少？只写阿拉伯数字。", "22"),
    ]:
        answer = generate(w, [dict(role="user", content=prompt)])
        answers.append(
            dict(prompt=prompt, expected=key, answer=answer, correct=answer == key)
        )
    tool = {
        "type": "function",
        "function": dict(
            name="get_code",
            description="Look up the current pickup code for an order.",
            parameters=dict(
                type="object",
                properties=dict(order_id=dict(type="string")),
                required=["order_id"],
            ),
        ),
    }
    runs = []
    for order, secret in [("R214", "682037"), ("F872", "741860")]:
        messages = [
            dict(
                role="user",
                content=f"Use get_code for order {order}. After the tool returns, reply with the pickup code and nothing else.",
            )
        ]
        call = generate(w, messages, [tool])
        match = re.search(
            r"<tool_call>\s*<function=get_code>\s*<parameter=order_id>\s*([^<>]+?)\s*</parameter>\s*</function>\s*</tool_call>\s*$",
            call,
        )
        valid = bool(match and match[1] == order)
        answer = None
        if valid:
            messages.extend(
                [
                    dict(
                        role="assistant",
                        content="",
                        tool_calls=[
                            dict(
                                type="function",
                                function=dict(
                                    name="get_code", arguments={"order_id": order}
                                ),
                            )
                        ],
                    ),
                    dict(
                        role="tool",
                        name="get_code",
                        content=json.dumps({"pickup_code": secret}),
                    ),
                ]
            )
            answer = generate(w, messages, [tool])
        runs.append(
            dict(
                order=order,
                call=call,
                valid_call=valid,
                answer=answer,
                expected=secret,
                success=valid and answer == secret,
            )
        )
    return dict(
        exact_match=sum(r["correct"] for r in answers) / len(answers),
        closed_loop_success=sum(r["success"] for r in runs) / len(runs),
        answers=answers,
        episodes=runs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--variant", type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.model, a.variant), ensure_ascii=False, indent=2))
