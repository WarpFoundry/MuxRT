"""Protocol tests without a GPU or third-party runtime."""
from io import BytesIO
import json
import unittest
from unittest.mock import Mock

from .hyperflare_baseline import LENGTHS, NEW, observe, run


def stream(n, tokens=None, finish="length"):
    def event(choices, usage=None):
        return b"data: " + json.dumps(dict(choices=choices, usage=usage)).encode() + b"\n\n"

    frames = [event([dict(index=0, logprobs=dict(tokens=[f"token_id:{i}"]), finish_reason=None)])
              for i in range(NEW)]
    if tokens is not None:
        frames[0] = event([dict(index=0, logprobs=dict(tokens=tokens), finish_reason=None)])
    frames.append(event([dict(index=0, logprobs=None, finish_reason=finish)]))
    frames.append(event([], dict(prompt_tokens=n, completion_tokens=NEW)))
    frames.append(b"data: [DONE]\n\n")
    return frames


class ProbeTest(unittest.TestCase):
    def test_reject_bad_streams(self):
        for frames in (stream(15), stream(16)[:-1], stream(16)[1:], stream(16, finish="stop"),
                       stream(16, ["token_id:100"]), stream(16, ["text"]),
                       stream(16, ["token_id:1", "token_id:2"])):
            with self.subTest(first=frames[0]), self.assertRaises(ValueError):
                observe(frames, 0, 16, 100)

    def test_panel(self):
        client = Mock()
        prompts = [[4] * n for n in LENGTHS * 10]

        def response(prompt):
            body = BytesIO(b"".join(stream(len(prompt))))
            body.status = 200
            return body

        client.getresponse.side_effect = map(response, prompts)
        report = run(client, "test", 100, prompts)
        self.assertEqual(set(report["medians"]), set(LENGTHS))
        self.assertEqual([r["warmup"] for r in report["samples"]], [True]*6 + [False]*24)
        for sample, req in zip(report["samples"], client.request.call_args_list, strict=True):
            self.assertEqual(sample["ids"], list(range(NEW)))
            self.assertEqual(len(sample["arrival_ns"]), NEW)
            self.assertEqual(json.loads(req.args[2])["prompt"], sample["prompt"])
