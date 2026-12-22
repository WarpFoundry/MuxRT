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

    def test_abi_replay_checks_output_and_excludes_warmup(self):
        from .hyperflare_replay import summarize
        samples, rows = [], []
        for i, n in enumerate(LENGTHS * 10):
            samples.append(dict(prompt=[1]*n, warmup=i < 6, ids=[2]*NEW))
            result = dict(input_tokens=[n], output_tokens=[NEW], cached_input_tokens=[0],
                          token_ids=[[2]*NEW], prefill_s=0.02, decode_s=0.19)
            rows.append(dict(reply=dict(id=str(i), ok=result), elapsed_ns=200000000))
        rows[0]["reply"]["ok"]["token_ids"][0][0] = 3
        rows[6]["reply"]["ok"]["token_ids"][0][-1] = 3
        summary = summarize(samples, rows, 10)
        self.assertEqual(summary[16]["all_equal"], 7)
        self.assertEqual(summary[16]["first_equal"], 8)
        self.assertEqual(summary[16]["worker_decode15_ms"], 190)
        with self.assertRaises(ValueError):
            summarize(samples, rows[:-1], 10)
        rows[7]["reply"]["ok"]["cached_input_tokens"] = [1]
        with self.assertRaises(ValueError):
            summarize(samples, rows, 10)
