"""The external adapter can be tested without installing SGLang."""
import asyncio
from io import StringIO
import json
import unittest

from check_client_burst import verify
from client_sglang import batch


class SGLangClientTest(unittest.TestCase):
    def test_receipt(self):
        cfg = dict(dtype="torch.bfloat16", head_dtype="torch.bfloat16", kv_dtype="torch.bfloat16",
                   capacity=4096, max_len=1024, block_size=16, prefix=False, speculative=False,
                   sequences=4, temperature=0, ignore_eos=True, world_size=1, skip_tokenizer=True,
                   stream_interval=1, quantization=None, bf16_reduced=False, attention="example")

        def check(runtime, mode="bf16"):
            verify(dict(engine="sglang", runtime=runtime), {}, "sglang", mode)

        check(cfg)
        check(dict(cfg, tied_head_equal=True))
        with self.assertRaises(ValueError):
            check(dict(cfg, tied_head_equal=False))
        with self.assertRaises(ValueError):
            check(cfg, "nvfp4")
        for key in cfg:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({k: v for k, v in cfg.items() if k != key})
        for key, val in (("capacity", 8192), ("kv_dtype", "fp8"), ("speculative", True),
                         ("prefix", True), ("bf16_reduced", True), ("sequences", 8)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(dict(cfg, **{key: val}))

    def test_single_answer_requires_a_token(self):
        class Fake:
            async def async_generate(self, input_ids, sampling_params, stream):
                self.streaming = stream
                return dict(output_ids=self.ids)

        engine = Fake()
        job = dict(id="q", input=dict(input_ids=[7], max_new_tokens=1))
        output = StringIO()
        for invalid in ([], [3, 5]):
            engine.ids = invalid
            with self.assertRaisesRegex(ValueError, "expected one SGLang answer"):
                asyncio.run(batch(engine, output, [job], 1))
        engine.ids = [3]
        asyncio.run(batch(engine, output, [job], 1))
        self.assertFalse(engine.streaming)
        self.assertEqual(json.loads(output.getvalue()), dict(id="q", ok=dict(token_ids=[3])))

    def test_stream(self):
        async def emit(chunks):
            for ids in chunks:
                yield dict(output_ids=ids)

        class Fake:
            async def async_generate(self, input_ids, sampling_params, stream):
                self.settings = input_ids, sampling_params, stream
                return emit(self.chunks)

        engine = Fake()
        job = dict(id="one", input=dict(input_ids=[7, 8], max_new_tokens=2))
        engine.chunks = [[3], [5]]
        output = StringIO()
        asyncio.run(batch(engine, output, [job]))
        self.assertEqual(engine.settings, ([7, 8], dict(max_new_tokens=2, temperature=0, ignore_eos=True), True))
        self.assertEqual(list(map(json.loads, output.getvalue().splitlines())), [
            dict(id="one", delta=dict(index=0, token_id=3)),
            dict(id="one", ok=dict(token_ids=[3, 5]))])
        engine.chunks = [[3], [5], [6], [7]]
        job["input"]["max_new_tokens"] = 4
        output = StringIO()
        asyncio.run(batch(engine, output, [job], 4))
        self.assertEqual(list(map(json.loads, output.getvalue().splitlines())), [
            dict(id="one", delta=dict(index=0, token_id=3)),
            dict(id="one", ok=dict(token_ids=[3, 5, 6, 7]))])
        with self.assertRaises(ValueError):
            asyncio.run(batch(engine, StringIO(), [job], 3))
        with self.assertRaises(ValueError):
            asyncio.run(batch(engine, StringIO(), [job, job], 4))
        job["input"]["max_new_tokens"] = 2
        for bad in ([[3]], [[3, 5]], [[3], [3, 5]], [[3], [5], [6]]):
            engine.chunks = bad
            with self.assertRaises(ValueError):
                asyncio.run(batch(engine, StringIO(), [job]))
