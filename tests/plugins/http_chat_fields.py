"""OpenAI and Anthropic chat adapters forward sampling fields and stop strings to the worker."""
import asyncio
import sys

from tests.harness.service import ROOT

sys.path.insert(0, str(ROOT / "src/products/muxrt/tools"))
import http_api  # puts the platform packages on sys.path
from composition import http_adapters
from runtime.extension import load_module


class Service:
    def __init__(self, out):
        self.out, self.sent = out, None

    async def infer(self, model, task, data):
        self.sent = data
        return "x", dict(text="Hi", usage=dict(input_tokens=3, output_tokens=2), **self.out)


async def trial():
    entries = http_adapters(ROOT)
    openai, anthropic = load_module(entries["openai"]), load_module(entries["anthropic"])
    messages = [{"role": "user", "content": "hello"}]

    service = Service(dict(finish_reason="stop", stop_sequence="\n\n"))
    reply = await openai.chat(service, dict(model="m", messages=messages, temperature=0.7, top_p=0.9, seed=5,
                                            stop="\n\n", max_tokens=8))
    assert service.sent == dict(messages=messages, return_usage=True, temperature=0.7, top_p=0.9, seed=5,
                                stop=["\n\n"], max_tokens=8), service.sent
    assert reply["choices"][0]["finish_reason"] == "stop"
    await openai.chat(service, dict(model="m", messages=messages, stop=["a", "b"]))
    assert service.sent["stop"] == ["a", "b"] and "temperature" not in service.sent

    reply = await anthropic.messages(service, dict(model="m", messages=messages, max_tokens=8, temperature=1,
                                                   top_k=40, top_p=0.95, stop_sequences=["\n\n"]))
    assert service.sent == dict(messages=messages, return_usage=True, temperature=1, top_k=40, top_p=0.95,
                                max_tokens=8, stop=["\n\n"]), service.sent
    assert reply["stop_reason"] == "stop_sequence" and reply["stop_sequence"] == "\n\n", reply
    for out, reason in [(dict(finish_reason="stop"), "end_turn"), (dict(finish_reason="length"), "max_tokens")]:
        reply = await anthropic.messages(Service(out), dict(model="m", messages=messages, max_tokens=8))
        assert reply["stop_reason"] == reason and reply["stop_sequence"] is None, reply

    for adapter, body in [(openai.chat, dict(model="m", messages=messages, top_k=4)),
                          (anthropic.messages, dict(model="m", messages=messages, max_tokens=8, seed=1))]:
        try:
            await adapter(service, body)
        except http_api.APIError as error:
            assert error.status == 400 and "unsupported fields" in str(error)
        else:
            raise AssertionError(f"accepted {body}")


if __name__ == "__main__":
    asyncio.run(trial())
    print("http chat fields: ok")
