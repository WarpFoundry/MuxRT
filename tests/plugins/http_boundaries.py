"""Check who owns a model session after a package asks for another input."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from aiohttp.test_utils import TestClient, TestServer

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call

sys.path.insert(0, str(ROOT / "src/products/muxrt/tools"))
from http_api import application

MODEL = """MUXRT_MODEL = {"abi":1,"model":"interactive","tasks":["chat"],"files":[],
"targets":{"linux-host":{"resident_mib":{"cpu:0":32},"session_mib":{"cpu:0":1},"work_mib":{}}}}
class State:
    value = None
    published = False
    def append(self, chunk):
        self.value = chunk["data"]["value"]
        self.published = False
class Model:
    def open(self, task, data):
        return State()
    def step(self, state):
        if not state.published:
            state.published = True
            return {"phase":"observe","delta":{"preview":"x"*70000}}
        if state.value is None:
            return {"phase":"observe","input_boundary":{"update":{"need":"value"}}}
        return {"phase":"observe","output":{"value":state.value}}
def load_model(context):
    return Model()
"""


async def released(sock, owned, seconds=5):
    """Wait until no resource owner matches; a cancel is acknowledged at the next step boundary."""
    async with asyncio.timeout(seconds):
        while any(owned(o) for o in call(sock, {"resources": True})["owners"]):
            await asyncio.sleep(0.01)


async def trial():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "muxrt_model.py").write_text(MODEL)
        config = json.loads(subprocess.check_output([
            sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", folder, "--python", sys.executable, "--device", "cpu:0"
        ]))
        body = {"model": "interactive", "messages": [{"role":"user", "content":"start"}], "max_tokens": 1}
        with serve(folder, config, dict(os.environ, MUXRT_CACHE=str(folder / "cache"))) as sock:
            async with TestClient(TestServer(application(sock))) as client:
                for route in ["/v1/chat/completions", "/v1/messages"]:
                    response = await client.post(route, json=body)
                    error = (await response.json())["error"]
                    assert response.status == 422 and "additional input" in error["message"], (response.status, error)
                    assert error["type"] == "invalid_request_error"
                    await released(sock, lambda owner: owner.get("request"))
                for options in [{}, {"id": "client-owned", "trace": True}]:
                    response = await client.post("/muxrt/v1/infer", json=dict(
                        model="interactive", task="chat", input={}, **options))
                    first = await response.json()
                    assert first.get("partial") == {"need":"value"} and first["next_sequence"] == 0, first
                    if options:
                        assert first["id"] == options["id"]
                    append = {"id":first["id"], "chunk":{"sequence":0, "end":True, "data":{"value":17}}}
                    if options:
                        bad = await client.post("/muxrt/v1/input", json=dict(append, response_target_ms=0))
                        assert bad.status == 400
                        append["response_target_ms"] = 120
                    final = await client.post("/muxrt/v1/input", json=append)
                    receipt = await final.json()
                    assert receipt["ok"] == {"value":17}
                    if options:
                        arrival, = [row for row in receipt["trace"] if "input_sequence" in row]
                        assert arrival["input_sequence"] == 0 and arrival["response_target_ms"] == 120

                ident = "late-input"
                opened = await client.post("/muxrt/v1/infer", json=dict(
                    model="interactive", task="chat", input={}, id=ident, deadline_ms=200))
                assert (await opened.json())["await_input"]
                await released(sock, lambda owner: owner.get("request") == ident)
                late = await client.post("/muxrt/v1/input", json={
                    "id": ident, "chunk": {"sequence": 0, "end": True, "data": {"value": 17}}})
                receipt = await late.json()
                assert late.status == 504 and receipt["error_kind"] == "deadline", receipt
                assert receipt["id"] == ident and receipt["release_pending"] is False


if __name__ == "__main__":
    asyncio.run(trial())
