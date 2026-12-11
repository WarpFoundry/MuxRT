"""Load an external protocol with a relative import and replace the built-in OpenAI routes."""
import asyncio
from pathlib import Path
import subprocess
import sys
import tempfile

from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT / "src/products/muxrt/tools"))
from http_api import application
from tests.harness import binaries


async def trial():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        sock = folder/"muxrt.sock"
        (folder/"format.py").write_text('def encode(models): return {"names":sorted(models)}\n')
        entry = folder/"adapter.py"
        entry.write_text('''from .format import encode
HTTP_ABI = 1
PLUGIN_ID = "openai"
async def inventory(service, body):
    return encode((await service.command({"models":True}))["models"])
def error_response(error): return {"error":str(error)}
routes = [("GET","/custom/models",inventory)]
''')
        engine = subprocess.Popen([binaries.muxrt(),"serve",ROOT / "tests/fixtures/linear/catalog.json",sock])
        try:
            for _ in range(200):
                if sock.exists():break
                assert engine.poll() is None
                await asyncio.sleep(.01)
            server = TestServer(application(sock,[entry],["openai"]))
            async with TestClient(server) as client:
                response = await client.get("/custom/models")
                assert await response.json() == {"names":["linear-v1"]}
                for url in ["/v1/models","/muxrt/v1/models","/v1/messages"]:
                    assert (await client.get(url)).status == 404
            async with TestClient(TestServer(application(sock, enabled=["native"]))) as client:
                inventory = await (await client.get("/muxrt/v1/models")).json()
                assert inventory["revisions"] == {}
                assert await (await client.get("/edge/v1/models")).json() == inventory
                missing = await client.post("/muxrt/v1/infer", json={
                    "task":"embedding", "model":"linear-v1", "revision":"unknown",
                    "input":{"vectors":[[1,2,3]]}})
                assert "no compatible plan" in (await missing.json())["error"]
                bad = await client.post("/muxrt/v1/infer", data='{"task":"embedding","input":NaN}',
                                        headers={"Content-Type":"application/json"})
                assert bad.status == 400 and "non-finite" in (await bad.json())["error"]
            async with TestClient(TestServer(application(folder/"absent.sock"))) as client:
                offline = await client.get("/v1/models")
                assert offline.status == 503 and (await offline.json())["error"]["type"] == "server_error"
        finally:
            engine.terminate()
            engine.wait(timeout=5)


if __name__ == "__main__":
    asyncio.run(trial())
