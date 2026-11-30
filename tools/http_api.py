"""Serve installed HTTP protocol adapters on loopback using a running MuxRT service."""
import argparse
import json
from pathlib import Path
import sys

from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# ABI 1 extensions may import a bundled plugin by its original Python name.
sys.path.append(str(ROOT / "src" / "compat/plugin-paths"))
from runtime.extension import load_module
from runtime.http_access import APIError, Service


async def read_json(request):
    if request.method != "POST":
        return {}
    if request.content_type != "application/json":
        raise APIError(415, "Content-Type must be application/json")
    try:
        body = await request.json()
    except (ValueError, UnicodeError):
        raise APIError(400, "expected a JSON object") from None
    if not isinstance(body, dict):
        raise APIError(400, "expected a JSON object")
    return body


def route(service, handle, error_response, read_body):
    async def dispatch(request):
        try:
            body = await read_body(request)
            result = await handle(service, body)
            return web.json_response(result)
        except APIError as exc:
            return web.json_response(error_response(exc), status=exc.status)
        except web.HTTPException as exc:
            return web.json_response(error_response(APIError(exc.status, exc.reason)), status=exc.status)
        except (KeyError, IndexError):
            exc = APIError(502, "model result is missing a field required by this protocol")
            return web.json_response(error_response(exc), status=exc.status)
        except (json.JSONDecodeError, OSError):
            exc = APIError(503, "local inference service unavailable")
            return web.json_response(error_response(exc), status=503)
    return dispatch


def application(socket, external=(), enabled=None):
    app = web.Application(client_max_size=16 * 1024 * 1024)
    service = Service(socket)
    entries = {p.parent.name: p for p in sorted((ROOT/"src/plugins/http").glob("*/adapter.py"))}
    replacements = {}
    for entry in external:
        plugin = load_module(entry)
        if plugin.PLUGIN_ID in replacements:
            raise ValueError(f"duplicate external HTTP adapter: {plugin.PLUGIN_ID}")
        replacements[plugin.PLUGIN_ID] = entry
    entries.update(replacements)
    registered = {}
    for protocol in dict.fromkeys(entries if enabled is None else enabled):
        if protocol not in entries:
            raise ValueError(f"unknown HTTP protocol: {protocol}")
        plugin = load_module(entries[protocol])
        if plugin.HTTP_ABI != 1 or plugin.PLUGIN_ID != protocol:
            raise ValueError(f"invalid HTTP adapter identity or ABI: {entries[protocol]}")
        for method, path, handler in plugin.routes:
            if (method,path) in registered:
                raise ValueError(f"{protocol} and {registered[method,path]} both define {method} {path}")
            registered[method,path] = protocol
            reader = getattr(plugin, "request_readers", {}).get((method,path), read_json)
            app.router.add_route(method, path, route(service, handler, plugin.error_response, reader))
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--protocol", action="append", help="enable this built-in or external protocol ID (repeatable)")
    parser.add_argument("--adapter", type=Path, action="append", default=[], help="trusted protocol adapter entry file")
    args = parser.parse_args()
    web.run_app(application(args.socket, args.adapter, args.protocol), host="127.0.0.1", port=args.port,
                handler_cancellation=True, access_log=None)
