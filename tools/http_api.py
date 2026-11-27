"""Serve installed HTTP protocol adapters on loopback using an existing edge service."""
import argparse
import json
from pathlib import Path
import sys

from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins"))
from runtime.extension import load_module
from runtime.http_access import APIError, Service


def route(service, handle, error_response):
    async def dispatch(request):
        try:
            body = {}
            if request.method == "POST":
                try:
                    body = await request.json()
                except (ValueError, UnicodeError):
                    raise APIError(400, "expected a JSON object") from None
                if not isinstance(body, dict):
                    raise APIError(400, "expected a JSON object")
            result = await handle(service, body)
            return web.json_response(result)
        except APIError as exc:
            return web.json_response(error_response(exc), status=exc.status)
        except (ConnectionError, FileNotFoundError, PermissionError, json.JSONDecodeError, OSError):
            exc = APIError(503, "local inference service unavailable")
            return web.json_response(error_response(exc), status=503)
    return dispatch


def application(socket, adapters):
    app = web.Application(client_max_size=16 * 1024 * 1024)
    service = Service(socket)
    for entry in adapters:
        plugin = load_module(entry)
        if plugin.HTTP_ABI != 1:
            raise ValueError(f"unsupported HTTP adapter ABI: {entry}")
        for method, path, handler in plugin.routes:
            app.router.add_route(method, path, route(service, handler, plugin.error_response))
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--protocol", choices=["openai", "anthropic", "native"], action="append")
    parser.add_argument("--adapter", type=Path, action="append", default=[], help="trusted protocol adapter entry file")
    args = parser.parse_args()
    builtin = args.protocol if args.protocol is not None else ["openai", "anthropic", "native"]
    adapters = [ROOT/"plugins/http"/protocol/"adapter.py" for protocol in builtin]
    web.run_app(application(args.socket, adapters + args.adapter), host="127.0.0.1", port=args.port,
                handler_cancellation=True, access_log=None)
