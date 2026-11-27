"""Native model tasks, incremental input and explicit cancellation using the engine request schema."""
from runtime.http_access import APIError, checked, fields, name

PLUGIN_ID = "native"
HTTP_ABI = 1


async def infer(service, body):
    fields(body, {"id","task","model","plan","revision","devices","input","priority","deadline_ms","quality","trace"})
    name(body, "task")
    return await service.submit(body)


async def append(service, body):
    fields(body, {"id","chunk"})
    if not isinstance(body.get("chunk"),dict):
        raise APIError(400,"chunk must be an object")
    return checked(await service.command({"append_input":name(body,"id"),"chunk":body["chunk"]}))


async def cancel(service, body):
    fields(body, {"id"})
    return checked(await service.command({"cancel":name(body,"id")}))


async def models(service, body):
    return checked(await service.command({"models":True}))


def error_response(exc):
    return exc.details or {"error":str(exc)}


routes = [("POST","/edge/v1/infer",infer), ("POST","/edge/v1/input",append),
          ("POST","/edge/v1/cancel",cancel), ("GET","/edge/v1/models",models)]
