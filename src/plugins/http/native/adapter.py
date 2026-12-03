"""Native model tasks, incremental input and explicit cancellation using the engine request schema."""
from runtime.http_access import APIError, checked, fields, name

PLUGIN_ID = "native"
HTTP_ABI = 1


async def infer(service, body):
    fields(body, {"id","task","model","plan","revision","devices","input","priority","deadline_ms","stream_checkpoint_bytes","quality","trace"})
    name(body, "task")
    return await service.submit(body)


async def append(service, body):
    fields(body, {"id","chunk","response_target_ms"})
    if not isinstance(body.get("chunk"),dict):
        raise APIError(400,"chunk must be an object")
    command = {"append_input":name(body,"id"),"chunk":body["chunk"]}
    if "response_target_ms" in body:
        target = body["response_target_ms"]
        if type(target) is not int or not 0 < target < 2**64:
            raise APIError(400, "response_target_ms must be a positive integer")
        command["response_target_ms"] = target
    return checked(await service.command(command))


async def cancel(service, body):
    fields(body, {"id"})
    return checked(await service.command({"cancel":name(body,"id")}))


async def models(service, body):
    return checked(await service.command({"models":True}))


async def resources(service, body):
    return checked(await service.command({"resources": True}))


async def instances(service, body):
    return checked(await service.command({"instances": True}))


async def observability(service, body):
    return checked(await service.command({"observability": True}))


async def relocate(service, body):
    fields(body, {"id", "target", "staging_mib"})
    mib = body.get("staging_mib")
    if type(mib) is not int or not 0 <= mib < 2**64:
        raise APIError(400, "staging_mib must be a nonnegative 64-bit integer")
    return checked(await service.command({
        "relocate": name(body, "id"), "target": name(body, "target"), "staging_mib": mib
    }))


def error_response(exc):
    return exc.details or {"error":str(exc)}


routes = [("POST","/muxrt/v1/infer",infer), ("POST","/muxrt/v1/input",append),
          ("POST","/muxrt/v1/cancel",cancel), ("GET","/muxrt/v1/models",models),
          ("GET","/muxrt/v1/resources",resources), ("GET","/muxrt/v1/instances",instances),
          ("GET","/muxrt/v1/observability",observability), ("POST","/muxrt/v1/relocate",relocate)]

# Previously deployed local clients still use the ABI 1 route prefix.
routes += [(method, path.replace("/muxrt/v1/", "/edge/v1/"), handler) for method, path, handler in routes]
