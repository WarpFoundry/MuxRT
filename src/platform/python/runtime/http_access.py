"""HTTP adapter ABI 1 and the async client for the local dispatch service."""
import asyncio
import json
from uuid import uuid4


class APIError(Exception):
    def __init__(self, status, message, details=None):
        super().__init__(message)
        self.status = status
        self.details = details or {}


def checked(reply, default_status=400):
    if "error" in reply:
        status = {"model_output_error": 500, "worker_failure": 503, "launch_capacity_denied": 503, "deadline": 504, "cancelled": 409}.get(
            reply.get("error_kind"), default_status)
        raise APIError(status, reply["error"], reply)
    return reply


def fields(body, supported):
    unknown = body.keys() - supported
    if unknown:
        raise APIError(400, "unsupported fields: " + ", ".join(sorted(unknown)))


def name(body, key):
    value = body.get(key)
    if not isinstance(value, str) or not value:
        raise APIError(400, f"{key} must be a nonempty string")
    return value


def positive_int(body, key):
    value = body.get(key)
    if type(value) is not int or value <= 0:
        raise APIError(400, f"{key} must be a positive integer")
    return value


def text_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content and all(
        isinstance(block, dict) and set(block) == {"type", "text"}
        and block["type"] == "text" and isinstance(block["text"], str) for block in content
    ):
        return "".join(block["text"] for block in content)
    raise APIError(400, "expected text or an array of text blocks")


SAMPLING = ("temperature", "top_k", "top_p", "seed")


def chat_input(body, translate):
    """Translate messages; sampling fields pass through for the model worker to validate."""
    if body.get("stream", False) is not False:
        raise APIError(400, "this adapter supports non-streaming generation")
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise APIError(400, "messages must be a nonempty array")
    messages = []
    for message in raw:
        if not isinstance(message, dict):
            raise APIError(400, "message must be an object")
        messages.extend(translate(message))
    return dict(messages=messages, return_usage=True, **{k: body[k] for k in SAMPLING if k in body})


async def final_reply(reader):
    """Single-response HTTP adapters consume intermediate native updates."""
    frame = bytearray()
    while True:
        try:
            frame.extend(await reader.readuntil(b"\n"))
        except asyncio.LimitOverrunError as error:
            # Model outputs can exceed StreamReader's line limit.
            frame.extend(await reader.readexactly(error.consumed))
            continue
        except asyncio.IncompleteReadError as error:
            frame.extend(error.partial)
            if not frame:
                raise APIError(502, "service closed before final response") from error
        reply = json.loads(frame)
        if "delta" not in reply:
            return reply
        frame.clear()


class Service:
    def __init__(self, path):
        self.path = path

    async def _connect(self, command):
        try:
            payload = json.dumps(command, allow_nan=False).encode("ascii") + b"\n"
        except ValueError as error:
            raise APIError(400, "request contains a non-finite JSON number") from error
        reader, writer = await asyncio.open_unix_connection(self.path)
        writer.write(payload)
        return reader, writer

    async def command(self, command):
        reader, writer = await self._connect(command)
        try:
            await writer.drain()
            return await final_reply(reader)
        finally:
            writer.close()

    async def submit(self, job):
        # An automatically allocated ID belongs to this call. A caller-supplied ID can
        # outlive its HTTP connection (for example between incremental audio chunks).
        owned = "id" not in job
        ident = uuid4().hex if owned else name(job, "id")
        reader, writer = await self._connect({"submit": dict(job, id=ident)})
        ack = asyncio.create_task(reader.readline())
        try:
            admission = json.loads(await asyncio.shield(ack))
            checked(admission)
            if admission.get("accepted") is not True:
                raise APIError(502, "service did not acknowledge submission")
            return checked(await final_reply(reader))
        except asyncio.CancelledError:
            if owned:
                # Wait for admission so the cancel cannot arrive before the job exists.
                if json.loads(await ack).get("accepted"):
                    await self.command({"cancel": ident})
            raise
        finally:
            writer.close()

    async def infer(self, model, task, data):
        reply = await self.submit(dict(model=model, task=task, input=data))
        if reply.get("await_input"):
            # One-shot protocol adapters own this generated ID and have no input channel.
            await asyncio.shield(self.command({"cancel": reply["id"]}))
            raise APIError(422, "model requested additional input on a single-input endpoint")
        return reply["id"], reply["ok"]
