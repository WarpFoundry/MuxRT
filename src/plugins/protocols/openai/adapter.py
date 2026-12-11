"""Local OpenAI-compatible non-streaming text chat, embeddings and model discovery."""
import base64
import json
import struct
import time

from .audio import read_audio_form, transcribe
from plugin_sdk.http import APIError, chat_input, checked, fields, name, positive_int, text_content

PLUGIN_ID = "openai"
HTTP_ABI = 1


async def models(service, body):
    models = checked(await service.command({"models": True}))["models"]
    return dict(object="list", data=[dict(id=k, object="model", created=0, owned_by="local") for k in models])


def history(message):
    role = message.get("role")
    if role == "assistant" and "tool_calls" in message:
        fields(message, {"role","content","tool_calls"})
        calls = message["tool_calls"]
        if not isinstance(calls, list) or not calls:
            raise APIError(400, "tool_calls must be a nonempty array")
        parsed = []
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("function"), dict):
                raise APIError(400, "expected an assistant function call")
            function = call["function"]
            try:
                arguments = json.loads(name(function, "arguments"))
            except ValueError:
                raise APIError(400, "function.arguments must be a JSON object string") from None
            if not isinstance(arguments, dict):
                raise APIError(400, "function.arguments must encode an object")
            parsed.append(dict(id=name(call,"id"), type="function",
                               function=dict(name=name(function,"name"), arguments=arguments)))
        content = message.get("content")
        return [dict(role=role, content="" if content is None else text_content(content), tool_calls=parsed)]
    if role == "tool":
        fields(message, {"role","content","tool_call_id"})
        return [dict(role=role, content=text_content(message.get("content")),tool_call_id=name(message,"tool_call_id"))]
    if role not in ("system","user","assistant"):
        raise APIError(400, "unsupported message role")
    fields(message, {"role","content"})
    return [dict(role=role,content=text_content(message.get("content")))]


async def chat(service, body):
    fields(body, {"model","messages","stream","temperature","top_p","seed","stop","max_tokens",
                  "max_completion_tokens","n","chat_template_kwargs"})
    model = name(body, "model")
    data = chat_input(body, history)
    if "stop" in body:
        data["stop"] = [body["stop"]] if isinstance(body["stop"], str) else body["stop"]
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise APIError(400, "this adapter returns one completion")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise APIError(400, "choose one completion token limit")
    for key in ("max_tokens", "max_completion_tokens"):
        if key in body:
            data["max_tokens"] = positive_int(body, key)
    if "chat_template_kwargs" in body:
        if not isinstance(body["chat_template_kwargs"], dict):
            raise APIError(400, "chat_template_kwargs must be an object")
        data["chat_template_kwargs"] = body["chat_template_kwargs"]
    ident, out = await service.infer(model, "chat", data)
    msg = dict(role="assistant", content=out["text"])
    usage = out["usage"]
    return dict(id="chatcmpl-"+ident, object="chat.completion", created=int(time.time()), model=model,
                choices=[dict(index=0, message=msg, finish_reason=out["finish_reason"])],
                usage=dict(prompt_tokens=usage["input_tokens"], completion_tokens=usage["output_tokens"],
                           total_tokens=usage["input_tokens"]+usage["output_tokens"]))


async def embeddings(service, body):
    fields(body, {"model","input","encoding_format"})
    model = name(body,"model")
    texts = body.get("input")
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts,list) or not texts or not all(isinstance(t,str) for t in texts):
        raise APIError(400, "input must contain one or more strings")
    encoding = body.get("encoding_format", "float")
    if encoding not in ("float","base64"):
        raise APIError(400, "encoding_format must be float or base64")
    _, out = await service.infer(model,"embedding",dict(texts=texts,return_usage=True))
    data = []
    for index, vector in enumerate(out["vectors"]):
        if encoding == "base64":
            vector = base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")
        data.append(dict(object="embedding", index=index, embedding=vector))
    tokens = out["usage"]["input_tokens"]
    return dict(object="list",data=data,model=model,usage=dict(prompt_tokens=tokens,total_tokens=tokens))


def error_response(exc):
    return dict(error=dict(message=str(exc), type="invalid_request_error" if exc.status < 500 else "server_error",
                           param=None, code=None))


routes = [("GET","/v1/models",models), ("POST","/v1/chat/completions",chat), ("POST","/v1/embeddings",embeddings)]

routes.append(("POST","/v1/audio/transcriptions",transcribe))
request_readers = {("POST","/v1/audio/transcriptions"): read_audio_form}
