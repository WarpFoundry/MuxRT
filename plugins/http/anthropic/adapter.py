"""Translate the text-only, non-streaming subset of Anthropic Messages."""
from runtime.http_access import chat_input, fields, name, positive_int, text_content

HTTP_ABI = 1


async def messages(service, body):
    fields(body, {"model","messages","max_tokens","system","temperature","stream"})
    model = name(body, "model")
    data = chat_input(body, ("user","assistant"))
    data["max_tokens"] = positive_int(body, "max_tokens")
    if "system" in body:
        data["messages"].insert(0, dict(role="system",content=text_content(body["system"])))
    ident, out = await service.infer(model,"chat",data)
    return dict(id="msg_"+ident, type="message", role="assistant", model=model,
                content=[dict(type="text",text=out["text"])],
                stop_reason={"length":"max_tokens","stop":"end_turn"}[out["finish_reason"]],
                stop_sequence=None, usage=out["usage"])


def error_response(exc):
    return dict(type="error",error=dict(type="invalid_request_error" if exc.status < 500 else "api_error",
                                        message=str(exc)))


routes = [("POST","/v1/messages",messages)]
