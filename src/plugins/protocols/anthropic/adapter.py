"""Translate the text-only, non-streaming subset of Anthropic Messages."""
from plugin_sdk.http import APIError, chat_input, fields, name, positive_int, text_content

PLUGIN_ID = "anthropic"
HTTP_ABI = 1


def history(message):
    fields(message, {"role","content"})
    role = message.get("role")
    if role not in ("assistant","user"):
        raise APIError(400, "unsupported message role")
    content = message.get("content")
    if isinstance(content, str):
        return [dict(role=role, content=content)]
    if not isinstance(content, list) or not content:
        raise APIError(400, "expected message content blocks")
    rows, text, calls = [], [], []
    for block in content:
        if not isinstance(block,dict):
            raise APIError(400,"expected a message content block")
        kind = block.get("type")
        if kind == "text" and not calls:
            text.append(text_content([block]))
        elif role == "assistant" and kind == "tool_use":
            fields(block, {"id","type","name","input"})
            if not isinstance(block.get("input"),dict):
                raise APIError(400, "tool_use.input must be an object")
            calls.append(dict(id=name(block,"id"), type="function",
                              function=dict(name=name(block,"name"), arguments=block["input"])))
        elif role == "user" and kind == "tool_result" and not text:
            fields(block, {"type","tool_use_id","content"})
            rows.append(dict(role="tool",tool_call_id=name(block,"tool_use_id"),
                             content=text_content(block.get("content",""))))
        else:
            raise APIError(400, "unsupported content block or block order")
    if text or calls:
        row = dict(role=role, content="".join(text))
        if calls:
            row["tool_calls"] = calls
        rows.append(row)
    return rows


async def messages(service, body):
    fields(body, {"model","messages","max_tokens","system","temperature","top_k","top_p","stop_sequences",
                  "stream"})
    model = name(body, "model")
    data = chat_input(body, history)
    data["max_tokens"] = positive_int(body, "max_tokens")
    if "stop_sequences" in body:
        data["stop"] = body["stop_sequences"]
    if "system" in body:
        data["messages"].insert(0, dict(role="system",content=text_content(body["system"])))
    ident, out = await service.infer(model,"chat",data)
    stop = out.get("stop_sequence")
    return dict(id="msg_"+ident, type="message", role="assistant", model=model,
                content=[dict(type="text",text=out["text"])],
                stop_reason="stop_sequence" if stop else {"length":"max_tokens","stop":"end_turn"}[out["finish_reason"]],
                stop_sequence=stop, usage=out["usage"])


def error_response(exc):
    return dict(type="error",error=dict(type="invalid_request_error" if exc.status < 500 else "api_error",
                                        message=str(exc)))


routes = [("POST","/v1/messages",messages)]
