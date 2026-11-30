"""Decode an uploaded PCM WAV file into the native ASR task input."""
import asyncio
import base64
import wave

from aiohttp import web
from runtime.http_access import APIError, fields, name


def pcm_input(file):
    try:
        with wave.open(file, "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise APIError(400, "expected mono PCM16 WAV audio")
            count = wav.getnframes()
            pcm = wav.readframes(count)
            if count == 0 or len(pcm) != count * 2:
                raise APIError(400, "empty or truncated WAV audio")
            return dict(sample_rate=wav.getframerate(), pcm_s16le=base64.b64encode(pcm).decode("ascii"))
    except (wave.Error, EOFError):
        raise APIError(400, "expected a PCM WAV file") from None


async def read_audio_form(request):
    if request.content_type != "multipart/form-data":
        raise APIError(415, "Content-Type must be multipart/form-data")
    try:
        form = await request.post()
    except ValueError as error:
        raise APIError(400, str(error)) from None
    body = dict(form)
    fields(body, {"file","model","language","temperature","response_format"})
    upload = body.get("file")
    if not isinstance(upload,web.FileField):
        raise APIError(400, "file must be an uploaded WAV file")
    if body.get("response_format", "json") != "json":
        raise APIError(400, "only json transcription output is supported")
    try:
        greedy = float(body.get("temperature", 0)) == 0
    except (TypeError,ValueError):
        greedy = False
    if not greedy:
        raise APIError(400, "only greedy transcription is supported")
    model, language = name(body, "model"), name(body, "language")
    data = await asyncio.to_thread(pcm_input, upload.file)
    return dict(model=model, input=dict(language=language, **data))


async def transcribe(service, body):
    _, out = await service.infer(body["model"], "asr", body["input"])
    return {"text": out["text"]}
