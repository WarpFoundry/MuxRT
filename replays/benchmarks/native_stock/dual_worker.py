"""JSON-lines benchmark adapters for two independent external engines."""
import base64
import json
import os
from pathlib import Path
import sys


def chat(model, dtype="bfloat16", kv_mib=288, block_size=None, reduction=None):
    kv_mib = int(kv_mib)
    import vllm
    from vllm_runtime import engine_options
    options = engine_options(block_size, reduction)
    llm = vllm.LLM(model=str(model), dtype=dtype, max_model_len=1024, **options,
                   max_num_seqs=2, enable_prefix_caching=False,
                   kv_cache_memory_bytes=kv_mib * 2**20, skip_tokenizer_init=True)
    params = {n: vllm.SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, detokenize=False)
              for n in (1, 64)}

    def infer(data):
        reply = llm.generate([{"prompt_token_ids": data["input_ids"]}],
                             params[data.get("max_new_tokens", 64)], use_tqdm=False)
        return dict(token_ids=list(reply[0].outputs[0].token_ids))

    versions = dict(vllm=vllm.__version__, kv_mib=kv_mib)
    if dtype != "bfloat16":
        versions["dtype"] = dtype
    if block_size is not None:
        from vllm_runtime import runtime_settings
        versions["runtime"] = runtime_settings(llm, params[1], reduction)
    return infer, versions


def speech(model):
    import ctranslate2
    import faster_whisper
    import numpy as np
    llm = faster_whisper.WhisperModel(str(model), device="cuda", compute_type="float16",
                                      local_files_only=True)

    def infer(data):
        pcm = base64.b64decode(data["pcm_base64"], validate=True)
        signal = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768.
        segments, _ = llm.transcribe(signal, language="en", task="transcribe", beam_size=1,
                                     best_of=1, temperature=0., without_timestamps=True,
                                     vad_filter=False, condition_on_previous_text=False)
        return dict(text="".join(s.text for s in segments).strip())

    return infer, dict(faster_whisper=faster_whisper.__version__, ctranslate2=ctranslate2.__version__)


if __name__ == "__main__":
    # Keep engine logs and subprocess banners out of the response stream.
    pipe = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    generate, versions = {"chat": chat, "speech": speech}[sys.argv[1]](Path(sys.argv[2]), *sys.argv[3:])
    for line in sys.stdin:
        job = json.loads(line)
        result = generate(job["input"])
        print(json.dumps(dict(id=job["id"], ok=result, versions=versions)), file=pipe, flush=True)
