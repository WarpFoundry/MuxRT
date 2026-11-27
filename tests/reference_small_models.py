"""Check downloaded checkpoints on CUDA with independent reference models."""
import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, WhisperForConditionalGeneration, WhisperProcessor


@torch.inference_mode()
def asr(directory, wav):
    with wave.open(str(wav)) as source:
        assert (source.getframerate(), source.getnchannels(), source.getsampwidth()) == (16000, 1, 2)
        audio = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype("float32") / 32768
    processor = WhisperProcessor.from_pretrained(directory, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(directory, local_files_only=True).eval().cuda()
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    tokens = model.generate(**inputs, task="transcribe", language="en", max_new_tokens=96, do_sample=False)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    transcript = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
    assert "country" in transcript.lower() and "fellow" in transcript.lower(), transcript
    return dict(transcript=transcript, audio_s=len(audio)/16000, inference_s=seconds,
                audio_sha256=hashlib.sha256(wav.read_bytes()).hexdigest())


@torch.inference_mode()
def embed(directory):
    text = ["为这个句子生成表示以用于检索相关文章：如何查询快递物流？", "输入运单号可以查询包裹的配送进度。", "今天的菜谱是番茄炒蛋。"]
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True).eval().cuda()
    inputs = tokenizer(text, padding=True, return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    vector = torch.nn.functional.normalize(model(**inputs).last_hidden_state[:,0], dim=-1)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    scores = (vector[1:] @ vector[0]).tolist()
    assert vector.shape == (3, 512) and scores[0] > scores[1], scores
    return dict(text=text, dimension=vector.shape[1], similarities=scores, inference_s=seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("jfk_wav", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  asr=asr(args.models / "whisper-tiny", args.jfk_wav),
                  embedding=embed(args.models / "bge-small-zh-v1.5"))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
