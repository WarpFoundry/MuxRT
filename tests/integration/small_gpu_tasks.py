"""Compare the deployed GPU workers with independent local checkpoint implementations."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import time
import wave

from tests.integration.service import ROOT, call


def verify(models, catalog, wav, out):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer, WhisperForConditionalGeneration, WhisperProcessor

    with wave.open(str(wav)) as source:
        assert (source.getframerate(), source.getsampwidth(), source.getnchannels()) == (16000, 2, 1)
        raw = source.readframes(source.getnframes())
    waveform = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768
    embed_dir = models / "bge-small-zh-v1.5"
    speech_dir = models / "whisper-tiny"
    texts = ["如何查询快递物流？", "输入运单号查询包裹配送进度。", "今天的菜谱是番茄炒蛋。"]
    tokenizer = AutoTokenizer.from_pretrained(embed_dir, local_files_only=True)
    processor = WhisperProcessor.from_pretrained(speech_dir, local_files_only=True)
    with torch.inference_mode():
        model = AutoModel.from_pretrained(embed_dir, local_files_only=True).cuda().eval()
        batch = tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
        vectors = F.normalize(model(**batch).last_hidden_state[:, 0], dim=-1).cpu()
        model = WhisperForConditionalGeneration.from_pretrained(speech_dir, local_files_only=True).cuda().eval()
        audio = processor(waveform, sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to("cuda")
        result = model.generate(**audio, language="en", task="transcribe", max_new_tokens=96, do_sample=False)
        transcript = processor.batch_decode(result, skip_special_tokens=True)[0].strip()
        del model
    speech = dict(id="speech", model=speech_dir.name, task="asr", trace=True,
                  input=dict(language="en", pcm_s16le=base64.b64encode(raw).decode(),
                             sample_rate=16000, max_tokens=96))
    embed = dict(id="embed", model=embed_dir.name, task="embedding", priority=8, trace=True, input={"texts": texts})
    with tempfile.TemporaryDirectory() as temp:
        sock = Path(temp) / "muxrt.sock"
        server = subprocess.Popen([ROOT / "target/release/muxrt", "serve", catalog, sock])
        try:
            for _ in range(500):
                if sock.exists() or server.poll() is not None:
                    break
                time.sleep(0.01)
            for job in [speech, embed]:
                response = call(sock, dict(job, id="warm-"+job["id"]))
                if "error" in response:
                    raise RuntimeError(response)
            with ThreadPoolExecutor(1) as clients:
                future = clients.submit(call, sock, speech)
                time.sleep(0.02)
                emb = call(sock, embed)
                asr = future.result()
        finally:
            server.terminate()
            server.wait(timeout=20)
    assert "ok" in emb and "ok" in asr, (emb, asr)
    error = (torch.tensor(emb["ok"]["vectors"]) - vectors).abs().max().item()
    assert error < 1e-4, error
    assert asr["ok"]["text"] == transcript, (asr["ok"], transcript)
    encode, *decode = asr["trace"]
    assert encode["phase"] == "asr_encode" and all(step["phase"] == "asr_decode" for step in decode)
    plan = next(p for p in json.loads(catalog.read_text())["plans"] if p["id"] == asr["plan"])
    assert encode["reserved_work_mib"] == plan["work_mib"]
    assert decode and all(step["reserved_work_mib"] == plan["phase_work_mib"]["asr_decode"] for step in decode)
    report = dict(device=torch.cuda.get_device_name(), embedding_max_abs_error=error,
                  embedding_shape=list(vectors.shape), embedding_trace=emb["trace"], asr=asr,
                  reference_text=transcript)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "catalog", "wav", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    verify(args.models, args.catalog, args.wav, args.output)
