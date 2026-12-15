"""Validate both classifier-free guidance contexts against Transformers."""
from pathlib import Path
import subprocess
import sys

import torch
from transformers import CLIPTextModel, CLIPTokenizer

from sd15_conditioning import PROMPTS


def check(root, probe):
    model = CLIPTextModel.from_pretrained(root / "text_encoder", variant="fp16",
                                          dtype=torch.float16, local_files_only=True).eval().cuda()
    tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    for text in PROMPTS:
        ids = tokenizer(["", text], padding="max_length", max_length=77,
                        return_tensors="pt").input_ids.cuda()
        with torch.inference_mode():
            expected = model(ids).last_hidden_state.float().cpu()
        raw = subprocess.check_output([probe, root, text])
        actual = torch.frombuffer(bytearray(raw), dtype=torch.float16).float().view(2, 77, 768)
        cos = torch.nn.functional.cosine_similarity(actual.flatten(1), expected.flatten(1))
        error = (actual - expected).abs().mean()
        print(text, cos.tolist(), float(error))
        assert cos.min() >= 0.9999 and error < 0.01


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]).resolve())
