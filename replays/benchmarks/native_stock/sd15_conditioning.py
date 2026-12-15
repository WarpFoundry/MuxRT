"""Compare the native SD 1.5 prompt and DDIM paths to external references."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

PROMPTS = [
    "A red bicycle on a cobblestone street, morning light",
    "A watercolor of a lighthouse beside the sea",
    "A studio photograph of a yellow teapot on a wooden table",
]


def check(root):
    from transformers import CLIPTokenizer
    from diffusers import DDIMScheduler
    import torch

    here = Path(__file__).resolve()
    prompts = PROMPTS + ["", "It's a CAT! 123", "海边的灯塔", "a " * 80]
    with tempfile.TemporaryDirectory() as d:
        probe = Path(d) / "probe"
        subprocess.run(["c++", "-std=c++17", "-I", here.parents[3] / "extensions/sd15-cuda",
                        here.with_suffix(".cpp"), "-o", probe], check=True)
        result = json.loads(subprocess.check_output([probe, root], text=True,
                                                    input=json.dumps(prompts)))
    tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    ids = tokenizer(prompts, padding="max_length", max_length=77, truncation=True).input_ids
    assert result["ids"] == ids
    scheduler = DDIMScheduler.from_pretrained(root / "scheduler", local_files_only=True)
    scheduler.set_timesteps(20)
    assert [row[0] for row in result["steps"]] == scheduler.timesteps.tolist()
    # A pair of basis vectors exposes both coefficients independently.
    for t, sample, noise in result["steps"]:
        expected = scheduler.step(torch.tensor([0., 1.]), t, torch.tensor([1., 0.]),
                                  eta=0).prev_sample
        torch.testing.assert_close(torch.tensor([sample, noise]), expected, rtol=0, atol=5e-6)
    print(f"{len(prompts)} prompts and 20 DDIM updates passed")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
