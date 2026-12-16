"""Compare independent and batched raw vocabulary scores at both buffer limits."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from safetensors.torch import save_file
from tokenizers import Tokenizer, models
import torch


def fixture(root, vocab):
    torch.manual_seed(327)
    config = dict(architectures=["LlamaForCausalLM"], model_type="llama", hidden_size=128,
                  intermediate_size=256, num_attention_heads=2, num_key_value_heads=1,
                  num_hidden_layers=1, vocab_size=vocab, max_position_embeddings=1024,
                  tie_word_embeddings=False, hidden_act="silu", rms_norm_eps=1e-5,
                  rope_theta=10000., torch_dtype="bfloat16", eos_token_id=0)
    (root / "config.json").write_text(json.dumps(config))
    ids = {"<|endoftext|>": 0, "<|im_end|>": 1, "<|im_start|>": 2}
    ids.update({str(i): i for i in range(3, vocab)})
    Tokenizer(models.WordLevel(ids, unk_token="<|endoftext|>")).save(str(root / "tokenizer.json"))

    def weight(rows, columns):
        return (torch.randn(rows, columns) * 0.05).bfloat16()

    weights = {"model.embed_tokens.weight": weight(vocab, 128),
               "lm_head.weight": weight(vocab, 128), "model.norm.weight": torch.ones(128).bfloat16()}
    for name in ("input_layernorm", "post_attention_layernorm"):
        weights[f"model.layers.0.{name}.weight"] = torch.ones(128).bfloat16()
    for name, rows in (("q", 128), ("k", 64), ("v", 64), ("o", 128)):
        weights[f"model.layers.0.self_attn.{name}_proj.weight"] = weight(rows, 128)
    for name in ("gate", "up", "down"):
        weights[f"model.layers.0.mlp.{name}_proj.weight"] = (
            weight(128, 256) if name == "down" else weight(256, 128))
    save_file(weights, root / "model.safetensors")


def verify(cli, folder, vocab):
    source = folder / "fixture"
    source.mkdir()
    fixture(source, vocab)
    target = folder / "bundle"
    subprocess.run([cli, "import", source, target, "--max-sessions", "4"],
                   check=True, stdout=subprocess.DEVNULL)
    name = json.loads((target / "package/muxrt_model.json").read_text())["model"]
    with subprocess.Popen([cli, "run", target / "deploy.json"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        def run(jobs):
            print(json.dumps(jobs), file=proc.stdin, flush=True)
            rows = [json.loads(proc.stdout.readline()) for _ in range(len(jobs) if isinstance(jobs, list) else 1)]
            return {row["id"]: row for row in rows}

        for lengths in ((4, 3, 2, 1), (17, 32, 65, 128)):
            jobs = []
            for i, n in enumerate(lengths):
                inp = dict(input_ids=list(range(7+i, 7+i+n)), max_new_tokens=4+i)
                if i % 2:
                    inp.update(temperature=0.75, top_k=12, seed=317+i)
                jobs.append(dict(id=str(i), model=name, task="generate", trace=True, input=inp))
            solo = {job["id"]: run(job)[job["id"]]["ok"]["token_ids"] for job in jobs}
            batch = run(jobs)
            assert {i: row["ok"]["token_ids"] for i, row in batch.items()} == solo
            assert all(len(tokens) == 4+int(i) for i, tokens in solo.items())
            if min(lengths) >= 17:
                assert all(row["trace"][0]["batch_width"] == 4 for row in batch.values())
                assert {step["batch_width"] for row in batch.values() for step in row["trace"]
                        if step["phase"] == "decode"} == {1, 2, 3, 4}
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0
    print(vocab, "greedy and seeded rows matched")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    args = parser.parse_args()
    # Four rows exactly fill 512*128 query floats or 512*256 scratch
    # floats. One more element forces scratch or the serial fallback.
    for vocab in (16384, 16385, 32768, 32769):
        with TemporaryDirectory() as work:
            verify(args.cli, Path(work), vocab)
