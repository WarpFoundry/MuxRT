"""Chat with a real checkpoint through the reference Transformers decoder and the release host.

    python -m tests.harness.transformers_chat CHECKPOINT [--binary PATH]

Prepares a package from a local Hugging Face checkpoint whose architecture the plugin lists,
builds a GPU catalog with this interpreter (which must have torch and transformers) and asks
one greedy arithmetic question through `muxrt run`, then checks that a seeded sampled reply repeats
exactly, that sampling leaves the greedy path for some seed and that a stop string cuts the reply.
Exits 77 without torch, CUDA or the host.
"""

from pathlib import Path
import argparse
import json
import subprocess
import sys
import tempfile

from tests.harness import binaries
from tests.harness.service import ROOT

TOOLS = ROOT / "src/products/muxrt/tools"
SKIP = 77


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--binary", type=Path, default=binaries.muxrt())
    cli.add_argument("--work", type=Path, help="scratch directory on the checkpoint's filesystem (default: beside it)")
    args = cli.parse_args()
    try:
        import torch
        import transformers  # noqa: F401
    except ImportError as error:
        print(f"needs {error.name}")
        sys.exit(SKIP)
    if not torch.cuda.is_available():
        print("needs a CUDA device")
        sys.exit(SKIP)
    if not args.binary.is_file():
        print(f"needs {args.binary} (run cargo build --release)")
        sys.exit(SKIP)
    work = args.work or args.checkpoint.resolve().parent
    with tempfile.TemporaryDirectory(dir=work, prefix=".muxrt-chat-") as tmp:
        package = Path(tmp) / "pkg"
        subprocess.run([sys.executable, str(ROOT / "tests/fixtures/transformers/prepare_model.py"), str(args.checkpoint), str(package),
                        "--model", "probe", "--context", "1024"], check=True)
        catalog = subprocess.run([sys.executable, str(TOOLS / "catalog.py"), str(package), "--gpu-only",
                                  "--python", sys.executable], check=True, capture_output=True, text=True).stdout
        (Path(tmp) / "catalog.json").write_text(catalog)
        def chat(rid, content, max_tokens, **fields):
            return {"id": rid, "model": "probe", "task": "chat", "input": {
                "messages": [{"role": "user", "content": content}],
                "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": max_tokens,
                "return_usage": True, **fields}}
        story = "Write one sentence about a cat."
        count = "Count from 1 to 20, separated by commas."
        requests = [chat("q", "What is 6 times 7? Answer with the number only.", 16),
                    chat("greedy", story, 24),
                    *(chat(f"seed{seed}-{n}", story, 24, temperature=1.0, top_p=0.95, seed=seed)
                      for seed in range(4) for n in range(2)),
                    chat("count", count, 64),
                    chat("stop", count, 64, stop=[", 5"])]
        done = subprocess.run([str(args.binary), "run", str(Path(tmp) / "catalog.json")], cwd=tmp,
                              input="".join(json.dumps(r) + "\n" for r in requests),
                              capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr[-2000:]
        replies = {r["id"]: r for r in map(json.loads, done.stdout.splitlines()) if "id" in r}
        assert all("ok" in r for r in replies.values()), replies
        reply = replies["q"]
        assert "42" in reply["ok"]["text"], reply["ok"]
        usage = reply["ok"]["usage"]
        assert usage["input_tokens"] > 0 and usage["output_tokens"] == len(reply["ok"]["token_ids"]), reply["ok"]
        assert reply["ok"]["finish_reason"] in ("stop", "length"), reply["ok"]
        print(f"{args.checkpoint.name}: {reply['ok']['text']!r} in {reply['elapsed_ms']:.0f} ms")
        text = {rid: r["ok"]["text"] for rid, r in replies.items()}
        for seed in range(4):
            assert text[f"seed{seed}-0"] == text[f"seed{seed}-1"], (seed, text)
        assert any(text[f"seed{seed}-0"] != text["greedy"] for seed in range(4)), text
        print(f"sampled: {[text[f'seed{seed}-0'] for seed in range(4)]}")
        assert ", 5" in text["count"], text["count"]
        cut = replies["stop"]["ok"]
        assert cut["text"] == text["count"][:text["count"].index(", 5")], (cut, text["count"])
        assert cut["finish_reason"] == "stop" and cut.get("stop_sequence") == ", 5", cut
        print(f"stop: {cut['text']!r}")


if __name__ == "__main__":
    main()
