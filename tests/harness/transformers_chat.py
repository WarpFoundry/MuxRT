"""Chat with a real checkpoint through the shipped Transformers decoder and the release host.

    python -m tests.harness.transformers_chat CHECKPOINT [--binary target/release/muxrt]

Prepares a package from a local Hugging Face checkpoint whose architecture the plugin lists,
builds a GPU catalog with this interpreter (which must have torch and transformers) and asks
one greedy arithmetic question through `muxrt run`. Exits 77 without torch, CUDA or the host.
"""

from pathlib import Path
import argparse
import json
import subprocess
import sys
import tempfile

from tests.harness.service import ROOT

TOOLS = ROOT / "src/products/muxrt/tools"
SKIP = 77


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--binary", type=Path, default=ROOT / "target/release/muxrt")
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
        subprocess.run([sys.executable, str(TOOLS / "prepare_model.py"), str(args.checkpoint), str(package),
                        "--model", "probe", "--context", "1024"], check=True)
        catalog = subprocess.run([sys.executable, str(TOOLS / "catalog.py"), str(package), "--gpu-only",
                                  "--python", sys.executable], check=True, capture_output=True, text=True).stdout
        (Path(tmp) / "catalog.json").write_text(catalog)
        request = {"id": "q", "model": "probe", "task": "chat", "input": {
            "messages": [{"role": "user", "content": "What is 6 times 7? Answer with the number only."}],
            "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 16, "return_usage": True}}
        done = subprocess.run([str(args.binary), "run", str(Path(tmp) / "catalog.json")], cwd=tmp,
                              input=json.dumps(request) + "\n", capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr[-2000:]
        reply = json.loads(done.stdout.splitlines()[-1])
        assert "ok" in reply, reply
        assert "42" in reply["ok"]["text"], reply["ok"]
        usage = reply["ok"]["usage"]
        assert usage["input_tokens"] > 0 and usage["output_tokens"] == len(reply["ok"]["token_ids"]), reply["ok"]
        assert reply["ok"]["finish_reason"] in ("stop", "length"), reply["ok"]
        print(f"{args.checkpoint.name}: {reply['ok']['text']!r} in {reply['elapsed_ms']:.0f} ms")


if __name__ == "__main__":
    main()
