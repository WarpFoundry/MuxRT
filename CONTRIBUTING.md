# Contributing to MuxRT

Thank you for helping. MuxRT is pre-1.0: interfaces still move, so open an issue before a large
change and say which module it touches.

## Before you change code

- Read the [requirements baseline](docs/requirements.md) and the
  [repository layout](docs/repository-layout.md). The layout explains the three layers
  (platform, plugins, product) and the one-way dependency rule the boundary tests enforce.
- The platform layer is written in-house. It must not import, link or copy another inference
  engine (for example vLLM, SGLang, llama.cpp). General libraries such as PyTorch are fine.
  Plugins and model packages may wrap an engine.
- Model-specific code belongs in a model package or a plugin, not in the platform.
- Do not change the worker ABI 1 or default numerics (BF16) without an issue that agrees on it.

## Build and test

Linux, Rust 1.88.0 and Python 3.12 are tested. Install the Python test dependency first:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements/service.txt
cargo build --workspace --all-targets --locked
cargo test --workspace --locked
.venv/bin/python -m tests -j 8
```

`python -m tests` reports modules that need an absent GPU, toolkit or optional package as
skipped. CI runs the same three commands on a CPU-only runner. Hardware trials live in
[replays/](replays/README.md); if your change affects a device path, run the relevant replay and
paste the result in the pull request.

## Commits and pull requests

- One logical change per commit. Write the message in English, imperative mood, subject
  under 72 characters.
- In the body, say which module the change belongs to, which component owns the state it
  touches, any command or receipt that crosses a layer, and how it was accepted (test name or
  replay).
- Update the matching document in `docs/` in the same pull request when behaviour changes.
  Changes to the requirements baseline go in their own commit.
- By contributing you agree that your work is licensed under the
  [Apache License 2.0](LICENSE).

## Reporting security problems

Do not open a public issue for a vulnerability. Follow [SECURITY.md](SECURITY.md).
