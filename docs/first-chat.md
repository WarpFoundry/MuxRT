# First chat with a real model

This walkthrough takes a public Hugging Face checkpoint and runs a chat through MuxRT on one NVIDIA
GPU: build the binary, install the Python worker dependencies, download Qwen3.5-0.8B (1.7 GB),
package it, then ask a question from the command line and over HTTP. Run every command from the
repository root. With a normal connection it takes about 30 minutes, mostly downloads.

## 1. Prerequisites

| Item | Requirement |
|---|---|
| OS | Linux x86_64 |
| GPU | NVIDIA GPU whose driver supports CUDA 12.8 (`nvidia-smi` shows "CUDA Version: 12.8" or newer); about 3 GB free memory for this model |
| Build | Rust 1.88 or newer with Cargo |
| Python | 3.12 with `venv` |
| Disk | about 9 GB: 1.7 GB model, about 6 GB Python packages, Rust build |

## 2. Build the scheduler

```sh
cargo build --release --locked --bin muxrt
```

## 3. Install the Python worker dependencies

Model workers run in this interpreter. The requirements pin PyTorch 2.8 (CUDA 12.8 wheels),
Transformers 5 and aiohttp for the HTTP gateway.

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements/cuda.txt
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line must print `True`. Behind a slow link, add a PyPI mirror with
`-i https://pypi.tuna.tsinghua.edu.cn/simple` or any other mirror you trust.

## 4. Download a model

```sh
.venv/bin/hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B
```

`hf` comes with the `huggingface_hub` package that Transformers installs. Set `HF_ENDPOINT` to use a
Hugging Face mirror. Any local checkpoint directory with `config.json`, safetensors weights and a
tokenizer works the same way.

## 5. Package the model

```sh
.venv/bin/python src/products/muxrt/tools/prepare_model.py models/Qwen3.5-0.8B packages/Qwen3.5-0.8B --context 1024
```

The package holds the shipped Transformers worker as `model.py`, links to the checkpoint files under
`checkpoint/` and a `muxrt_model.json` manifest. The weights are hard-linked, so keep the package on
the same filesystem as the checkpoint; across filesystems they are copied. The model name clients
use defaults to the checkpoint directory name; change it with `--model`.

Supported architectures (`architectures` in `config.json`): `LlamaForCausalLM` (Llama, SmolLM2),
`Qwen3ForCausalLM` and `Qwen3_5ForConditionalGeneration` (text chat only). Other checkpoints are
refused with the list of supported names.

## 6. Build a deployment catalog

```sh
.venv/bin/python src/products/muxrt/tools/catalog.py packages/Qwen3.5-0.8B --gpu-only --python .venv/bin/python > catalog.json
```

The catalog binds the package to the local GPU and records which interpreter starts the workers.
Rebuild it after changing the package, the GPU or the virtual environment.

## 7. Chat from the command line

`muxrt run` reads one JSON request per line on standard input and prints one JSON result per line.

```sh
echo '{"id":"q1","model":"Qwen3.5-0.8B","task":"chat","input":{"messages":[{"role":"user","content":"What is 6 times 7? Answer with the number only."}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":16}}' \
  | target/release/muxrt run catalog.json
```

The answer is in `ok.text`. Timings include loading the model on the first request (about 6 s for
this model on an RTX 5060 Ti):

```json
{"elapsed_ms":6075.66,"first_dispatch_ms":57.92,"id":"q1","ok":{"text":"42\n","token_ids":[19,17,248046,198,248044]},"plan":"Qwen3.5-0.8B@de42…@cuda:GPU-…","trace":[],"work_ms":6016.44}
```

Decoding is greedy unless the input sets `temperature` above 0. The input also accepts `top_k`,
`top_p`, `seed` and `stop` (a list of strings): a fixed seed repeats the same reply, and the reply
ends before the first stop string it contains. `chat_template_kwargs` is passed to the checkpoint's chat template; Qwen3 and
Qwen3.5 think before answering unless `enable_thinking` is false. Raise `max_tokens` for longer
answers, up to the `--context` set in step 5.

## 8. Chat over HTTP

Start the shared service in one terminal:

```sh
target/release/muxrt serve catalog.json /tmp/muxrt.sock
```

Start the OpenAI-compatible gateway in a second terminal:

```sh
.venv/bin/python src/products/muxrt/tools/http_api.py /tmp/muxrt.sock --port 8080
```

Ask from a third terminal:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.5-0.8B","messages":[{"role":"user","content":"Name three primary colors."}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

The reply is a non-streaming Chat Completions object with `usage` and `finish_reason`. The
Anthropic-style `POST /v1/messages` works the same way but takes no `chat_template_kwargs`.
[docs/interfaces.md](interfaces.md) lists every route the gateway serves.

## Memory budget

`prepare_model.py` sets the GPU budget to the weight size times 1.1 plus 512 MiB for CUDA runtime
state. The scheduler reserves this budget before loading and refuses requests that do not fit. If a
long context or a large vocabulary runs out of memory, give a larger budget and rebuild the catalog:

```sh
.venv/bin/python src/products/muxrt/tools/prepare_model.py models/Qwen3.5-0.8B packages/Qwen3.5-0.8B-big --context 4096 --resident-mib 4096
```

Several packages can share one catalog: pass every package directory to `catalog.py`. The
scheduler then loads and evicts them within the GPU's free memory. See
[docs/deployment.md](deployment.md) for memory quotas.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `torch.cuda.is_available()` prints `False` | The driver is older than CUDA 12.8 or no GPU is visible. Update the driver and check `nvidia-smi`. |
| `prepare_model.py` says the architecture is not supported | The checkpoint's `architectures` entry is not in the list in step 5. |
| `prepare_model.py` says the output exists | Choose a new package directory or delete the old one. |
| Disk fills while packaging | The package is on a different filesystem from the checkpoint, so the weights were copied. Put both on the same filesystem. |
| Qwen3.5 logs "falling back to its reference PyTorch implementation" | Optional fused kernels (`causal_conv1d`, `flash-linear-attention`) are not installed. Output is correct, only slower. |
| Out of memory while loading or generating | Another process uses the GPU, or the budget is too small. Free GPU memory or raise `--resident-mib`. |
| The answer starts with `<think>` | Qwen3 thinking mode is on. Pass `"chat_template_kwargs":{"enable_thinking":false}`. |

The Transformers worker is a generic path for trying models. It runs one session per model with
eager attention and samples on the CPU with the same rules as the native packages. [docs/running-models.md](running-models.md) covers the native
model packages with batching and device-specific operators.
