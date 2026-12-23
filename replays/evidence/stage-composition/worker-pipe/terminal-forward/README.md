# Binding plugins and starting a terminal forward

The Rust service and SDK negotiate the first command with the activated runner. An ordinary callable uses one command. Cooperative runners retain their declared session boundaries. A selected stage can be bound before a task adapter or a decoder captures its implementation. The instance keeps its device allocation receipt independently of the mutable plan and model context. [Protocol](../../../../../docs/interfaces.md) · [Model packages](../../../../../docs/model-packages.md) · [Layer diagram](../../../../../docs/multi-model-execution.md#from-a-deployment-to-a-running-request)

## Single-call crossover

Client-to-final-result latency on this machine. Each case ran on four fresh service starts per controller in ABBA/BAAB order. Each start warmed the case 20 times and measured 180 calls. The CPU fixture returns the length and sum of a list. The CUDA fixture computes a two-class matrix projection on the GPU and returns its class. Both controllers used the same package per case. The previous controller ignores the optional load-time capability. All outputs were checked. [CPU samples](cpu.json.gz) · [CUDA samples and grants](gpu.json.gz) · [Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/terminal_forward.py)

| Input | Previous median, µs | Current median, µs | Previous P95, µs | Current P95, µs |
|---|---:|---:|---:|---:|
| 1 integer | 51.43 | 42.91 | 56.35 | 50.31 |
| 64 integers | 52.52 | 45.36 | 58.83 | 49.49 |
| 4096 integers | 335.57 | 327.06 | 415.08 | 416.14 |
| CUDA class 0 | 125.68 | 105.42 | 142.04 | 114.97 |
| CUDA class 1 | 124.32 | 104.82 | 146.25 | 114.09 |

To reproduce, invoke the replay module with the previous release binary, current release binary and a new gzip output path. Add `--worker /path/to/cuda-python` for CUDA. The recorded client and controller were pinned to host CPUs 8–11. Each timed GPU experiment held the same exclusive host lock. A preliminary encoder that rebuilt the input JSON slowed large CPU requests. The selected encoder borrows the request when negotiating the new path.

## Cooperative execution and resource ownership

| Workload | Measured behavior |
|---|---|
| Generation, ASR, embedding and decision on one GPU | Two starts per controller. Six audio arrivals and 18 peers per start. All peers matched their controls, cancellation passed and fixed grants stayed stable. Worst audio lag was 68.64 ms before and 63.60 ms after against a 120 ms target. Decision P95 was 12.48 and 14.21 ms over 12 decisions per arm. The slowest candidate decision spent 13.07 ms waiting for an embedding turn. The separate release check is recorded independently. [Mixed traces](mixed.json.gz) |
| Multimodal Thinker on CUDA | Image, audio and combined input matched the archived token IDs and the resident reference. Concurrent image and audio requests each returned their isolated output. The qualification covers text output. [Inputs, outputs and timings](omni.json.gz) |
| Pretrained image diffusion on CUDA | The graph-backed forward and prepared DDIM step matched Diffusers on 38 seed/schedule pairs. Four starts delivered 152 isolated images and 8 interleaved images, checked by float-image digest. [Stage bindings, grants and outputs](images.json.gz) |
| Physical Intel NPU | One native classifier ran 301 measured requests and matched the SDK. A separate Python-package denoiser activated three compiled graphs. The device reported 367476 backed bytes under its 145 MiB shared-domain grant, and SDK and service returned the same latent. [Native classifier](npu.json) · [Package graph activation](device-provider.json) |
| Package independence and error isolation | A minimal installation loaded a dense and a packed denoiser and drove independent packages through CLI, standalone SDK and service. A malformed result was isolated from a live session and healthy batch peers. [Installed packages](installed-final.json) · [Errors and retries](invalid-results.json) |

## Frozen language panels

Each release measurement used the same plan, revision, fixed grant, worker CPU list, stage bindings, request policy, prompt IDs, output IDs and repeats as its archived panel. Decode throughput counts tokens after the first token divided by decode time. Request throughput counts all returned tokens divided by request wall time. Both rates pool tokens and times across the panel. Differences are relative to the historical maximum for that metric; a maximum is a strict acceptance threshold, not an estimate of a run-to-run effect. [Previous qualification](../../activation-boundaries/language-summary.json) · [All rates, runs and sample counts](summary.json)

| Panel | Requests | Decode tok/s | Request tok/s | Decode vs peak | Request vs peak |
|---|---:|---:|---:|---:|---:|
| [08b-long](language-release/08b-long-receipt.json) | 128 | 359.94 | 345.20 | -0.034% | -0.040% |
| [08b-short](language-release/08b-short-receipt.json) | 48 | 365.45 | 330.30 | -0.229% | -0.339% |
| [4b-long](language-final/4b-long-receipt.json) | 64 | 123.91 | 118.81 | -0.142% | -0.138% |
| [4b-short](language-release/4b-short-receipt.json) | 42 | 248.28 | 217.66 | -0.196% | -0.152% |
| [8b-long](language-final/8b-long-receipt.json) | 64 | 111.50 | 98.58 | -0.108% | -0.103% |
| [8b-short](language-release/8b-short-receipt.json) | 42 | 215.68 | 186.70 | -0.167% | -0.204% |

The release column uses the last scheduled start of each panel, selected by run order. Earlier measurements made during integration are preserved separately. See the [worker source digests](worker-digests.json). The single-call crossover measures controller command dispatch. The language panels exercise cooperative model packages and cannot attribute throughput to that optimization.
