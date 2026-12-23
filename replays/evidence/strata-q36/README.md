# E1: Strata q36 as a step program

This directory holds the E1 evidence. Strata's hand-written Qwen3.6-35B-A3B engine is built into a step program by the [archived E1 builder](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/strata_q36/README.md#restore-the-historical-adapter), and MuxRT validates, loads and executes that program through `step_so_worker`. The baseline is standalone Strata 0.1.62 (revision `58ee3227`), built from the same source. All figures come from [`replays/benchmarks/strata_q36/q36.py`](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/strata_q36/README.md).

- **Hardware:** one RTX 5060 Ti 16 GiB (`sm_120`, CUDA 13), 31 GB host RAM and 16 GB swap.
- **Model:** `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`.
- **MuxRT grant:** a 15330 MiB fixed-pool peak with 512 MiB outside the pool. This gives a 14688 MiB grant, of which 13987 MiB was used at the high-water mark.

| Check | File | Result |
| --- | --- | --- |
| Logits against Strata | `logits.json` | Byte-identical at 70 experts per layer (the same placement as Strata). At 71 experts: KL mean 2.96e-3, max 2.85e-2 nats; top-1 1.0. |
| Decode throughput (TPOT) | `throughput.json` | tg128: Strata 65.94 tok/s, MuxRT 65.64 tok/s (−0.45%), inside the 2% gate. pp512: 624.2 vs 617.5 tok/s (−1.08%). |
| Switching requests | `switch.json` | A after a reload is byte-identical. A after B keeps every token and every top-1 (KL mean 3.07e-3, max 2.96e-2). |
| Latency during a build | `budget.json` | A 15.9 s build of the same program. Decode mean 9.30 → 9.34 ms (+0.47%), p99 12.2 → 12.9 ms. |

## Logits

The engine places as many routed experts on the GPU as free memory allows. Inside MuxRT, free memory is the grant. With a 15330 MiB peak, both MuxRT and standalone Strata place 70 of 256 experts per layer, and the full logits rows (6 prompt tokens plus 64 generated tokens, 248320 columns) are byte-identical. A 15360 MiB peak places 71 experts per layer. That changes which experts run on the CPU pool and therefore the summation order: the logits differ slightly, but no top-1 token changes. The deployment's peak is thus part of the numerical identity of this program.

## Throughput

There were three alternating rounds. Each round ran Strata's `--bench-pp 512 --bench-tg 128` for three requests in one process, then the step program for three requests in one loaded worker with the same synthetic prompt. In both engines the first request of a process is the slowest, at about 52 tok/s for tg128. It then rises to about 75 tok/s, because the hybrid expert cache adapts its GPU slots to the routing.

## Switching requests

The engine's hybrid expert cache rebalances GPU expert slots from routing counts. It rebalances after each prompt and every 32 decoded positions, and the counts persist across requests: `Engine::reset` clears the recurrent state, not the slot placement. A request that follows another one may therefore run with a different placement than the same request in a fresh process. This is inherited Strata behaviour, and the rising throughput across requests above shows it in standalone Strata as well. The step program keeps it unchanged, because changing it would change the engine's inference behaviour. An unload and reload restores the initial placement, and the logits are byte-identical again.

## Latency during a build

`budget.json` records a run of the program builder while the served program decoded, writing to a scratch output directory:

- **Before:** 3 requests, the same 6-token prompt and 128 new tokens each.
- **During:** 13 requests, served while the build ran.
- **After:** 3 requests.

The build is an nvcc compile and link plus the manifest. It is CPU-bound, so this run bounds host-side contention, not GPU contention. The rebuilt library has the same source digest as the served one but a different library digest, because the nvcc build is not byte-reproducible. The manifest's `library_digest` is what identifies a program.

The first prefill before the build (122 ms) includes the cache's first rebalance. Later prefills take about 31 ms.

## Host memory

The CPU expert pool pins 18.75 GiB of host memory while the program is loaded. Loading takes 37–68 s, depending on the page cache. Each measurement ran with only one model process at a time.
