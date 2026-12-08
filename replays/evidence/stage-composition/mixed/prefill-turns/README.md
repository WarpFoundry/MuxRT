# Resumable hybrid prefill under fixed GPU grants

The optional Qwen3.5 prefill provider checks a worker-owned yield hint between groups of decoder layers. A yield synchronizes the issuing CUDA stream and leaves the intermediate hidden tensor, positions and hybrid cache in the session. The final layer supplies the original MTP verifier with the complete normalized hidden sequence. The package keeps the original weights, draft head, kernels and verification graphs. The bound release installs the provider in the LOAD hook and retains the original single-turn forward when unbound.

## Results

| Final coincident crossover | Whole prefill | Bound provider |
| --- | ---: | ---: |
| ASR P95, ms | 79.70 | 57.51 |
| Generation P95, ms | 482.49 | 480.98 |
| Embedding P95, ms | 32.17 | 17.47 |
| Decision P95, ms | 32.44 | 17.55 |
| Active generation, tok/s | 284.68 | 284.74 |
| Missed audio targets | 0 | 0 |

Three of the 12 final generation requests yielded during prefill. The other nine finished prefill in one dispatch. Every coincident arm reproduced the reference tokens, partial transcripts, decision and embedding vectors. The historical coincident short-task P95 values were 19.16 ms for embedding and 19.47 ms for decision. The previous bounded-audio run achieved 478.97 ms generation P95 and 285.12 active tok/s. Its generation figures remain slightly better than this final crossover. Timing differences between independent starts are visible in the raw archive.

With paced arrivals, the two final audio responses took 54.90 and 59.64 ms, compared with 55.63 and 54.23 ms under whole prefill. Generation throughput was 284.56 versus 283.20 active tok/s. Every audio boundary met its 120 ms target. These results show sensitivity to the arrival sequence.

| Solo panel | Original archived tok/s | Earlier MuxRT replay tok/s | Whole prefill this run tok/s | Bound provider tok/s |
| --- | ---: | ---: | ---: | ---: |
| GSM8K confirmation, 128 requests | 290.12 | 292.01 | 292.06 | 293.53 |
| Mixed-topic holdout, 40 requests | 275.02 | 276.25 | 275.69 | 278.08 |

Each of the 168 outputs matched the frozen MuxRT sequence for its input and repeat. Five forced-yield probes matched all 50 compared tensors per input after 11 yields apiece. On the 93-token prompt, a separate in-worker timing with no competing request measured 18.19 ms median whole prefill and 18.23 ms for the bound provider over 12 calls each. The larger verifier slice and the prefill checks are independent changes. The mixed tuning series includes two-layer and four-layer checks with the original verifier slice.

## Workloads

The RTX 5060 Ti ran one service at a time. Four-model tests used the same fixed GPU grants throughout, with 5365 MiB for generation, 936 MiB for Whisper, 1824 MiB for embedding and 1624 MiB for the decision worker. The service used a 42 ms slice, the 120 ms audio response target and cooperative yield hints. All configurations used the same base release and executable. The control used whole prefill, four verifier rounds and a 32 ms package budget. The other configurations checked prefill after four layers, after two layers, or after two layers with up to eight verification rounds and a 64 ms package budget. The service can give a smaller budget. CUDA synchronization takes place at an actual yield. All runs reused the bounded Whisper and packed BGE providers.

Each simultaneous start issued six requests per role. Percentiles measure scheduled arrival through client delivery. The raw archive retains the whole tuning series in execution order. The final crossover used two starts per arm, in bound/whole/whole/bound order, with the provider installed by the release's LOAD hook. Nearest-rank P95 is the maximum of 12 observations in this crossover. The additional paced crossover started generation 80 ms before each audio boundary.

The two solo service panels used the historical 64-token budget, warm-up counts, prompts and repeats. The confirmation panel had eight prompts and 128 measured requests. The mixed-topic holdout had eight prompts and 40 requests. Each arm used one fresh service per panel. Request throughput includes delivery to the client. The raw data also retains the intermediate eight-round candidate tested before moving provider activation exclusively into the LOAD hook.

An independent GPU test forced a return at every allowed boundary. It compared all 24 layers' KV or recurrent/convolution tensors, complete verified hidden states and shifted input IDs with the frozen decoder's original forward. It also compared the generated IDs, stopping result and verification counts. Inputs covered one token, a 93-token panel prompt, 512 tokens and two templated chats. Releasing a partially computed session freed its retained hidden tensor. The unbound runner returned a one-token response in one turn.

## Reproduction

Stage the frozen INT8-draft MTP release with `python3 -m replays.benchmarks.stage_composition.qwen_prefill_package SOURCE DEST --layers-per-check 2 --decode-rounds 8 --decode-slice-ms 64`. The builder hard-links existing release files and writes a new manifest. Run `replays.benchmarks.decoder_contention.mixed` with this release or the original release, the bounded-turn Whisper package, packed BGE package and original audio clip. Set `MUXRT_COOPERATIVE_YIELD=1`, use `--step-slice-ms 42 --response-target-ms 120` and pass `--coincident-arrivals` for the simultaneous workload. For solo generation use the panel command and reference files in the [historical service protocol](../../quantized-and-mtp/README.md).

Run `python3 -m replays.benchmarks.stage_composition.qwen_prefill_report replays/evidence/stage-composition/mixed/prefill-turns/trials.json.gz` to check fidelity, grants, bindings and rates from the [raw trials](trials.json.gz). The worker interpreter can run `replays.benchmarks.stage_composition.qwen_prefill_fidelity PACKAGE PANEL OUTPUT` as a module for the tensor comparison. [Summary](summary.json)
