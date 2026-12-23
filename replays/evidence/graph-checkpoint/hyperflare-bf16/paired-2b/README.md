# Qwen3.5-2B on RTX 5060 Ti 16 GiB, 2026-12-23

The installed [0efcfcf2 bundle](../installed-0efcfcf2/bundle/) ran both
AxonMill 02037ec imports. Each import started its own Hyperflare 0.7.8
process from the same locally built BF16 core. We alternated requests
between the two engines, with a 1024-token context, one session, greedy
decoding, BF16 weights and KV, no pruning, drafting or prefix reuse.
The timing panel supplies token IDs only. The weight audit matched
3,763,655,360 bytes and all 25 shard hashes against the
[rebuilt 2B deployment](../rebuilt-cores/2/).

Each graph ran the 30 timing requests, the 384 development questions
and the timing panel again. Each length has two warmups and eight measured
requests per round. We report the range of four medians per length.
Memory is the highest per-process reading sampled at 10 ms intervals in
separate runs. The base deployment budget of 4,112 MiB is a planning
limit rather than a memory measurement.

| Layer views | Checks passed | First token at 512 (ms) | Next 15 (ms) | Decode gain | Sampled MiB |
|---|---:|---:|---:|---:|---:|
| Full | 24/24 | 36.15–36.41 | 113.41–113.48 | 26.5% | 5,776 |
| Hyperflare alongside full | — | 36.86–37.01 | 143.43–143.58 | — | 3,814 |
| Base | 24/24 | 36.21–36.73 | 134.30–134.49 | 6.8% | 3,792 |
| Hyperflare alongside base | — | 36.77–37.56 | 143.47–143.60 | — | 3,814 |

Checks cover both service metrics at 16, 128 and 512 input tokens in
four runs. Gains average the four paired throughput changes at 512.
Device-only 512 medians were 35.37 ms with full views and
35.40–35.43 ms with base views.

Both profiles scored 131/384 against 130/384. MuxRT gained questions
715, 4832 and 2737 but lost 7324 and 7152. The two archived reference
runs add 11012 to the required set. MuxRT also lost 203, 7324 and 7152
against the original source model. On base, question 4896 had different
reference log probabilities across restarts with the same chosen token.
Full exceeded the peer memory measurement by 1,962 MiB.
Neither profile passes release checks.

## Recheck the captures

From this directory, pass the frozen 384-question file to the checker.

```sh
bash recheck.sh /path/to/questions.json full
bash recheck.sh /path/to/questions.json base
```

Each prints `false` and returns 1 after reproducing the saved report
and verdict. Missing or changed inputs can also cause an early error.
The checker verifies the panel digest, installed binaries, weight hashes,
peer settings and alignment of archived answers. The abbreviated source
rows come from [AxonMill's source panel](https://github.com/WarpFoundry/AxonMill/blob/09afc1d/evidence/precision-interactions/source-panel/verified2.json).
To collect new data use [run-paired.sh](../../../../benchmarks/decoder_panel/run-paired.sh)
with `--fresh-peer LAUNCHER`, adding `--base-only` before it for base.

The reference used a local BF16 build with FP8 prefill disabled and
top-k 1. The build used Torch 2.14.1+cu132, Transformers 5.23.0,
FlashInfer 0.7.6.post1 with selected components from 1d45cfcf and
CUTLASS DSL 4.8.1. See core.sha256 for the exact deployment fingerprints.
Repeated starts check this build only. Different builds with identical
weights have changed answers.
