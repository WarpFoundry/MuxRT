# Fresh Hyperflare comparisons on 24 December 2026

We ran Qwen3.5 text generation on one RTX 5060 Ti (16 GiB) with the
MuxRT 0.2.0 installation from 5ea78f6a and independent Hyperflare 0.7.8.
The development and holdout subsets each contain 384 MMLU-Pro questions.
Only the first was used to select the prefill policies. These subsets
do not measure full MMLU-Pro accuracy.

## Procedure

For 0.8B see the [two-panel installation test](../dual-panel-5ea78f6a/).
Requests alternated between services. For 2B and 4B we alternated processes
so that only one model occupied the GPU at a time. We ran the holdout
first, then the development questions. Each panel ran MuxRT Torch Export,
Hyperflare, MuxRT ONNX, then a fresh Hyperflare process. Each process
ran a timing round, answered the questions in both orders and ran another
timing round. At 16, 128 and 512 input tokens each round measured eight
requests after two warmups. We compared first-token and next-15-token
medians separately in each matched round. The services shared a tokenizer,
input IDs, BF16 weights and KV cache, FP32 recurrent state, one greedy
session and a 1,024-token context. Pruning, prefix reuse and speculation
were off.

We rebuilt Hyperflare using the [local preparation procedure](../rebuilt-cores/)
with persistent scheduler costs disabled and 7 GiB and 11 GiB service
limits respectively. All 25 and 33 weight files matched the previous
digests. The audit also compared the graph weights with the reference
shards. MuxRT used optional layer views and the [AxonMill 50111a6
policies](../installed-graphs-5ea78f6a/) without retuning. The installed
host, workers, checkpoint files and question results matched the earlier
MuxRT runs. Go client binaries can differ between builds. The runner
verified the pinned client sources before compilation.

## Results

| Model | Hyperflare dev | MuxRT dev | Dev misses | Hyperflare holdout | MuxRT holdout | Holdout misses |
|---|---:|---:|---:|---:|---:|---:|
| 0.8B | 106 | 109 | 0 | 107 | 112 | 0 |
| 2B | 131–132 | 136 | 0 | 141 | 144 | 1 |
| 4B | 189 | 190 | 1 | 200 | 201 | 0 |

On the 2B development set the first collection observed a different
Hyperflare choice on 4832 between orders. The old checker rejected the
recording before saving it. The full rerun recorded here reproduced that
change. A well-formed unstable run now returns a failing verdict and
retains the evidence. This is why we show the reference score range.

On the holdout, 2B lost 11074 against Hyperflare. The 4B second Torch
Export round took 84.93 ms to first token at 512 tokens against 84.74 ms.
All holdout decode checks passed. The [original BF16 controls](../holdout-5ea78f6a/)
show additional misses, including 531 on 4B. These comparisons cover
complete engine configurations. Small differences can vary on another run.

## Reproduce

Run the following commands here with Bash, jq, gzip and GNU coreutils.
The first command checks the four larger-model recordings. Exit 1 means
a failed engine comparison, while 2 indicates invalid evidence. The
other commands print the README rows. The small-model and source
controls have separate validation scripts linked above.

```sh
bash recheck.sh
bash timing.sh questions
bash timing.sh holdout
bash quality.sh
bash summary.sh
```

To repeat the measurement, [prepare the question files](../../../../benchmarks/decoder_panel/questions/)
and use the [graph runner](../../../../benchmarks/decoder_panel/run-graph-sequential.sh)
with the installed host and the rebuilt reference. Use a new output path
for each capture. The launcher must exec the audited local service on
127.0.0.1 port 18789 with weight verification enabled.

```sh
runner=../../../../benchmarks/decoder_panel/run-graph-sequential.sh
bash "$runner" --holdout --fresh-peer "$core" "$launcher" "$host" "$pair" "$build" "$inputs/holdout.json" "$new/holdout"
bash "$runner" --fresh-peer "$core" "$launcher" "$host" "$pair" "$build" "$inputs/questions.json" "$new/questions"
```
