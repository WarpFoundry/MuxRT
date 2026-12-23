# Recurrent verification and instance ownership

## The package boundary

The 0.8B release binds one callable at the recurrent slot of its MTP verifier. At activation the provider computes the immutable FP32 negative exponential of each participating layer's decay weight. The layer retains the result as a nonpersistent device buffer. The same snapshot verifier reads that buffer on subsequent forwards. The engine selects the implementation and checks its receipt before accepting work. The package owns the tensor operation and its lifetime. The controller issues the usual work steps. The qualified targets use dense BF16 Qwen3.5 text weights and the existing INT4 draft vocabulary. Model weights are hard-linked to the source release. [Package builder](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/mtp_recurrent_package.py) · [Short activation receipt](suite/08b-short-receipt.json) · [Long activation receipt](suite/08b-long-receipt.json)

The machine controller retains the immutable deployment catalog and builds a typed copy for scheduler accounting. With 64 resolved plans the median time from launching the controller to a verified catalog reply fell from 77.50 to 75.73 ms. The corresponding medians for 1 and 16 plans were 2.23 to 2.13 ms and 19.82 to 19.46 ms. Each figure covers twelve separate processes per arm, with the launch order balanced. These measurements end before model workers start. [Measurements](catalog-startup.json) · [Benchmark](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/catalog_startup.py)

## Six frozen language panels

A single RTX 5060 Ti ran each panel serially with batch one, four warmup requests and worker affinity on CPUs 0–7. The primary runs used one controller binary. All 388 requests, including repetitions, matched their frozen input and output IDs. Rates use aggregate tokens and elapsed time. Decode starts after the first output token. Whole-request time includes the client round trip. Each historical high comes from the frozen reference or an earlier receipted trace of the same logical model, physical queue, request policy and sequences. The evidence directory for the current trials is excluded from the history search. The strict gate passed 5 of 12 comparisons. [Per-metric historical sources and paired results](suite-report.json)

| Panel | Requests | Decode tok/s | Prior high | Whole-request tok/s | Prior high |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B MTP short | 48 | 367.913 | 366.289 | 331.491 | 331.423 |
| 0.8B MTP long | 128 | 361.440 | 360.331 | 346.283 | 345.340 |
| 4B XPress short | 42 | 248.948 | 248.921 | 218.175 | 218.422 |
| 4B XPress long | 64 | 124.188 | 124.190 | 118.886 | 119.082 |
| 8B DSpark short | 42 | 216.176 | 216.332 | 187.057 | 187.300 |
| 8B DSpark long | 64 | 111.916 | 111.934 | 98.907 | 98.946 |

On the prior controller the production 0.8B package raised short decode from 365.49 to 367.63 tok/s and long decode from 359.52 to 361.86 tok/s against contemporary controls. The primary run on the new controller reached the four historical highs. The short whole-request margin was 0.068 tok/s. The earlier production-package run reached 331.41 tok/s, slightly below that particular high. The larger models retain their previously qualified providers. An exploratory 8B short run used the reference for a different draft tree and stopped at the first mismatched sequence. The primary run used the established masked-tree reference. [Control, screening and production rates](comparisons.json) · [Raw trials](suite)

## Workload and device checks

- Four CUDA models ran together under the same fixed grants in both arms. Each of four fresh starts ran six audio chunks and eighteen coincident generation, embedding and decision requests. Partial and final transcripts, generated IDs, vectors and decisions matched across arms. The bound and control arms both met every 120 ms audio deadline. Their pooled audio P95 values were 75.39 and 63.91 ms respectively, with twelve audio observations per arm. Generation reached 350.53 and 349.14 tokens per active second respectively. Within each controller version the arms used the same inputs and grants. The second pair reversed the run order. [Latency by role and start](comparisons.json) · [Four-model responses](mixed.json.gz)
- The MTP verifier preserved the explicit EOS policy across 48 requests. Two interleaved sessions each produced the expected 256 tokens, and stopping the worker released its grants. [EOS trace](suite/explicit-stop.jsonl.gz) · [Session and grant receipts](interleaved.json.gz)
- The Omni Thinker selected audio, vision and text implementations. Its image, audio and combined inputs matched its reference. The CUDA DDIM model produced 160 images across four service starts, including eight overlapping requests. All image hashes agreed with their direct reference. Two queue registrations ran a three-step compiled fixture on the same physical Intel NPU. Both held 145 MiB in the shared memory domain and produced identical latents. [Omni receipt](omni.json.gz) · [CUDA images](images.json.gz) · [NPU receipts](npu.json.gz)
- The checkpoint codec tests compare a cold plan to its activation, change the device or selected provider, and exercise explicit portability. The CUDA SDK replay checked refusal between private named profiles and transfer between compatible profiles. The service replay used a legacy elastic catalog to exercise parking and restoration under pressure. With fixed grants enabled the same 425 MiB fixture correctly refused the second 420 MiB launch while only 5 MiB remained available. [Codec tests](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/package_checkpoint_codec.py) · [Named-profile SDK receipts](profile-checkpoints.json) · [Elastic service and SDK receipts](package-checkpoints.json)

## Reproduction

Build the short and long packages independently from their matching static-gain releases. Use the AxonMill runtime sources from commit `93271c5`. Keep the destination on the same filesystem as the source. The primary 0.8B release received 5,258 MiB on CUDA and 4,096 MiB on the host for both panels. The deployment chooses the release path and the worker environment.

```sh
python3 -m replays.benchmarks.stage_composition.mtp_recurrent_package \
  "$SOURCE_RELEASE" "$DESTINATION" "$AXONMILL/axonmill/runtime"

python3 -m replays.benchmarks.stage_composition.panel \
  "$SHORT_DEPLOYMENT" replays/evidence/speculative-decode/qwen35-08b/short/resident_width3.jsonl.gz \
  target/release/muxrt "$TRACE/08b-short.jsonl.gz" --receipt "$TRACE/08b-short-receipt.json" \
  --mtp --tokens 64 --worker-cpus 0 1 2 3 4 5 6 7

MUXRT_COOPERATIVE_YIELD=1 python3 -m replays.benchmarks.stage_composition.panel \
  "$LONG_DEPLOYMENT" replays/evidence/stage-composition/whole-release/reference-08b-long.jsonl.gz \
  target/release/muxrt "$TRACE/08b-long.jsonl.gz" --receipt "$TRACE/08b-long-receipt.json" \
  --mtp --tokens 256 --stop-id 248046 --worker-cpus 0 1 2 3 4 5 6 7
```

To reproduce the historical gate, use this checkout's evidence archive and the committed suite. Exit status 1 records one or more rates below their historical highs.

```sh
python3 -m replays.benchmarks.stage_composition.whole_release_report \
  --runs replays/evidence/stage-composition/plugin-boundaries/recurrent-verifier/suite \
  --prior-archive replays/evidence --require-highs
```
