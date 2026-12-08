# Resolved plans and model-owned verification

## Activation and instance ownership

A test package edits the plan it receives during LOAD. It attempts to replace its selected adapter and to remove its batch requirement. Both the service and the offline SDK retain the selected adapter and return 6 for input 5. Both reject a second package that declares batched steps and supplies no implementation. The service records that instance in backoff. The Python worker files and the Rust controller are identified separately in the summary. [SDK and service results](ownership.json.gz) · [Worker sources and digests](summary.json)

A CUDA worker timed out while holding a fixed 416 MiB grant. Its late output was 6. The original pipe closed. A replacement using the same plan and request ID returned 14 and then 18 on a subsequent request. Stopping it left no resident grants. [Worker identities and lease receipts](replacement.json.gz)

## Frozen generation panels

A single RTX 5060 Ti ran the six primary panels serially, with batch one, four warmup requests per start and worker CPU affinity 0–7. All 388 measured requests, including repetitions, matched the archived input and output token IDs. Each column uses total tokens divided by total measured time. Decode excludes the first output token. Whole-request timing starts at the public service client. The comparison uses the previous highest recorded rate for each metric on the same frozen panel. Four of the twelve primary rates reached those highs. [Primary panel names, historical rates and trace digests](summary.json) · [Reference trace paths](../staged-models/summary.json)

| Release and panel | Requests | Decode tok/s | Whole-request tok/s | Decode vs prior high | Whole request vs prior high |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B MTP short | 48 | 365.50 | 329.87 | −0.215% | −0.468% |
| 0.8B MTP long | 128 | 359.44 | 344.57 | −0.172% | −0.223% |
| 4B XPress short | 42 | 248.56 | 217.83 | −0.086% | −0.076% |
| 4B XPress long | 64 | 124.13 | 119.01 | +0.038% | +0.028% |
| 8B DSpark short | 42 | 216.03 | 186.96 | −0.140% | −0.181% |
| 8B DSpark long | 64 | 111.93 | 98.95 | +0.006% | +0.015% |

The XPress package exposes one replaceable target verifier. Its dense BF16 implementation shares explicit attention mask rows across layers within a single forward. The release installs the selected callable before decoder warmup. The ordinary autoregressive profile reproduced all four eight-token controls and reported zero selected slots. Each profile retained a fixed 12,928 MiB CUDA and 2,048 MiB host grant. [Short service receipt](short-qualified-receipt.json) · [Long service receipt](long-qualified-receipt.json) · [Ordinary target controls](ordinary-target.json.gz)

Three fresh starts per XPress panel used identical release revisions. Pooling all 126 short and 192 long requests yielded 248.80 / 218.14 and 124.14 / 119.03 decode / whole-request tok/s respectively. The short decode runs spanned 248.56–248.92 tok/s, crossing the previous 248.77 high. All three long decode and whole-request rates reached their previous highs. The six per-start traces are included in this directory.

The 0.8B short timing probe recorded 99 dispatches across 48 requests. Their worker intervals accounted for 9.204 s out of 9.312 s measured at the client. The worker timer includes device waits. Of those worker intervals, 8.217 s were decode and 0.988 s prefill. The probe enables tracing, and its throughput is excluded from the primary comparison. [Step timings](mtp-short-trace.jsonl.gz) · [Probe configuration](mtp-short-trace-receipt.json)

Two optional 0.8B recipes changed a reference token. Reducing the last feed-forward computation to one position diverged at position 54 on a short request. Restricting the change to initial long seeds passed the short panel and diverged at position 194 on a long request. The other screened changes failed to establish a consistent throughput advantage. The primary runs used the existing 0.8B releases. [Candidate rates and first differences](summary.json)

## Other tasks and devices

A four-model CUDA replay co-scheduled generation, streaming Whisper, embedding and decision requests. The 18 peer responses matched their isolated controls. All six audio chunks met 120 ms, with a median of 31.03 ms and a maximum of 62.88 ms. Partial and final transcripts, token sequences, fixed grants and cancellation matched the preceding control. Each latency sample is one audio arrival. [Inputs and scheduling receipts](mixed.json.gz)

The Omni package selected separate vision, audio and text providers. Interleaved image and audio requests retained their outputs. Four CUDA service starts ran a pretrained DDIM image model under a 1,668 MiB GPU grant, producing 152 isolated and eight overlapping images with matching reference hashes. On the physical Intel NPU, the built-in device queue and an external queue ID executed the same three-step compiled denoiser. Both produced the same latent and recorded positive device time under a 145 MiB shared-memory grant. The NPU workload exercises device routing and compiled graphs. [Omni outputs](omni.json.gz) · [CUDA image samples](images.json.gz) · [NPU execution receipts](npu.json.gz)

## Replay

Build the staged release on the same filesystem as the original qualified XPress release. The builder links the original model files and copies the selected verifier implementation. AxonMill revision `2d81ca5` includes the target loader and grouped residual implementation. Select the new release in the deployment's model path and retain the original profile and prequalified grant. From the MuxRT repository root, replay the short panel against its frozen outputs.

```sh
python3 -m replays.benchmarks.stage_composition.xpress_package \
  "$QUALIFIED_RELEASE" "$STAGED_RELEASE" "$AXONMILL"
python3 -m replays.benchmarks.stage_composition.panel \
  "$DEPLOYMENT" replays/evidence/speculative-decode/qwen3-4b/short/muxrt_xpress.jsonl.gz \
  target/release/muxrt "$TRACE_DIR/short.jsonl.gz" --receipt "$TRACE_DIR/short-receipt.json" \
  --tokens 64 --stop-id 151645 --stop-id 151643 --worker-cpus 0 1 2 3 4 5 6 7
```

Use the corresponding long deployment and reference with a 256-token cap for the long panel. The worker needs the dependencies of the original qualified release. The primary panel receipts record the request policy and worker identity for all three model sizes.
