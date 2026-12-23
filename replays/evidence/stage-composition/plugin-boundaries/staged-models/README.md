# Stage selection in package-owned inference

The deployment selects a release and profile. The plan resolves compatible stage providers. During LOAD the worker installs their callables and reports its actual bindings. The owner of the model state sets the call order and the points at which execution can yield. Model-specific providers in this comparison belong to the release. The machine scheduler supplies the fixed grant and dispatch budget. [Architecture](../../../../../docs/multi-model-execution.md) · [Package ABI](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/model-packages.md#python-stage-implementations)

## Language models

On one RTX 5060 Ti the MuxRT service reproduced all 388 reference token sequences. Each panel used four warmups, a single request in flight, CPU affinity 0–7, the original prompts, stop IDs and output cap. The receipts identify the worker, selected providers, grant and controller. Per-metric throughput uses total tokens divided by total elapsed time. The historical comparison uses the higher of the two rates recorded for that metric in the preceding summary. The small differences come from one measured start per panel. [Reference identities and rates](summary.json) · [Previous results](../summary.json)

| Model and input | Requests | Decode tok/s | Whole request tok/s | Decode vs peak | Whole request vs peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B MTP, short | 48 | 365.22 | 329.72 | −0.291% | −0.514% |
| 0.8B MTP, long | 128 | 359.72 | 344.83 | −0.096% | −0.149% |
| 4B XPress, short | 42 | 248.44 | 217.82 | −0.132% | −0.078% |
| 4B XPress, long | 64 | 123.89 | 118.80 | −0.153% | −0.148% |
| 8B DSpark, short | 42 | 216.33 | 187.30 | +0.135% | +0.116% |
| 8B DSpark, long | 64 | 111.93 | 98.93 | +0.276% | +0.253% |

The 0.8B and 4B services retained their qualified packages. Each 8B service used the staged package with the same weights and fixed grants of 15,360 MiB CUDA and 2,048 MiB host. The verifier reuses masked query rows within one target forward. Each DSpark request owns its bounded draft cache. The short release also exposes its existing tree projector. Ordinary autoregression binds only verifier attention. Four eight-token requests matched the original autoregressive target. [Short receipt](8b-short-receipt.json) · [Long receipt](8b-long-receipt.json) · [Autoregressive controls](ordinary-target.json.gz)

The screening results are separate from the six final panels. The summary records the original control, shared rows alone, initial stage binding, repeated binding, bound draft storage, final packages and a shared-attention-only companion on the rebuilt controller. The initial bound short run reached 212.17 decode tok/s. Both runs with shared rows and bound draft storage exceeded the preceding 8B short and long peaks. These timings do not establish a universal gain from plugin dispatch.

Rebuild each staged package from its corresponding qualified dense FP8 release. AxonMill commit `bd1a6f1` supplies the shared-row implementation. The service replay takes the reference file recorded for the panel in the summary.

```sh
python3 -m replays.benchmarks.dspark.stage_package "$QUALIFIED_RELEASE" "$STAGED_RELEASE" \
  --attention "$AXONMILL/axonmill/runtime/masked_query_groups.py" --buffer-draft
```

## Speech and four-model scheduling

A package-owned Whisper worker imported its selected decoder-turn provider at LOAD. The waveform graph stayed inside the encoder. On seven solo inputs the two workers produced identical tokens, text and finish reasons under the same 936 MiB CUDA grant. Cases included silence, a 30-second clip, a different language prefix, a one-token cap and a repeated request. [Speech outputs and receipts](speech.json.gz)

The mixed replay compares the installed two-layer encoder and four-token decoder with the same package configuration after extracting the decoder turn. Generation, speech, embedding and decision models run concurrently. The 11-second audio stream shares its six audio boundaries with 18 peer arrivals. A preliminary control failed admission with 950 MiB observed against its 936 MiB grant. The matched replays allocated 384 MiB of that same grant for allocations outside the private pool. The total grant stayed fixed. [Control trace](mixture-control.json.gz) · [Bound decoder trace](mixture-bound.json.gz)

The four-model runs matched each other on the final and partial speech results, generated token sequences, embedding vectors and decisions. Both completed cancellation with their fixed grants intact. Audio median / maximum moved from 29.22 / 63.11 ms to 30.75 / 62.31 ms. All six chunk completions in each run met the 120 ms response target. The summary reports all four roles. Each distribution has six observations. [Arrival and completion times by role](summary.json)
