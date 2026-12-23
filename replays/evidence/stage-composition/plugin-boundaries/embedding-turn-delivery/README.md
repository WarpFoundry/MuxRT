# Package-selected handoffs for an embedding encoder

The BGE release can expose a host scheduling boundary after tokenization, or another after the device result has been copied to session-owned Python values. The worker binds the exported turn factory at activation. The usual encoder graphs, tokenizer, weights and fixed grants stay in the same worker. A pending yield hint can split a turn. Without a hint the worker delivers the output in its original turn. The scheduler uses the same cooperative protocol as the language and speech workers. [Turn binding](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/embedding_stage_worker.py) · [Host result provider](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/embedding_output_turn.py)

A result held for delivery remains private to its session. The worker reports encoded rows and tokens on the completed compute turn and announces `embedding_delivery` as its next phase. The subsequent delivery reports zero new work and returns the completed vectors. Four overlapping sessions held independently prepared inputs and host results across graph reuse. One was cancelled. The other three resumed in a different order and matched their one-turn controls, including token counts and row order. An incompatible forward dependency failed at deployment resolution. [Session checks](sessions.json) · [Rejected contract](incompatible.json)

## Foreground decision during a short embedding request

Two crossovers each ran control, candidate, candidate, control on the same RTX 5060 Ti. Each start served 48 paired requests. Decision submissions were delayed 0 to 4 ms from acceptance of a three-text embedding request. The table pools 96 foreground arrivals per arm. A handoff here means that the decision's entire recorded device turn fits between two consecutive turns of the same embedding request. Queue and embedding times use the service clock. Decision latency uses the client's monotonic clock. Each release also reproduced eight embedding controls at the shape thresholds and on the eager path. [Input](short-input.json) · [All client and service intervals](offsets.json.gz) · [Summary](offset-summary.json)

| Package | At prepared inputs | At host result | Decision queue P95 ms | Decision client P95 ms | Embedding service P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Row-turn control | 0 | 0 | 1.85 | 3.07 | 2.34 |
| Prepared inputs | 11 | 0 | 1.69 | 2.82 | 3.31 |
| Prepared inputs, second crossover | 7 | 0 | 1.68 | 2.69 | 3.03 |
| Prepared inputs and host result | 25 | 32 | 1.21 | 2.23 | 3.81 |

## Four concurrent models

Each cell below pools twelve coincident arrivals per role across two fresh four-model starts. Each arm retained the generation, ASR and decision plans and the same four physical grants. All candidate vectors and generated tokens matched the controls. A higher foreground priority alone cannot interrupt an already running GPU operation. A peer benefits from a package boundary only when it arrives in time to use it. [Mixed traces](mixed.json.gz) · [Pooled and per-start metrics](mixed-summary.json)

| Crossover and arm | ASR P95 ms | Decision P95 ms | Embedding P95 ms | Generation P95 ms | Active generation tok/s | Audio deadlines met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prepared, control | 35.25 | 12.59 | 12.26 | 371.82 | 361.56 | 12/12 |
| prepared, candidate | 36.13 | 12.56 | 12.24 | 370.78 | 363.25 | 12/12 |
| host-output, control | 37.02 | 10.29 | 13.08 | 371.47 | 361.88 | 12/12 |
| host-output, candidate | 38.38 | 11.79 | 15.20 | 371.93 | 362.30 | 12/12 |

The first host-result candidate start met 0/5 individual historical records across 200 matching starts. The language-only controller and workers came from the [preceding six-panel qualification](../../owner-routing/deployment-slices/README.md). This package comparison adds no isolated language measurements. The two handoff selections remain optional. The archive also retains the early prepared-input trial and two host-result screens before the delivery phase received distinct completed-work accounting. Their labels are `screen`, `delivery-screen` and `delivery-order-screen`. [Historical comparison](mixed-history.json)

## Reproduce

From the repository root, use the reference BGE package and its compatible architecture module. Supply the optional worker interpreter with CUDA support. The following commands create separate releases on the checkpoint filesystem.

```sh
python3 -m replays.benchmarks.stage_composition.embedding_package \
  "$SOURCE" "$PREPARED" "$ARCHITECTURE" --shape 4 32 --row-shape 4 352 \
  --cls-min-positions 2048 --shared-tokenizer --handoff-all-shapes
python3 -m replays.benchmarks.stage_composition.embedding_package \
  "$SOURCE" "$HOST_RESULT" "$ARCHITECTURE" --shape 4 32 --row-shape 4 352 \
  --cls-min-positions 2048 --shared-tokenizer --handoff-before-output
python3 -m replays.benchmarks.stage_composition.embedding_arrivals \
  "$PREPARED" "$HOST_RESULT" "$WORKER" target/release/muxrt \
  replays/evidence/stage-composition/plugin-boundaries/embedding-turn-delivery/short-input.json \
  offsets.json --repeats 6 --offset-ms 0 1 .25 2 .5 3 .125 4
```

Each final release additionally served nine input shapes through the shared service and the standalone SDK. Each service start recorded 24 timed requests per shape. All nine response hashes and fixed grants matched across both arms. [Hashes, service times, SDK identity and grants](service-sdk.json.gz)
