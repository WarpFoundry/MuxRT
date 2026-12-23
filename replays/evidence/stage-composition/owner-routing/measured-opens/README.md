# Ordering concurrent opens from measured turns

An optional interactive service policy orders fresh requests by observed opening cost when they have equal rank and arrived between the same scheduler advancements. Each queue keeps its ticket positions. A queue can use its measurements while another queue has a cold instance. An ambiguous placement preserves the cohort order. Timed groups continue through deadline scheduling. Dispatch still checks instance and memory admission. No model name or task-specific cost is part of the policy. [Usage](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/running-models.md#measured-ordering-for-concurrent-interactive-requests) · [Ordering tests](../../../../../src/platform/crates/dispatch/tests/admission/measured_order.rs)

## Gated GPU and CPU arrivals

The holder keeps the queue occupied until the service has acknowledged every submission. Embedding was submitted before decision in every trial, with the same priority. Both GPU workers received a cold request and a warm request before measurement. Each policy ran two service starts with 32 pairs per start on the RTX 5060 Ti. The shared-queue test ran BGE and a two-class CUDA projection used as the decision probe. The two-queue test inserted an independent CPU counter between them. Its fixture holds both queue IDs until release and performs the holding operation on the GPU. All outputs matched the isolated controls and every GPU grant stayed fixed. Times below run from the holder’s completion to the peer’s completion on the service clock. [Per-request timings, output hashes and grants](released-peers.json.gz) · [Summary](released-peers-summary.json)

| Queues | Policy | Decision first | Decision median / P95, ms | Embedding median / P95, ms | Mean across both requests, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| GPU | fifo | 0/64 | 2.74 / 3.32 | 2.03 / 2.53 | 2.41 |
| GPU | measured | 64/64 | 0.64 / 0.88 | 2.50 / 3.24 | 1.59 |
| GPU + CPU | fifo | 0/64 | 2.85 / 3.78 | 2.08 / 2.84 | 2.49 |
| GPU + CPU | measured | 64/64 | 0.78 / 1.14 | 2.92 / 4.42 | 1.91 |

The CPU overlapped at least one GPU turn in 64/64 pairs under measured ordering. In a separate start with only the initial demand load per worker, the first dispatch went to embedding. Decision ran first in 15/15 subsequent pairs. The policy can only use a warm observation after one becomes available.

## Four-model service

The same release executable ran both policies. Generation, streaming ASR, embedding and decision shared one GPU. Each policy used the same four packages, workers on cores 0–7, fixed grants, slice budget and frozen inputs. Two crossover blocks reversed the starting policy, giving four starts and 24 arrivals per role per policy. P95 uses nearest rank. Audio, decisions and generated tokens were checked against the frozen replay. Embeddings were compared element by element. [Raw service traces](mixed.json.gz) · [Per-start and pooled metrics, acceptance order and tail attribution](mixed-comparison.json)

| Metric | Default interactive | Measured interactive |
| --- | ---: | ---: |
| asr P95, ms | 37.27 | 37.16 |
| decision P95, ms | 8.93 | 10.84 |
| embedding P95, ms | 11.71 | 13.55 |
| generation P95, ms | 370.93 | 370.84 |
| Generation tokens per active second | 361.77 | 361.64 |

Both GPU peers had been accepted before either dispatch in 13/24 measured-policy arrivals. This count describes timing on the service clock. The trace does not record the scheduler advancement at acceptance or whether both timers were populated. Decision P95 spent 7.46 ms waiting for its first dispatch. Of this, 7.43 ms overlapped an ASR encoder input turn that started 0.30 ms before decision acceptance. Ticket ordering cannot interrupt a graph already running on the device. The measured policy missed 0 audio deadlines. Its last start met 0/5 prior records from 346 matching starts. The controlled and mixed workloads answer different questions. [Historical records](mixed-history.json) · [Development crossover traces](screens.json.gz) · [Development results](screens-comparison.json)

## Other execution paths

The six frozen 0.8B, 4B and 8B Qwen panels reproduced all 388 requests under the measured policy. 0/12 rates met their earlier maxima. The largest relative shortfall was 0.185%. [Per-panel values and historical sources](language.json) · [Raw runs and controller receipts](language)

The Intel NPU graph finished with its reference tolerance while the CPU replica handled the foreground request. The background CPU worker yielded after one of eight units. CUDA diffusion returned the reference latent values. The replacement CUDA worker returned 14 and 18 and released all grants. The opaque pruned INT8 release matched six chat results and the next-token distribution. The Omni image, audio and joint inputs ran under the fixture’s round-robin policy and reproduced its reference text. [Device and model receipts](devices.json.gz)

The Rust workspace passed 202 tests. The standalone SDK library passed 11 tests with service features disabled. Twelve Python tests passed for provider entrypoints and activation replacement. The device placement, binder ownership and fallback checks also passed. Seven offline timing-analysis tests passed. [Build identity and counts](qualification.json)

## Reproduction

Use a prepared numeric-JSON BGE package, the JFK input waveform, and a CUDA worker compatible with the package. Run from the MuxRT repository root. Repeat the gated test without `--cpu-peer` for one queue, and with `--warmup-calls 1` to test initial demand loading. The mixed replay accepts the same policy option.

```sh
cargo build --release --locked --bin muxrt
export PYTHONPATH="$PWD:$PWD/src"
for policy in interactive interactive-measured; do
  python3 -m replays.benchmarks.decoder_contention.queued_peers \
    "$BGE" "$WAV" "$WORKER" target/release/muxrt "$policy.json" \
    --rounds 32 --scheduler-policy "$policy" --cpu-peer
done
```
