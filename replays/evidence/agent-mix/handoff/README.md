# Demand-driven prefill handoff

The rc14 Linux build (02c080c2, archive SHA-256
`fe158cfafb54690bf852a2c7cac7a163c6dab2cbf113583152ce5b68fe5db768`)
uses the existing [scheduler notification](../../../../docs/interfaces.md#cooperative-response-to-a-competing-arrival).
On the RTX 5060 Ti 16 GiB, Qwen3-4B kept the default 256-token
prompt limit. No request specified a smaller cap.

## Controlled arrivals

The [trace](overlap.json.gz) alternates speech priorities 0 and 4
for 16 prompts in three passes with cooperative response enabled.
Whisper-tiny arrives 10 ms after the chat request. Each trace row
includes phase, dispatch and completion in microseconds and work count.
Hint timestamps share the dispatch clock. The client times are relative
to planned arrivals. All 48 priority-4 cases completed speech between
a layer pause and the final prompt commit. All 48 equal-priority cases
completed prefill without interruption. The median notification to
speech dispatch interval was 1.81 ms and its maximum was 11.44 ms.

| Priority | Speech median | Speech maximum | Mean chat first token |
|---|---:|---:|---:|
| 0 | 107.76 ms | 146.55 ms | 94.08 ms |
| 4 | 20.28 ms | 40.44 ms | 111.62 ms |

## Periodic arrivals

We held speech priority at 4 and switched only the service hint in
[on](auto1.json.gz), [off](base1.json.gz), [off](base2.json.gz),
[on](auto2.json.gz) order. Each mode includes 120 scheduled speech
requests and 32 generations of 64 tokens under the [300 ms workload](../dual/README.md).
All transcripts had zero word errors and all chat tokens matched the
isolated native fixture. Each run peaked at 8,996 MiB in NVML samples.

| Hint | Speech P99 | Speech maximum | Mean chat tokens/s |
|---|---:|---:|---:|
| Off | 55.56 ms | 59.57 ms | 43.66 |
| On | 42.94 ms | 45.01 ms | 43.53 |

The [summary](summary.json) shows a 22.7% reduction in pooled speech P99
with a 0.3% reduction in mean chat throughput. Two runs per setting are
sensitive to arrival alignment. This comparison does not isolate kernel
cost or establish an external engine advantage.

## State lifetime

The [direct CUDA test](pages.json.gz) forced two batched sessions to
pause after layers 4 and 8. Both reported zero committed prompt tokens.
One was cancelled and a third request ran to completion before the
survivor resumed. Both completed outputs matched their 64-token references.
Fixed pool usage stayed unchanged. The native CPU test additionally
checks duplicate, failed and non-advancing resumes and page reclamation.

The [shared service](shared.json.gz) matched 3,072 tokens across 48
requests with batch width two on all three text models. The [modal
outputs](modal.json.gz) matched the [residency fixture](../residency/modal.json).

## Reproduction

Follow the [rc13 setup](../prefill/README.md) through prepare using
the rc14 archive and a fresh deployment. Run from the repository root.

```bash
export MUXRT_COOPERATIVE_YIELD=1
python3 "$T/prefill_overlap.py" "$BIN" "$CAT" "$MODELS" "$JFK" overlap.json
for trial in auto1 base1 base2 auto2; do
    flag=1
    if [[ "$trial" == base* ]]; then flag=0; fi
    MUXRT_COOPERATIVE_YIELD=$flag python3 "$T/dual.py" native "$BIN" "$CAT" "$MODELS" "$JFK" - - - "$trial.json" --period 300
done
python3 "$T/handoff_pages.py" "$DEPLOY" > pages.json
python3 "$T/shared.py" "$BIN" "$MODELS" replays/evidence/native-multi/*/a1.json.gz > shared.json
python3 "$T/modal.py" "$ARCHIVE" "$MODELS/Qwen2.5-Omni-3B" "$MODELS/ddpm-cifar10-32" "$JFK" > modal.json
diff <(jq -S .outputs modal.json) <(jq -S .outputs replays/evidence/agent-mix/residency/modal.json)
gzip -n {overlap,base1,auto1,auto2,base2,pages,shared,modal}.json
python3 "$T/check_handoff.py" .
python3 -m tests.plugins.native_generation
```
