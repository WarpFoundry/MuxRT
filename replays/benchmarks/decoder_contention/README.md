# Shared GPU contention replay

The paired test measures the time an urgent two-class CUDA projection waits for its first dispatch while a warm Qwen3-4B XPress worker generates 160 tokens. Both models keep their private fixed allocations. Each process runs its isolated controls before five overlapping trials. The client submits the decision 85 ms after submitting generation. A trace assertion checks that the decision actually ran during generation. The service uses the interactive policy and a 42 ms cooperative slice.

Use a GPU-compatible staged XPress package with a package-local `dflash_block.py`, a cooperative model worker interpreter and a release MuxRT binary. Staging uses temporary hard links on the package filesystem. The benchmark copies the selected decoder into the staged package. The panel contains the exact tokenized input used for the published run.

```sh
receipts=replays/evidence/small-gpu/decoder-contention
run_dir=$(mktemp -d)
git show 56f4675:src/plugins/llm/decoding/dflash_block.py > "$run_dir/before.py"
for trial in old1 new1 new2 old2; do
    decoder=src/plugins/llm/decoding/dflash_block.py
    case "$trial" in old*) decoder="$run_dir/before.py";; esac
    python3 -m replays.benchmarks.decoder_contention.replay \
        "$XPRESS_PACKAGE" "$receipts/panel.jsonl" "$MUXRT_BIN" "$MODEL_PYTHON" \
        "$run_dir/$trial.json" --decoder "$decoder"
done
```

On the RTX 5060 Ti the pooled median of ten foreground waits per implementation was 43.98 ms before and 14.62 ms after checking whether another verification round fits. Background completion changed from 458.88 to 462.63 ms. The four runs have matching isolated output token digests and each compared every mixed generation with its isolated control. The input, binary, manifest and decoder identities, host worker intervals and dispatch durations are in the [trial receipts](../../evidence/small-gpu/decoder-contention). This short-input comparison measures warm contention only.

## Streaming speech alongside other tasks

The independent four-model replay uses an 11-second JFK recording. Every two seconds it makes the captured samples available, with a final one-second chunk. Generation arrives 80 ms before each chunk boundary, embedding 10 ms after and the projection 20 ms after. The replay verifies the audio hash, ordered input, final transcript tokens, peer outputs and released session/workspace reservations. Audio lag measures the interval from scheduled availability to the service response, including queueing and inference. The projection provides a reproducible short decision workload.

```sh
python3 -m replays.benchmarks.decoder_contention.mixed \
    "$MTP_PACKAGE" "$WHISPER_PACKAGE" "$BGE_PACKAGE" "$JFK_WAV" \
    "$MODEL_PYTHON" "$MUXRT_BIN" "$run_dir/mixed.json"
```

The [four-model receipt](../../evidence/small-gpu/decoder-contention/mixed.json) uses the Qwen3.5-0.8B MTP INT8 draft profile. Its longest chunk lag was 429 ms. The separate [fixed](../../evidence/small-gpu/decoder-contention/audio-fixed.json) and [elastic](../../evidence/small-gpu/decoder-contention/audio-elastic.json) resource snapshots come from `replays.integration.audio_input`, which also exercises rejected input, retry and cancellation.

## Per-chunk response targets

The [paired stream report](../../evidence/small-gpu/stream-response/summary.json) compares the same warm four-model deployment with and without an append target. The target of 120 ms was selected from the paced isolated final response (76 ms) plus approximately one configured 42 ms service slice. The receipts count client lag from scheduled audio availability, including submission and transport. The scheduler measures its target from acceptance. The per-turn timestamps use a single service clock. `competing_dispatch_ms` is the part of peer dispatch intervals that overlaps the accepted chunk through its last ASR step. Peers' host/worker dispatch intervals include transport and device execution.

The run order on the RTX 5060 Ti was off, on, on, off. All four used the same release binary (SHA-256 `2bf878f03da650d1a0f6de323f2d32fda492e37954ac54bd67f667352cf54f65`). Each run used its own warmed isolated controls. Fixed allocations and input arrivals were identical. The six-chunk paced isolated run also kept all four models resident. Its attribution build had the same trace fields and omitted the new scheduling policy.

```bash
replay=(python3 -m replays.benchmarks.decoder_contention.mixed "$MTP_PACKAGE" "$WHISPER_PACKAGE" "$BGE_PACKAGE" "$JFK_WAV" "$MODEL_PYTHON" "$MUXRT_BIN")
"${replay[@]}" "$run_dir/isolated.json" --isolated-stream
for trial in off1 on1 on2 off2; do
    flags=()
    case "$trial" in on*) flags+=(--response-target-ms 120);; esac
    "${replay[@]}" "$run_dir/$trial.json" "${flags[@]}"
done
python3 -m replays.benchmarks.decoder_contention.stream_report "$run_dir"
```

The report compares partial outputs, final token IDs, grants and scheduled arrivals across runs. Each mixed run also checks peer outputs against controls and cancels a live stream. Generation tokens per active second divides the number of output tokens by the summed elapsed durations of generation requests. This excludes idle gaps in the offered load. There were two mixed trials per setting on one recording. Results characterize this load and device.
