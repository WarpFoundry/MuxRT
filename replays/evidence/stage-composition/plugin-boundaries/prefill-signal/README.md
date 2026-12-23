# Request-owned prefill handoff under shared GPU load

The machine scheduler requests a handoff. The instance records the first successful signal publication on the owning dispatch. The model package determines where it can return progress and owns the tensors required to resume. These changes add no worker protocol round trip. In this experiment only the interactive Qwen3.5-0.8B MTP release exposes the new boundary. Its recurrent verifier, memory grant and decoder stay fixed. The provider remains optional.

## Publication and return

An independent process wrote the same one-byte page the controller uses. A worker wrapper recorded its first positive poll. The benchmark then resumed the session and checked four generated tokens against the frozen reference. Each package ran 48 trials on a 93-token prompt, with four publication offsets, two idle intervals, and six observations per cell. All 96 trials observed the signal. The table uses the end of the write syscall as the publication timestamp. [Raw trials](signal.json.gz) · [All medians](signal-medians.json)

| GPU idle time | Nominal write offset | Median publication to return, control | Median publication to return, candidate |
| ---: | ---: | ---: | ---: |
| 750 ms | 0 µs | 4.079 ms | 1.407 ms |
| 750 ms | 800 µs | 3.400 ms | 1.050 ms |
| 0 ms | 800 µs | 0.169 ms | 0.442 ms |

At the 800 µs offset after idle, median publication to observation fell from 3.302 to 0.901 ms. The interval from observation to return was 0.097 and 0.121 ms respectively. Each median is computed independently. If the request arrives after normalization, the worker checks again at its next supported boundary.

The candidate retains its normalized tensor in the individual request. Two same-shape requests had distinct storage. Six cases matched all 50 reference tensors per case, including recurrent state, and matched the decoded output. The cases cover an explicit first-token stop, one-token input and neighboring prompt lengths of 92 and 94. A separate weak-reference check confirmed that dropping a partially completed request released its tensors. [Tensor and output checks](fidelity.json) · [Package patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/prefill-signal/candidate.patch)

## Four models on one GPU

The first crossover held the controller executable constant and alternated the two releases in ABBA and BAAB order. Each release had four service starts and 24 scheduled arrivals per role. The table gives pooled P95 from scheduled arrival to reply. All outputs, fixed-grant and cancellation checks passed. Neither arm missed an audio deadline. During the 24 generations the candidate returned at normalization five times. [Raw runs](mixed.json.gz) · [Per-start measurements and historical comparisons](mixed-summary.json)

| Role | Control P95 | Candidate P95 |
| --- | ---: | ---: |
| Speech recognition | 35.23 ms | 34.61 ms |
| Generation | 369.22 ms | 370.83 ms |
| Embedding | 13.33 ms | 11.60 ms |
| Decision | 10.49 ms | 8.28 ms |

Generation throughput during active requests was 362.20 and 362.23 tok/s. A separate ABBA run with the instrumented controller recorded two generation handoffs per arm. The host saw 4.779 and 6.281 ms from publication to receipt at a layer boundary in the control, and 1.566 and 1.051 ms at normalization in the candidate. The timestamp in a service trace identifies a successful host write. Only the independent process experiment above measured the worker's observation. The final instrumented candidate start reached one of five records across 402 matching historical starts, for embedding P95. The final control reached zero. [Instrumented runs](mixed-t.json.gz) · [Published intervals by owner and phase](published-intervals.json)

A concurrent CPU and Intel NPU replay assigned the hint only to the first CPU background dispatch. Its continuation and the overlapping terminal NPU forward carried no hint. The fallback foreground request completed on CPU. [Device intervals and numerical errors](npu.json)

## Solo service and compatibility

On the interactive 0.8B short panel, two quiet starts per arm reproduced all 48 frozen sequences per start. Three of the 48 inputs used the candidate's captured shape. Control and candidate pooled client throughput was 335.71 and 335.92 tok/s, and decode throughput was 372.34 and 372.16 tok/s. Request tracing and worker timing were disabled for these runs. [Per-start rates](solo-summary.json) · [Interactive service traces and receipts](solo)

Six standard panels separately exercised their existing MTP, XPress and DSpark releases on 0.8B, 4B and 8B models with the instrumented controller. All 388 outputs matched. None of the twelve decode and client throughput rates reached its historical maximum in this run. [Matched history](language.json) · [Standard service traces and receipts](language)

The host planner separates stage placement checks from construction of plugin launch options. Compared with the preceding planner, 158 local target profiles produced the same plugin options. For the 53 staged profiles, outcomes matched for all three memory backing modes. This checks manifest compatibility without loading model code. Separate service and SDK tests exercised real activations. [Planner comparison](planner-parity.json) · [Test counts and executable identities](verification.json)

## Reproducing the handoff

Use the original Qwen3.5-0.8B-MTP-Interactive-Position-Table release identified by the control receipt and apply the patch to a separate writable copy. Run the following from the repository with the release worker's Python environment and its usual model dependencies. Set `STOCK` and `CANDIDATE` to the two package paths. The reference contains the first input of the frozen MTP panel and its output from the isolated generation control in the four-model benchmark. [Input panel](../../../mtp-decode/qwen35-08b/panel.jsonl.gz) · [Generation control](../../owner-routing/batch-forecasts/mixed.json.gz)

```sh
evidence=replays/evidence/stage-composition/plugin-boundaries/prefill-signal
patch -d "$CANDIDATE" -p1 < "$evidence/candidate.patch"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MUXRT_COOPERATIVE_YIELD=1
for gap in 0 750; do
  python -m replays.benchmarks.stage_composition.prefill_signal_latency \
    "$STOCK" "$evidence/reference.jsonl.gz" "stock-$gap.json" --idle-ms "$gap"
  python -m replays.benchmarks.stage_composition.prefill_signal_latency \
    "$CANDIDATE" "$evidence/reference.jsonl.gz" "candidate-$gap.json" --idle-ms "$gap"
done
python -m replays.benchmarks.stage_composition.composed_prefill_states \
  "$CANDIDATE" "$evidence/reference.jsonl.gz" fidelity.json --norm-handoff --neighbor-lengths
```
