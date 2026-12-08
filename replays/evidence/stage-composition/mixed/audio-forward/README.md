# Audio decoder work versus device contention

The control runs the waveform encoder graph and four-step bounded Whisper decoder. The optional turn-report provider runs the same resident decoder and accounts for transfers, memory and device completion once at the end of each granted turn. The worker still checks the yield hint and remaining budget between tokens. The first input boundary, phase change or terminal result ends the turn. Model outputs retain the package's existing synchronization for greedy token selection.

The RTX 5060 Ti served one process group at a time. Each comparison used two independent starts per condition, with the same grant, frozen outputs and six requests in each role per start. Each width uses the corresponding historical Qwen3.5-0.8B INT4 MTP profile. Paced runs submitted generation 80 ms before each audio chunk. For simultaneous arrivals P95 is the maximum of 12 samples per role. Values below include client delivery except for the column explicitly measuring ASR dispatch occupancy.

| Arrival and provider | Final audio response, ms | Final chunk ASR dispatch, ms | Active generation, tok/s |
| --- | ---: | ---: | ---: |
| Paced width two, control | 64.39 / 56.44 | 46.20 / 46.40 | 324.71 |
| Paced width two, turn report | 50.93 / 54.76 | 45.77 / 44.80 | 324.96 |
| Paced width three, control | 67.12 / 59.02 | 47.92 / 46.84 | 335.29 |
| Paced width three, turn report | 52.89 / 53.29 | 43.66 / 45.78 | 335.08 |
| Simultaneous width two, control | 56.96 / 57.04 | 46.61 / 47.09 | 325.36 |
| Simultaneous width two, turn report | 59.13 / 55.32 | 43.48 / 44.70 | 325.89 |

On simultaneous arrivals ASR P95 increased from 57.04 to 59.13 ms, while embedding and decision P95 decreased from 18.37 and 18.45 to 16.40 and 16.80 ms. The per-turn report also reduced final audio response under the 48-request DDIM fixture from 50.51 / 48.44 to 43.51 / 44.85 ms. Each comparison completed 144 denoising steps per start with identical latents and transcripts. All five audio providers reproduced all seven reference cases and preserved the fixed 936 MiB device and 1040 MiB host grants.

## Other decoder providers

The separate experiment commit `5a61c48` retains the package builder and real-weight two-session replay for prebound weights, packed QKV and an instance-local decoder graph. The graph exports new KV positions into request-owned storage, restores a switched session's prefix and keeps its inactive peer unchanged. The alternating-session test compared every logit and every cache tensor at seven positions including position 447. The graph matched the reference exactly. Packed QKV had maximum absolute logit and KV differences of 0.0000210 and 0.00000382 respectively. Both kept the same argmax on these probes.

The incremental KV graph used 48.75 / 49.11 ms of ASR dispatch on the paced final chunk versus 46.93 / 46.88 ms in its controls. Packed QKV with turn-level reporting used 43.73 / 43.22 ms versus 45.94 / 46.48 ms. Its simultaneous embedding P95 reached 21.37 ms against 17.43 ms for its paired control. These optional forwards remain on the experiment branch. The integration branch keeps the existing package default and exposes turn-level reporting as an explicit choice.

Stage the resident variant with `python3 -m replays.benchmarks.stage_composition.whisper_package SOURCE DESTINATION --encoder waveform-graph --decoder-turn-steps 4 --report-once`. Run the [contention replay](../draft-vocabulary/README.md) with the indicated generator profile, a 42 ms slice and a 120 ms per-append target. The protocol check exercises yield, step cap, deadline, phase transition and final delivery with `PYTHONPATH=src:. python3 -m replays.benchmarks.stage_composition.whisper_turn_protocol`. Reproduce the [summary](summary.json) from the [raw runs](trials.json.gz) with `python3 -m replays.benchmarks.stage_composition.whisper_forward_report replays/evidence/stage-composition/mixed/audio-forward`.
