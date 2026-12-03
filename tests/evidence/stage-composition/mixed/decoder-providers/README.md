# Whisper decoder provider comparisons

The same four models ran on a single RTX 5060 Ti with a 42 ms slice and a 120 ms audio target. Each paired comparison used two independent starts per arm with six coincident audio arrivals per start. Generation, embedding and decision requests arrived at the same boundaries. The control used the waveform encoder graph and the original decoder. The alternative received its binding once at load. Each arm kept the same fixed grants. The separate 288 MiB and 192 MiB settings describe driver headroom inside Whisper's 936 MiB grant. The graph and control always used the same headroom within a comparison.

| Package experiment | Headroom | Control / candidate audio P95 ms | Control / candidate active generation tok/s |
| --- | ---: | ---: | ---: |
| Capture each decoder MLP | 288 MiB | 87.78 / 95.48 | 283.34 / 281.82 |
| Capture one full decoder token | 288 MiB | 91.03 / 93.24 | 282.34 / 282.90 |
| Repeat full-token capture at historical headroom | 192 MiB | 92.01 / 94.85 | 282.64 / 282.32 |
| Reuse graph input buffers across consecutive turns of one session | 192 MiB | 102.55 / 94.60 | 282.91 / 280.97 |
| Group up to four decoder steps within the granted time | 192 MiB | 89.47 / 75.71 | 282.25 / 284.27 |

The MLP capture originally failed fixed startup with 192 MiB headroom. Sharing the capture stream put driver usage at 1014 MiB against the 936 MiB grant. With 288 MiB headroom the pre-backed pool was 512 MiB and driver usage was 918 MiB. The graph then produced identical outputs on seven audio requests, but raised mixed audio P95. Capturing the entire decoder token also matched the seven controls. The session-aware variant compared every one of 51,865 logits and all KV values at seven alternating or consecutive steps across two sessions, including position 447. The maximum absolute difference was zero on this hardware. Its lower coincident audio P95 came with longer ASR dispatch time in both starts and lower generation throughput. Local experiment ff67cec preserves that provider and its qualification programs. The integration branch retains the original decoder math.

The bounded-turn provider runs consecutive single-token steps in the same worker. It checks the remaining time and the instance yield hint between steps. The model reports the next input boundary or terminal result and the token count for the turn. The first comparison reduced actual final-chunk ASR dispatch time from 56.77 / 58.82 ms to 46.35 / 46.92 ms. Reference tokens, partial transcripts, embedding vectors and decisions passed the existing checks. The controller and numerical kernels were identical in each pair. P95 is the maximum of 12 requests per arm. All arms and start-level observations are retained.

[Statistics](summary.json) · [Service traces, device receipts and graph fidelity](trials.json.gz)
