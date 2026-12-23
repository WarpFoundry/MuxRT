# Verification turn limits for short generation

The two short panels ran on the bd7a3aa MuxRT release on one RTX 5060 Ti with cooperative yield hints. All 360 timed responses matched the frozen token IDs. Each package comparison used two independent starts per arm in control/candidate/candidate/control order, four untimed warmups per start, batch one, CPU affinity 0–7 and up to 64 generated tokens. Rates pool tokens and elapsed time across both starts.

| Package | Turn limits | Decode tok/s | Whole-request tok/s | P95 time from cancellation acknowledgement to next response |
|---|---|---:|---:|---:|
| Qwen3.5-0.8B MTP | 4 rounds / 32 ms | 347.53 | 314.39 | 59.49 ms |
| Qwen3.5-0.8B MTP | 12 rounds / 96 ms | 351.49 | 317.33 | 60.30 ms |
| Qwen3-4B XPress | 4 rounds | 241.39 | 212.28 | 92.83 ms |
| Qwen3-4B XPress | 12 rounds | 242.42 | 213.02 | 92.56 ms |

The 0.8B package retained the same graph capacity, width-three INT4 draft, target, code and 5,258 MiB GPU grant. The candidate performed the same 1,116 verifier rounds per start in 108 reported decode slices instead of 297. Both arms completed exactly 64 tokens for every frozen request, including sequences containing an EOS ID. This short package uses a fixed-length benchmark interface. The 4B release used the same target, XPress draft, block size, 12,928 MiB GPU grant and MuxRT decoder adapter (SHA-256 `03639b936fd2aae37cac735a51dcb1fdc3f6b0218f2ad05114a1f9d5b7920e91`) in both arms. Each candidate start surpassed the earlier isolated highs on both throughput measures.

The separate cancellation replay warmed each instance and cancelled an active 64-token generation, then immediately submitted an eight-token request. Each arm measured 16 arrivals across two starts. All foreground tokens and each fixed grant matched. The first column of P95 timings above includes foreground execution. Terminal cancellation receipt P95 changed from 9.30 to 9.22 ms for MTP and 24.42 to 24.00 ms for XPress. The MTP throughput improvement comes with a small observed increase in foreground completion time.

The qualified declarations are [MTP](mtp/muxrt_model.json) and [XPress](xpress/muxrt_model.json). For the control copy set the MTP limits to 4/32 and the XPress round limit to 4. Use the references and package fingerprints in the [previous combined suite](../qualified-profiles/profiles.json). Run the [panel runner](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/panel.py) with 64 tokens, the CPU list above, and stop ID 248046 for MTP or 151645 and 151643 for XPress. For MTP add `--mtp --record-slices`. Run the cancellation tool with `--background-tokens 64` and offsets 30/45/60/75 ms (MTP) or 45/60/90/120 ms (XPress). Use the same controller for both arms. [MTP timings and slices](mtp/summary.json) · [XPress timings](xpress/summary.json)

### Combined six-panel replay

One more full suite used both short candidates alongside the previous qualified long and 8B profiles. The service executable and workload order matched the previous combined suite. Each panel used one service start. All 388 responses matched the frozen input and output IDs. The table compares each rate to its best preceding matched run, including the independent short-profile qualification above.

| Panel | Decode tok/s | Request tok/s | Decode margin | Request margin |
|---|---:|---:|---:|---:|
| 0.8B long | 341.711 | 327.755 | −0.216 | −0.394 |
| 0.8B short | 351.745 | 317.982 | −0.072 | +0.383 |
| 4B long | 117.662 | 113.073 | −0.080 | −0.082 |
| 4B short | 242.478 | 213.198 | +0.052 | +0.160 |
| 8B long | 106.611 | 94.755 | −0.336 | −0.268 |
| 8B short | 211.210 | 183.287 | −0.026 | −0.078 |

Four metrics reached the preceding complete-suite maxima. Three reached the stricter highs including individual trials. Both short candidates beat their corresponding decode and whole-request rates from the preceding complete suite. [All matched trials](suite/all-matched.json) · [Complete-suite comparison](suite/suites.json)

Recompute the turn comparison from the repository root. The same command works for XPress with panel `4b-short` and file suffixes `four` and `twelve`.

```bash
s=replays/evidence/stage-composition/whole-release
python3 -m replays.benchmarks.stage_composition.turn_comparison "$s/qualified-profiles/08b-short.jsonl.gz" \
  "$s/short-turns/mtp/cancellations.json.gz" \
  --control "$s"/short-turns/mtp/*-control.jsonl.gz --candidate "$s"/short-turns/mtp/*-candidate.jsonl.gz
```
