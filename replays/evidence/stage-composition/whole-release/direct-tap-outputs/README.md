# Write captured target features directly to the verifier output

The experimental 4B XPress package let its fused residual target write each selected hidden feature into the capture's preallocated output. The verifier skipped the copy when both tensors shared the same address. Ordinary prefill retained the independent feature snapshots. Target equations, acceptance, weights and the service binary were unchanged.

Each panel used a fresh service, batch one, four warmups and the preceding fixed grant. All 106 outputs matched. Short decode and whole-request throughput were 242.698 and 213.376 tok/s. Long throughput was 117.920 and 113.310 tok/s. Neither panel exceeded both earlier matched highs. The existing package remains selected.

[Implementation difference](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/whole-release/direct-tap-outputs/candidate.patch) · [Rates and previous release](rates.json)
