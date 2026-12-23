# Fresh reference processes for the two 0.8B imports

On 2026-12-23 we tested the decoder-only 0.2.0 archives built from
MuxRT 10066887 against Hyperflare 0.7.8 on one RTX 5060 Ti 16 GiB.
The [preflight](preflight/report.json) passed. The [full installation
run](bundle/paired/report.json) failed the strict peer repeatability check
on question 4832. Both runs retained all reference answers.

| Run | Latency checks | Correct out of 384, local / peer | Lost | Peer score drift | Sampled worker / peer MiB |
|---|---:|---:|---:|---|---:|
| Preflight | 24/24 | 109 / 106 | 0 | None | 1648 / 1658 |
| Installed archives | 24/24 | 109 / 106 | 0 | 4832 | 1648 / 1658 |

Both token choices on 4832 were 35. In the full run the peer log
probability was −1.641262 with the PT2 trial and −1.696009 with the ONNX
trial. The local value stayed at −1.641317. No run was dropped. The panel
was used in development. Reinitializing the reference removes shared
process history but does not guarantee identical scores.

Each time range covers eight medians in milliseconds across the two runs,
two imports and two timing rounds. Each round warms up six requests then
measures eight per length. Memory was sampled every 10 ms in separate
passes, so shorter peaks may be missed.

| Input tokens | Local first | Peer first | Local next 15 | Peer next 15 |
|---:|---:|---:|---:|---:|
| 16 | 4.83–5.45 | 9.54–10.13 | 55.31–55.51 | 62.36–62.57 |
| 128 | 6.18–6.52 | 9.93–10.56 | 55.68–55.82 | 62.54–62.63 |
| 512 | 15.86–16.37 | 16.76–17.57 | 56.90–57.03 | 62.64–62.88 |

## Method

Use the [installed archive test](../../../../benchmarks/decoder_panel/README.md#test-installed-decoder-archives)
at 644f2d77. The preflight ran `run-paired.sh --base-only --fresh-peer LAUNCHER`.
The second run used `check-bundle.sh --base-only --fresh-peer LAUNCHER --checkpoint ORIGINAL --topology FIXTURE VERIFIER`
with Qwen3.5-2B as the second model and all 81 earlier quality captures,
including both preflight traces. The launcher used the [greedy BF16
configuration](../fused-release/) with default balanced scheduling and
`--no-scheduler-cost-cache`. Each graph got a new peer process with
identical binary and command line. Both used context 1024, one session,
no speculation, no pruning and zero prefix retention. Worker budget for
the paired trials was 1954 MiB. Other functional checks used automatic
layout selection.

AxonMill 5cad2c2 independently lowered both graphs with
`hybrid-bundle --capacity 1024 --paired`. The audit matched 1,504,791,232
bytes of weights to the reference. The synthetic fixture came from
AxonMill's `tests/check_frozen_decoder.py`. Its input digests match the
[frozen set](../../frozen-decoder/inputs.sha256).

## Runtime coverage and recheck

The full test completed 300 cancellation and retry cycles with 0.8B and
2B loaded together. Both workers held constant sampled GPU allocations
over 118 observations per worker. Direct and graph imports matched on
five scored continuations each. The direct worker reproduced 864 positions
per order. The 175 window checks, 1152 panel checks and 16 interleaved
requests reported no changes. All 88 synthetic positions matched the
source. See the [full decision](bundle/verdict.json).

Run `bash check.sh "$QUESTIONS"` here with the original 384-question file.
The script rechecks the two paired reports, 81 historical hashes, answer
retention, topology and resume summaries, and recomputes the archive
verdict. Exit 1 is expected for this rejected run. It does not replay
the GPU workloads. The temporary path in the first line of resume.log
is shortened to the deployment filename.
