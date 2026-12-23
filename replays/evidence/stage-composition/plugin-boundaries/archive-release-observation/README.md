# Installed speech stages and release observations

The CUDA speech package exposes individual stages. This replay moves one
decoder turn callback into a ZIP installed on the worker interpreter's import
path. The waveform encoder, decoder graph, session and buffers remain in one
worker. The controller schedules the same work boundaries. A separate
calibration fixture varies an installed stage's device allocation to make
stale memory measurements observable.

## Release availability at machine control

Each service query observes 16 local source files per distinct release. An
unloaded plan reports a missing source and observes its restoration on the next
query. Each configuration used four process starts in before, after, after,
before order on host CPUs 12–15, with 40 timed queries per start. The table
shows pooled client medians in microseconds. These measurements include socket
and JSON transport. [Raw samples](release-queries.json) ·
[Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/release_observation.py)

| Plans | Distinct releases | Before | After |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 39.6 | 40.8 |
| 64 | 1 | 1361.7 | 173.9 |
| 64 | 64 | 1393.2 | 1278.3 |

## Installed code and calibration

One model release makes four requests in separate service starts. Starts 1 and
2 use a ZIP containing a one-byte projection stage. Starts 3 and 4 use the
updated stage at the same path and allocate 64 MiB. All return the expected
output of six. Previously all four starts measured memory. After the change
the first start for each version measured memory and the second reused it.
In the paired replay the two repeat starts took 1.07–1.09 seconds from
service start to first output, down from 2.25–2.32 seconds. This interval
includes startup and the first inference.
[Before](profile-before.json) · [After](profile-after.json)

## Reproducing the speech package

Use the qualified Whisper interactive encoder 0–2 release as the starting
package. Copy its decoder turn source into the root of a ZIP as
`speech_turns.py`. Its SHA-256 is
`bc4a6cc5c5b49ebafcc107d4e60167cb5fb0abe7d3f70ee36f6779452720d183`.
Add the ZIP to the worker interpreter's import path, apply the manifest delta
and omit the original decoder turn file. Existing model weights and other
providers stay in the release. [Manifest delta](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/archive-release-observation/speech-release.patch)

Run the calibration fixture using
`python3 -m replays.runtime.installed_stage_profile WORKER MUXRT profile.json --archived-stage`.
For release queries, pass the two release binaries to
`python3 -m replays.benchmarks.stage_composition.release_observation BEFORE AFTER samples.json`.
The final release controller SHA-256 is
`85064aa4885ee21d0ee96b1d673f27d063ed6c317918285d5773d6780bd489e4`.

## Four resident models

The RTX 5060 Ti ran Whisper, BGE, a decision fixture and 0.8B Qwen with
coincident arrivals, a 42 ms cooperative turn budget, a 120 ms audio target
and worker affinity on CPUs 0–7. Each variant ran twice. Six arrivals per role
per start give twelve samples per role and variant, so P95 is the slowest
observed arrival. The qualification starts used the previous or final
controller in the order recorded in the summary. Two preliminary starts on an
intermediate controller are excluded.

| Controller and speech stage | Active generation tok/s | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous, package | 355.05 | 38.22 | 420.50 | 13.60 | 9.99 |
| Final, package | 362.50 | 38.44 | 373.03 | 14.28 | 14.57 |
| Final, installed ZIP | 361.13 | 37.73 | 373.45 | 14.00 | 12.17 |

All three variants reproduced the frozen speech boundaries and final tokens,
generation tokens, decision outputs and embedding vectors (maximum absolute
error zero). The device grants and stage capability IDs matched. Only the
speech plan revision changed in the ZIP variant. All audio deadlines were met.
The first ZIP start met zero of five individual performance records from 240
workload-matched historical starts. The two final variants qualify the plugin
boundary with comparable observed rates. [Traces](mixed.json.gz) ·
[Per-start and pooled timing](mixed-summary.json) · [History](mixed-history.json)

The final controller repeated the CUDA projection trial and reused the two
matching profiles in 1.09 seconds each. The physical Intel NPU reproduced its
three-graph DDIM fixture through both SDK and service with a 145 MiB host
grant. The device-reported backing was 367,476 bytes. [Final calibration](profile-final.json) ·
[NPU receipts](npu.json)

The Rust workspace passed 188 tests, the minimal build passed 21 tests, and the
focused Python activation, identity and plugin suite passed 21 tests. The
release-index integration program also passed.

## Frozen language regressions

The final controller served 388 reference sequences across six deployments.
Every token matched. The worker receipts also match the previous qualification
on release, placement, stage bindings, fixed grant, CPU affinity and request
policy. The short 8B panel reached both historical throughput highs. The other
ten measurements fell below their individual historical highs. Against the
immediately preceding qualification, the changes in end-to-end throughput range
from −0.13% to +0.05%. Each panel has one complete service run on this
controller. [Reference comparisons](language-report.json) · [Traces and receipts](language)

| Panel | Requests | Decode tok/s | End-to-end tok/s |
| --- | ---: | ---: | ---: |
| 0.8B short | 48 | 372.34 | 335.81 |
| 0.8B long | 128 | 366.93 | 351.75 |
| 4B short | 42 | 249.92 | 219.15 |
| 4B long | 64 | 124.64 | 119.54 |
| 8B short | 42 | 218.31 | 188.82 |
| 8B long | 64 | 112.44 | 105.54 |

## Isolated speech recognition

A pinned LibriSpeech clean validation shard supplied 73 utterances, all within
the package's 30-second limit. The service used 936 MiB of GPU grant and
1,040 MiB of host grant in each start. Each row records the hash of the entire
ASR result. All 73 results, including token IDs and finish reasons, matched in
each of the four starts. In package, ZIP, ZIP, package order the package
medians were 21.84 and 21.93 ms and the ZIP medians were 23.65 and 23.46 ms.
The previous best matching corpus median was 19.83 ms. These are per-utterance
service times after warmup. [Per-utterance results](corpus.json.gz) ·
[Historical comparison](corpus-history.json) ·
[Corpus replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whisper_decoder_corpus.py)

A second replay reversed the start order to ZIP, package, package, ZIP and
pinned the controller and workers to CPUs 0–7. The ZIP medians were 21.47 and
21.92 ms. The package medians were 22.19 and 22.46 ms. All 73 output hashes,
grants and bindings matched again. The ordering of observed latencies changed
between trials. They do not establish a consistent per-request advantage for
either delivery format. Neither trial reached the historical best.
[Reversed-order receipts](corpus-reverse.json.gz)
