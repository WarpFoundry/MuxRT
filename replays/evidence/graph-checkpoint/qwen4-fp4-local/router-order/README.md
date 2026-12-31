# Expert ranking on identical inputs

On the pinned GB206 deployment, larger expert IDs won every equal-score
tie in the observed first-layer top eight. MuxRT at 9d063156 chose
smaller IDs. The difference affected membership as well as order.

## What was held fixed

Use the first eight [length probes](../reference-lengths/) and eight
[transfer probes](../transfer-sets/). For each, take the first 256 rows
when available, otherwise 128. Prefixes overlap. The 2,816 row observations
are not independent samples. The native capture verifies all 257 BF16
weight rows byte for byte against the reference, including the shared gate.

The offline test runs two nodes of the pinned prefill graph in isolation.
It supplies the same MuxRT BF16 hidden rows to the reference projection
(node 60), then runs selection (node 61) twice, once with native scores
rounded to BF16 and once with the reference projection. No Flare code is
linked into the worker.

* With identical scores, 812 rows tied across the eighth and ninth ranks.
  Of 22,528 positions, 5,757 changed rank assignment and 975 selected an
  expert outside the native eight. A descending-ID CPU oracle reproduced
  every observed reference position.
* The reference projection changed 96 of 720,896 expert scores and zero
  shared gates after BF16 rounding. It changed zero selected positions
  versus reference selection on the rounded native scores.
* With native scores, all 22,528 reference probabilities differed from
  the stored native values at FP32 precision and all matched after BF16
  rounding by rank. The same rank may represent a different expert.
  The comparison stops at selection, before expert accumulation.

[Raw counts](results.txt) list sample, mode (0 native scores, 1 reference
scores), rows, distinct native and reference experts, unequal expert
scores and shared gates, changed positions, new members, mismatches to
ascending and descending tie oracles, unequal probabilities by rank
(BF16 then FP32), positions changed from mode 0, and boundary ties.
[Totals](totals.txt) omit sample and sum each mode separately, including
per-sample distinct counts.

## Development screen

Each run uses the original mixed checkpoint and the same 384 frozen
one-token questions. Losses and gains use the frozen native control.
Misses count questions answered correctly in both independent Flare
passes (230 questions). The holdout remains excluded.

| Schedule | Correct / 384 | Missed pass 1 | Missed pass 2 | Missed both |
|---|---:|---:|---:|---:|
| Native control | 245 | 20 | 12 | 9 |
| Larger ID on ties | 233 | 22 | 22 | 14 |
| Larger ID and FP32 probabilities | 238 | 14 | 16 | 8 |
| Earlier matrix schedule | 234 | 22 | 20 | 12 |
| Matrix with both changes | 238 | 18 | 14 | 8 |

Keep production unchanged. The combined matrix trial gained 19 and
lost 15 answers against the earlier matrix schedule. It still lost
18 answers against native and missed eight that both Flare passes got
right. First-layer agreement alone does not meet the release criteria.

The tie trial changes only the equal-score rule on the host and device.
The full trial also retains normalized probabilities in FP32. The matrix
trial adds both changes to the [earlier matrix schedule](../matrix-prefill/)
at its original base 63137627. The two native trials use 9d063156.
[Pairwise counts](summary.json) compare tie with native, full with tie,
the older matrix run with native, and the combined matrix run with the
older matrix run. Individual trial JSON files always use native as control.

## Reproduction

Run `bash check.sh` for offline counts and development scoring. For the
pinned RTX 5060 Ti environment set `CUDA_HOME` and run
`bash replay.sh MODEL LAYOUT DEVELOPMENT.json CORE` using the original
checkpoint, local layout, frozen development panel and verified
[GB206 core](../gb206-replay/). The script rebuilds in temporary directories,
checks capture hashes, verifies the two-node counts, and compares every
predicted token. Only hashes of the raw captures are retained.

These one-token runs do not measure service latency, decode throughput,
holdout accuracy or full-graph repeatability. The observed tie rule
applies to these deployment nodes and inputs. Its effect on other
graphs and architectures is unknown.
