# Whole releases with session-aware scheduling

The session-aware dispatcher at aa371e6 replayed 388 requests on one RTX 5060 Ti. All outputs matched their frozen token IDs. Each panel ran once, serially, with the existing CPU affinity and four warm-ups. The short and long output limits were 64 and 256. The 0.8B long run used the qualified 12-round, 96 ms solo profile and the chat tokenizer stop ID 248046. An initial run omitted the stop ID and was rejected on the first divergent request. The published row uses a full rerun with the original stopping rule.

Rates below count tokens per second. The prior high in each column is the highest observation among the frozen control, the first whole-release replay, the worker-framing replay and, for 0.8B long, its archived solo run. These maxima can occur in different runs. The [paired summary](summary.json) compares each replay with its frozen control and reports prompt-clustered intervals. It does not estimate restart variation.

| Panel | Exact | Prior decode high | Current decode | Prior request high | Current request |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 340.87 | 340.93 | 326.94 | 327.11 |
| 08b-short | 48 | 347.26 | 347.50 | 313.87 | 314.58 |
| 4b-long | 64 | 117.12 | 117.32 | 112.58 | 112.77 |
| 4b-short | 42 | 241.20 | 241.47 | 212.14 | 212.34 |
| 8b-long | 64 | 106.50 | 106.60 | 94.67 | 94.73 |
| 8b-short | 42 | 210.27 | 210.65 | 182.54 | 182.91 |

Reproduce the matched-input checks from the repository root.

```sh
python3 -m replays.benchmarks.stage_composition.whole_release_report \
  --runs replays/evidence/stage-composition/whole-release/session-slots
```
