# Streaming priority under four-model contention

Eight serial service starts used the same binary, packages, fixed grants, coincident arrivals and 42 ms turn limit. The stream opened at priority 0 or 4. Each group includes 24 arrivals per role. Every transcript, generation and decision matched the controls. The vector error stayed within the replay tolerance. All audio chunks met the 120 ms target.

Raising stream priority changed audio P95 from 55.51 to 55.21 ms and active generation from 334.73 to 336.71 tok/s on this workload. This small difference across four starts per group provides insufficient evidence to change the default. Use the mixed replay with the optional `--stream-priority` argument to select a group. The [summary](summary.json) reports pooled and per-start observations with nearest-rank P95. [Raw service traces](trials.json.gz)
