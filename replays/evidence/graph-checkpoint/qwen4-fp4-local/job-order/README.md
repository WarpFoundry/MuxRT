# Expert job order and answer retention

All 274,145,280 FP32 scores matched byte for byte across 1,104 positions. Both runs scored 247/384. Reversal moved all 27,383,400 jobs, including 9,902,310 that changed tile index within the same expert run. The [score digests](scores.sha256) agree. This outcome applies to MuxRT only. The [isolated Flare replay](../route-boundaries/) observed different behavior.

The uniform worker ran on one RTX 5060 Ti with the [preloaded plan](../pinned-preload/plan.json) and original nine shards. The control uses the direct stream harness at `c5b16621`. A [test-only patch](reverse.patch) reverses the jobs in each submitted wave after cache acquisition, before the projections. It preserves input rows, expert ownership, probabilities, destination slots and final reduction rank. Neither the production queue nor the model changes.

Each process starts fresh and runs 45 speed requests (16 generated tokens each), then the 384 frozen development questions (one token each). The holdout is excluded. Both processes use a 20 GiB host limit with swap disabled. The harness copies all scores to the host, so these runs do not measure service latency.

## Interpretation

The [rank report](summary.json) measures one plus the number of vocabulary entries strictly above the correct token. A tied candidate gets its best possible rank. None of the 384 development winners were tied. Of the [19 distinct losses](../mapped-promotion/retention.json) across the two Flare passes, the correct token ranked second 16 times, third twice and seventh once. On the eight losses common to both passes it ranked second seven times and third once. A tie rule alone cannot recover these answers.

The [movement counters](movement.txt) separate single-row work from multi-row work. Columns after the label are wave count, total jobs, jobs changing position and jobs changing tile index within an expert run. Tile width is eight for the short wave and 32 otherwise. The counters describe host scheduling. This experiment does not vary Flare, the reduction order, the arithmetic inside a tile or the cache admission policy.

## Reproduce

From this directory with CUDA_HOME set, use `bash replay.sh MODEL LAYOUT DEVELOPMENT.json` on the pinned inputs. Allow about 2.1 GiB for temporary FP32 files. The script checks every greedy winner against the [archived generation](../mapped-promotion/native.jsonl.gz) and compares the two score files byte for byte. Each [development row](ranks.jsonl) contains the predicted token ID, number of scores above the correct token and count of winners tied for first.

Run `bash check.sh` without a GPU to check the archived predictions, ranks, retention, counters and matching digests. Recreating the score files requires the GPU run.
