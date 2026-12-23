# Scope of the optional CUDA graph in the Thinker worker

Two attempts at capturing the entire single-token decoder used a padded 256-position static KV cache, a device mask and a package-owned CUDA graph. The first disagreed with the frozen image response at the second output token. Retaining the mask offsets for the graph lifetime restored that image response, but the audio response still diverged at the second token. Neither attempt qualified for throughput measurement. The [rejections](static-cache-rejections.json.gz) retain the generated IDs and worker turns. The experiment did not isolate the numerical source of the audio divergence.

A narrower provider kept attention, the session's dynamic KV cache and rotary embeddings unchanged. Each text layer captured its own post-attention normalization and feed-forward block for one text token. The audio, vision and prefill stages continued to use the checkpoint implementation.

Four fresh service starts ran provider/control/control/provider with a fixed GPU grant, four-token turns and the same 42 ms budget. All 96 timed text responses matched the frozen outputs. All four starts also returned the expected results for overlapping audio and image requests. The table gives client medians from eight staged calls per input and arm.

| Input | Eager / captured, ms | Resident greedy in eager / captured starts, ms |
|---|---:|---:|
| Image | 202.24 / 203.23 | 202.69 / 202.73 |
| Audio | 414.20 / 419.58 | 415.19 / 416.81 |
| Image and audio | 311.15 / 314.02 | 312.34 / 314.76 |

The eager path was faster on all three inputs in this crossover. The graph provider remains an archived experiment. Apply the [qualification patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/omni/feed-forward-graphs/prototype.patch.gz) to commit a9d3d24 to reproduce it using the Omni replay with `--graph-text --group-text --paired-repeats 4 --step-slice-ms 42`. Start-to-ready timing was added after the first provider start. [Paired measurements](summary.json) · [Raw service traces](trials.json.gz)
