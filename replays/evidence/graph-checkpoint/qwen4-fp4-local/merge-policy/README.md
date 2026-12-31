# Shared expert merge and residual injection on GB206

Keep the current worker. The trial brought a synthetic MLP residual much closer to the deployed Flare computation but lost correct answers on the frozen development set.

| Uniform worker | Correct / 384 | Lost vs first / second Flare pass | Missed both | Distinct losses |
|---|---:|---:|---:|---:|
| [Current](../job-order/) | 247 | 15 / 12 | 8 | 19 |
| Candidate at MLP and attention injection | 238 | 21 / 18 | 13 | 26 |
| Candidate at MLP only | 245 | 18 / 14 | 9 | 23 |

The [report](report.json) compares against both [frozen Flare passes](../gb206-replay/). Each trial ran 45 generation requests followed by all 384 development questions with the uniform matrix worker and the pinned preload plan. Both used the original nine shards and one RTX 5060 Ti. The holdout remained excluded. Instrumentation overlapped some runs, so elapsed times do not establish speed.

## Direct comparison

The [recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/components/hyperconnection_combine.py#L135) rounds the sigmoid gain, shared projection and their product to BF16 before adding the routed sum. It injects the rounded update with an FP32 scale and fused multiply-add. The control fuses the shared multiplication and addition but rounds the injection scale and its product separately. Both trials leave the original checkpoint types unchanged.

The standalone [reference](probe.cpp) checks 38 occurrences of function 85 in each non-MTP prefill graph and launches the first instance per shape on synthetic BF16 inputs. It binds private storage, including the pinned module's 11-byte global. Only the combined residual is compared. The normalized output is excluded. The [native device test](native.cu) supplies the already reduced routed block via a unit coefficient and invokes the worker's reduction and injection kernels. Its shared projection starts at BF16 to isolate the merge.

[Device differences](native.txt) fell from 3,129,136 to 142 of 7,340,032 BF16 words. The first three rows are control and the last three are candidate, each listing rows, words and differences. The separate [host reconstruction](formulas.txt) lists rows, graph calls, words, then differences for control, shared-only rounding, injection-only rounding and both. It left 159 differences with both changes. These experiments do not establish exact equivalence or the rule used in attention, decode or other graph nodes.

## Reproduce

From this directory run `bash check.sh` for archived consistency or `bash replay.sh CORE MODEL LAYOUT DEVELOPMENT.json` with the verified local GB206 deployment and CUDA_HOME. Both patches apply to scratch copies of the extension at `da71cfcd`. The native worker never links or loads the reference modules.
