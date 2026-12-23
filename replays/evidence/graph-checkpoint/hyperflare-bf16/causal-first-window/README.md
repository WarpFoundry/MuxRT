# First-window scheduling on SM120

On 24 December 2026 we measured Qwen3.5 BF16 on one RTX 5060 Ti
16 GiB, with 1,024 context, one greedy session, BF16 KV, FP32 recurrent
state and no pruning, speculation or prefix reuse. The new schedule
splits a full initial window into two halves. The first avoids
multiplying queries by keys and values that are entirely in the future.
The largest score matrix drops from 8 to 4 MiB at 16 heads and from
4 to 2 MiB at eight heads. The worker keeps its previous arena budget.

## Paired first-token measurements

| Size | Full median (ms) | Two slices (ms) | Median paired change (ms) | Faster pairs |
|---|---:|---:|---:|---:|
| 0.8B | 15.878 | 15.840 | −0.047 | 32/56 |
| 2B | 36.192 | 36.109 | −0.045 | 41/56 |
| 4B | 85.607 | 85.420 | −0.217 | 51/56 |

These are direct loads on one process per size, with separate CUDA
graphs for each schedule. The client repeated each 512-token input
twice and requested one token. The first pair used sliced then full,
the second full then sliced, alternating for seven rounds. Every round
discarded two warmup pairs and measured eight pairs. All 70 pairs per
size matched on ID and log probability. The delta is the median of the
individual differences, so it need not equal the difference of medians.
The effect on smaller sizes is small. In an earlier separate-process
4B trial both schedules won one comparison each.

## Recheck

Run `bash recheck.sh | diff - results.jsonl` with pipefail enabled.
The script reconstructs the paired client, checks capture hashes and
recomputes the paired results. The production worker uses a fixed
schedule per shape. The additional direct and graph runs each use the
standard 30 prompts at 16, 128 and 512 tokens with 16 generated IDs,
including warmups. We compare all IDs and log probabilities against the
[direct baseline](../graph-workspace/), [0.8B graph baseline](../dual-panel-5ea78f6a/)
and [larger graph baselines](../fresh-panels-5ea78f6a/). This regression
test does not repeat the independent Hyperflare or question panels.

## New captures

Use the 5ea78f6a runtime with both hybrid and gated-blocks workers
replaced in a disposable installation. Build with CUDA 13 and cuBLAS.
For paired measurements apply alternate.patch to 2551ea34 and set
MUXRT_HYBRID_ARCH=sm_120. For ordinary runs build the new worker with
the default architectures. See [device checks](tiles.txt) and the
[ordinary worker fingerprint](worker.sha256).

Use ../direct-2b-4b/prepare-client.sh with a new client directory.
Apply paired.patch to solo.go and build with Go. For ordinary runs
use the [speed client](../graph-workspace/) once per frontend and twice
per direct deployment. Use the same arguments for both clients.

```sh
"$host" import "$checkpoint" "$dest" --context-tokens 1024 --max-sessions 1
name=$(jq -er .model "$dest/package/muxrt_model.json")
"$client" "$host" "$dest/deploy.json" "$name" "$checkpoint/tokenizer.json" "$samples" "$questions"
```

The graph checkpoints were rebuilt with AxonMill 50111a6, capacity
1,024 and paired export. The 0.8B run used the default policy, 2B used
graph rounding with matrix tails and 4B used graph rounding with
mixer-matrix tails. The lowered files matched the respective baselines.
The measurements below use full optional views and new service processes.

| Size | Direct TTFT, two rounds (ms) | Torch Export TTFT (ms) | ONNX TTFT (ms) | Matching positions |
|---|---:|---:|---:|---:|
| 0.8B | 16.32, 15.72 | 15.72 | 15.73 | 1,920 |
| 2B | 36.04, 36.42 | 35.97 | 35.93 | 1,920 |
| 4B | 83.08, 83.58 | 82.92 | 83.78 | 1,920 |

Each TTFT is the median of eight measured 512-token inputs after two
warmups. Each path is checked against its own previous implementation.
These results do not establish accuracy parity between engines.

For each size we also imported the original checkpoint with two slots
and a 1,024-token context. Run check-windows.sh and check-fragments.sh
from extensions/hybrid-cuda with the host, deployment directory and
samples.json as arguments. The archived summaries cover 175 requests
across seven chunk caps and 16 requests with fragmented prefill and
slot reuse per size. All matched. Rechecking the summaries does not
rerun the live scheduler.
