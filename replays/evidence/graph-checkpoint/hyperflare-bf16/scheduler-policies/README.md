# Score repeatability by scheduler policy

On 24 December 2026 we used one RTX 5060 Ti and the same Qwen3.5-0.8B
BF16 checkpoint in both services. The installed a61f45d6 MuxRT host used
the [04455779 worker](../tied-allocation/) with direct import and optional
layer views disabled. Hyperflare 0.7.8 used the greedy 00a856a deployment
with weight verification, scheduler cost persistence disabled and the
indicated scheduler policy. Both ran one session with BF16 KV, 1024 context,
greedy decoding and no draft, pruning or prefix reuse.

We started a fresh independent peer per run. Each run alternated the two
services on 30 timing prompts, then 384 scored questions in both directions,
then the same timing prompts again. The client swapped the service order
on the reverse pass. The first six runs used the diagnostic order mode
from 04455779. The seventh used the quality mode from 903baf5a, which now
retains both sets of scores. No diagnostic trace substitutes for a release
run. This direct-import test does not validate both graph imports.

Across six diagnostic runs, each policy reproduced a score change on
question 4896 (585 tokens) in both processes. Balanced and throughput also
changed question 4832 (559 tokens) once each. All six MuxRT runs retained
the 106 correct peer answers and scored 109/384. The MuxRT scores repeated.
Policy choice alone did not stabilize the peer. The test did not trace GPU
launches and does not establish the cause of the changes.

Run `bash recheck.sh /path/to/questions.json` to check the
[per-run results](results.jsonl) against the archived traces. Each gzip
contains three JSON lines in first timing, repeat timing, question order.
The final run also goes through the strict [paired comparison](live.json).
A successful replay verifies the recorded outcome, including the rejection.
