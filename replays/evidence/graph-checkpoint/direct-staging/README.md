# Paired trial staging from a second export

MuxRT f7c10451, RTX 5060 Ti sm_120, decoder-preview-smol native host.
Compared AxonMill f545ff2 (previous) and 31d901c (axonmill) on the
same installed builder. Both trials used the same two plans, no fusion,
prefill limit 128, 16 stream turns and a 128 MiB session budget.
The short panels exercise the offline build. No claim about release
performance or accuracy follows from these runs.

| Workload | First import | Previous peak bytes | Current peak bytes | Published pair bytes |
| --- | --- | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | ONNX | 1076775424 | 538387712 | 538387712 |
| Qwen3-0.6B | Torch | 4769710080 | 2384855040 | 2384855040 |

Sampled logical sizes of weights.bin under each fresh output parent
every 50 ms, counting each inode once on ext4. Excludes input exports,
original checkpoints, GPU memory, other build files and filesystem
overhead. The final packages have separate files with link count one.
All four builds selected original. Both frontend reports agree between
versions on candidate identities and outputs. The independent weight
audits compare both published packages against the local checkpoint.

Run `python3 -B replays/evidence/graph-checkpoint/direct-staging/recheck.py`
from MuxRT to check the archived comparisons. To repeat on hardware,
create a new WORK directory, put the two decoder-only executables there
as previous and axonmill, and copy the two panel JSON files there.
Use AxonMill export_decoder with capacity 640 to populate smol-exports
and qwen-exports under WORK. Use absolute paths.

```sh
python3 -B compare.py "$WORK" "$HOST"
"$WORK/axonmill" audit-decoder-v1 "$CHECKPOINT" "$PAIR/onnx" --peer "$PAIR/pt2"
```

Repeat the audit for each WORK/WORKLOAD-TAG/pair before cleanup.
