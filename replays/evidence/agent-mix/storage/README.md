# Local storage on one NVIDIA RTX 5060 Ti

The rc12 host (bacff50c) ran the six imported packages from the
[rc10 rotation](../loading/README.md) with two empty stores on ext4.
Linux x86-64 archive SHA-256
`460cf15bc46f8fa1f9427a277bffd1831d90a8ddbd97a45ade99504c20cdde8e`.

[Reference mode](../../../../docs/deployment.md#直接引用可信的本地数据)
requires stable trusted inputs. The checked links point to 11 files
totaling 22,095,648,390 bytes. The source models remain on disk in
both modes. Store size is apparent bytes from GNU du -sb, counting
each hard-linked inode once and excluding link targets. It excludes
the original package and any previous installation.

## Results

| Mode | Store size | Prepare deployment | Check installed catalog | Ready from catalog | First Omni |
|---|---:|---:|---:|---:|---:|
| [Reference](storage.json) | 10.19 MiB | 33.92 s | 6.2 ms | [4.677 s](resolved.json) | 4.008 s |
| [Copy](copy.json) | 20.59 GiB | 108.65 s | 9.4 ms | [4.973 s](copy-service.json) | 2.202 s |

Each mode ran once, reference first. The [additional deployment replay](live.json)
took 11.83 s to prewarm five models with resolution included. All three
runs matched the rc10 worker hashes, grants, outputs and state transitions.
In the saved-catalog runs the first Omni request read 9.00 GB in reference
mode and 4.32 GB in copy mode. OS page cache, storage contention and other
machine activity were uncontrolled. The CPU quality check overlapped part
of copy preparation. These measurements demonstrate reduced storage.
They do not establish a switching speedup.

## Reproduction

Use the [prepared six-model inputs](../preparation/README.md). Create
a new parent directory with space for the full copy and retain both
stores until the worker tests have finished.

```bash
T=replays/benchmarks/native_stock
BIN="$ARCHIVE/bin/muxrt"
CAT="$DEPLOY/resolved.json"
BASE=$(mktemp -d "$PWD/storage.XXXXXXXX")
"$BIN" resolve "$DEPLOY/residency.json" > "$CAT"
for mode in reference copy; do
    export MUXRT_LOCAL_STORAGE="$mode" MUXRT_CACHE="$BASE/$mode"
    python3 "$T/storage.py" "$BIN" "$DEPLOY/residency.json" "$CAT" "$MUXRT_CACHE" "$mode"
    python3 "$T/residency.py" "$BIN" "$MODELS" "$JFK" "$REF" "$DEPLOY" "$CAT"
    if [ "$mode" = reference ]; then
        python3 "$T/residency.py" "$BIN" "$MODELS" "$JFK" "$REF" "$DEPLOY"
    fi
done
D=replays/evidence/agent-mix
python3 "$T/check_storage.py" "$D/storage" "$D/loading/empty.json"
```

## Quality spot check

[One arithmetic prompt](quality.json) exposed an incorrect answer in
both CLI modes and the original Qwen3-0.6B checkpoint. The expected
answer was 4. All three returned 2. The reference used Transformers
5.26.0 on CPU, FP32 eager attention, the installed qk-norm prefix and
suffix, and greedy decoding capped at 24 tokens. The recorded logits
are the top five first-token scores from that reference. This case
checks agreement and **fails** arithmetic accuracy. It gives no estimate
of general model quality.

```sh
for mode in copy reference; do
    MUXRT_LOCAL_STORAGE="$mode" MUXRT_CACHE="$BASE/$mode" \
        "$BIN" chat "$MODELS/Qwen3-0.6B" 'What is 2+2? Reply with only the number.' 24
done
```
