# Expert transfer sets and prefill boundaries

The 216 MiB Flare pool reused all 128 destination slots. At each router
launch, none of the last observed submissions to those slots belonged
to the layer about to run. This rules out visible carryover from that
layer's earlier invocation in this pool. It does not establish the
contents of unobserved caches or the routing weights.

## Same 256 tokens, different execution paths

On the RTX 5060 Ti the scheduler sometimes split a single 256-token
request into two 128-row graphs. The two inputs were repeated token
198 and a prefix of development question 212. For each input and path,
count distinct per-layer source sets and top-five score vectors.

| Graph capacities | Requests per input | Set sequences per input | Score vectors per input |
|---|---:|---:|---:|
| 128 + 128 | 3 | 1 | 1 |
| 256 | 7 | 7 | 7 |
| Terminal 512 | 2 | 2 | 2 |

The scheduler chose these paths. The three split observations per input
do not establish general determinism. The original single-launch probe
stopped twice on multi-launch requests. The [wide replay](wide.json)
keeps every request, verifies the complete graph sequence and checks
the number of prefill launches against the service counter. This also
covers 129, 257 and 512 tokens. Both 512-token inputs gave 12 score
vectors each in 12 calls. In both schedules each input kept one winning
ID within its graph path.

In MuxRT the two 256-token prompts produced byte-identical final FP32
scores for all 248,320 tokens under a 256-row grant and two 128-row
grants. The [digest](scores.sha256) covers the 16 original requests
and the two split repeats. This checks MuxRT against itself only.

## Where the engines diverge

The first layer already merits investigation. These counts use 128
input tokens. MuxRT counts unique selected expert IDs. Flare counts
distinct source slots on the 128-row graph. The measures would agree
if each selected expert caused one unique transfer in that layer.

| Input | MuxRT selected | Flare transferred |
|---|---:|---:|
| Question 393 prefix | 185 | 189 |
| Question 212 prefix | 188 | 186 |
| Repeated token 198 | 15 | 16 |
| Question 393 suffix | 165 | 158 |

See [native counts](native.txt) and the [edge replay](edge.json).
The native rows follow the first eight requests of each schedule.
No comparison assumes that slot ordinals identify checkpoint experts.
The next numerical check should compare routing inputs before the first
expert projection. Later cache replacement cannot explain a difference
in those inputs.

## What is measured

Two fresh processes ran 96 requests each with the [verified local
core](../gb206-replay/), greedy decoding, no drafts or prefix reuse
and the [minimum device pool](../layer-traffic/). The [startup records](startup.txt)
cover both captures. Timing is excluded from acceptance. The [collector](batches.inc)
assigns process-local ordinals to the source and destination of each
1,769,472-byte submission without reading any tensor or recording addresses.
The aggregator rejects a source shared by layers, repeated sources within
one layer invocation, incomplete graph coverage and byte-counter mismatch.
Sets use a separate 256-bit mask per layer, numbered by first appearance.
Compare masks only within the same process and layer.

The two traces contain 384,989 and 353,240 submissions respectively.
Equal transfer counts concealed different source sets in 11 edge and
19 wide comparisons grouped by input, path and layer position. Conversely,
six identical 129-token prefixes of question 393 on the terminal graph
gave three set sequences but four score vectors in the edge trace.
The masks omit order, multiplicity of token assignments and coefficients.

## Replay

Use CUDA 13, CUPTI and nlohmann/json, with CUDA_HOME and CUPTI_ROOT set.
Run each process separately with the original trusted local publisher,
the frozen development panel and a free loopback port.

```sh
bash check.sh
for mode in edge wide; do
  systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    bash replay.sh "$FLARE" "$CORE" "$PUBLIC" "$TRUST" "$PANEL" 18487 "$mode" >"$mode.fresh"
done
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
  bash native.sh "$MODEL" "$LAYOUT" "$PANEL"
```

Raw traces are temporary. Fresh reference runs can differ in graph choice,
transfer sets and scores. The native probe checks the archived digest
and directly compares both pairs of complete score rows.
