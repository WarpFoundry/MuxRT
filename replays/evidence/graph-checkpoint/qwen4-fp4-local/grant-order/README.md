# Does changing the prefill grant change Qwen4 answers?

The native replay uses [the same W4A16 plan](../routed-batches/a16.json)
and original checkpoint as the service. It compares 29 frozen prompts
of 78–418 tokens on one RTX 5060 Ti. These are the 22 questions answered
correctly by [both local Flare passes](../reference-repeat/) and missed by
MuxRT, plus the seven development questions in the repeated Flare probe.
They form a diagnostic subset. No model or plan parameter was fit to these
questions.

## Numerical check

For each prompt, one session processes a sequence of short grants and
then decodes one additional step. A second session resets and recomputes
the entire history at each position in one grant up to 512 tokens. It
uses the same model, placement cache and arithmetic. The replay compares
session positions and all 248,320 raw FP32 scores with a byte comparison
before choosing each token. The second comparison includes the first
generated ID in the recomputed input. There is no score compression.

| Maximum grant | Prompts | Prompts actually split | Positions checked | FP32 entries compared |
|---:|---:|---:|---:|---:|
| 127 | 29 | 23 | 58 | 14,402,560 |
| 32 | 29 | 29 | 58 | 14,402,560 |
| 7 | 29 | 29 | 58 | 14,402,560 |

A second fresh process repeated all 87 requests. Its retained results
matched [the first run](results.jsonl) byte for byte.

No comparison failed. The first IDs matched the archived service answers.
Both IDs and their winning logits matched across all three schedules. On
these inputs the grant boundaries do not explain the missed answers.
This does not compare full score vectors across engines.

The first attempt used individual CUDA allocations and exhausted device
memory. Its outputs are excluded. The replay now uses the same private
load-only pool as the native worker, including both sessions in the
[14,848 MiB grant](pool.json). Their combined driver reading at pool
sealing was 14,336 MiB. This is a numerical probe with an extra session,
so its timings are unsuitable for service comparisons.

## Is rounding the last projection sufficient?

The [offline calculation](rounding.jq) subtracts the archived
[winning-to-gold log probability differences](../routed-batches/density/)
from the current winning logits. With a common normalization the difference
equals the logit gap. This assumes the two recordings have the same raw
gaps. It rounds both values to nearest BF16 with ties to even, retaining
the smaller-ID tiebreak. It changes no input, tensor, score or inference
setting in the running model.

Of the 22 common misses, 20 remain strictly below the winner. The tied
gold ID in question 2464 is larger than the existing winner. For question
11120 it is smaller. Other candidates can also tie, so **at most one**
of the 22 could be recovered under these assumptions. Rounding earlier
activations could change the logits themselves. The calculation does
not establish what caused the differences or certify Flare precision.

## Reproduction

Run `bash check.sh` in this directory to check the retained IDs, lengths,
winning logits, comparison counts and rounding summary. The full score
vectors are compared in memory only. Recompute them with the original
checkpoint, its audited layout, both frozen panel files and the UUID of
the visible GPU at ordinal zero.

```sh
bash replay.sh "$MODEL" "$LAYOUT" "$PANEL_DIR" "$GPU_UUID" > "$WORK/replayed.jsonl"
cmp results.jsonl "$WORK/replayed.jsonl"
```

The script checks the checkpoint manifest before and after replay and
verifies both panel digests before selecting prompts. The native
`--execution PLUGIN.json GPU_UUID` entry takes a trusted local descriptor.
The script builds that descriptor from the archived allocation. The
standalone entry does not authenticate arbitrary plugin packages.

## Comparing native implementations

For a change to the mixed decoder headers, use the same current replay
harness against two compatible source trees. The following example
compares the first 29 prompts in the grant replay. Run it from the MuxRT
root with an audited model, its layout and the installed A16 descriptor.

```sh
case_dir=replays/evidence/graph-checkpoint/qwen4-fp4-local/grant-order
bash "$case_dir/requests.sh" "$PANEL_DIR" | jq -c 'select(.step==127)' >"$WORK/requests"
bash extensions/mixed-moe/compare-logits.sh "$CONTROL_TREE" "$MODEL" "$LAYOUT" \
    "$DEPLOYMENT/package/plugin.json" "$GPU_UUID" "$WORK/requests"
```

The native probe writes one raw 248,320-element FP32 row per output to
a private temporary file for each arm. It aborts on any request failure.
The script checks both file sizes, compares all bytes, emits a compact
summary and removes both files. Budget approximately 1.9 MiB per generated
position for the two files together. The shared harness compares decoder
arithmetic only. Run service checks separately for sampling and timing.
