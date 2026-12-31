# Does placement change W4A16 outputs?

At 256 tokens, all 32 repacks differed from their partition reference.
25,108 of 32,768 job comparisons changed position. **Zero output bits
changed** in active expert rows or partition sums. At 128 tokens both
placement and output stayed fixed. The fixed-layout controls also matched.

The [packing test](../route-order/) found that the same jobs can land
in different slots. This replay follows them through the first routed
layer of the pinned GB206 prefill graph on one RTX 5060 Ti.

For each of two input lengths and each half of the 256 experts, keep
one reference, repeat the same layout 15 times, then repack 16 times.
Validate every active job and its owner. Compare each active 2,048-wide
BF16 down projection in original route order and the complete BF16
sum against the reference. Check the reference sum independently by
adding active routes in rank order in FP32 and rounding once to BF16.
The host check accepts either sign of zero. Repeat checks compare bits.

## Scope

The inputs are the first 128 and 256 tokens of development row 212.
The archived MuxRT worker supplies BF16 activations, expert IDs and
routing coefficients. Each partition maps its own IDs to 0–127 and
masks other routes. The offline driver loads the deployment's packed
expert weights and gains, binds private allocations and clears scratch
for each pass. No Flare code runs in the MuxRT worker.

This isolates packing within a fixed expert partition. It does not
exercise dynamic residency, merging partitions, later layers or reuse
of dirty scratch. It cannot establish full-model repeatability,
cross-engine accuracy or speed parity.

## Reproduce

With CUDA_HOME set and the pinned model and deployment available locally,
run from this directory on the same device.

```sh
bash replay.sh "$CORE" "$MODEL" "$LAYOUT" "$DEVELOPMENT" > /tmp/fused-order.txt
bash check.sh /tmp/fused-order.txt
```

[Results](results.txt) list rows, partition, repack flag, layouts
differing from reference, moved jobs, changed route elements, changed
sum elements, changed elements on moved jobs and changed elements on
stationary jobs. Movement counts depend on scheduling.
