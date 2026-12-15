# Per-layer NVFP4 prefill interventions

This is a private CUDA replay of Qwen3-4B-NVFP4 on the RTX 5060 Ti.
It changes only the order of FP32 squares and additions in RMSNorm.
The [production worker](../README.md) and [16/8 FMA worker](../../../../rms-trees/README.md)
supply independent endpoint traces. The latter matched the first tokens
and exact-match grades of the fresh vLLM 128 control. The two MuxRT
endpoints share the checkpoint, BF16 residual rounding boundaries,
activation encoding, attention, matrix projections and decode kernels.

## Method

Each prompt runs alone in one continuous prefill. The probe numbers
operations from zero. At block L, site 2L forms the gate/up input after
attention. Site 2L+1 prepares the next block's QKV input. The last block
has no following QKV projection. The initial embedding norm is fixed.
For each of the 71 sites the probe records the site index, active rows,
unequal E2M1 codes, unequal E4M3 scales and the first affected channel
as a flat index. An unchanged tensor uses its element count as a sentinel.
A scale mismatch points to the first channel in its group.

A limit of k replaces exactly the first k sites with the alternative
reductions. With all 71 enabled, a second calculation on the same
committed residual packs the production reduction into a temporary
buffer. The worker compares logical values on the GPU and uses only
the alternative data for the next projection. A site with identical
packed outputs and unchanged residual cannot change the subsequent
computation when moving the limit past it. For every differing site
we run the prefix through that site and leave the rest in production
order. This measures the effect conditional on earlier changes, not
an isolated replacement with all other layers fixed.

Both endpoints and all intermediate replays use greedy generation up
to the first chat stop or 64 tokens. The checker compares endpoint
tokens through the stop with archived staggered responses. It checks
the production and alternative scores against all six vLLM controls.
These diagnostics include device synchronization and extra allocations.
They cannot be used to compare speed.

## Observations

All 128 responses matched their respective archived endpoint through
the first stop at both limits. Of 9,088 site comparisons, 705 changed
one or more codes or scales. Including both endpoints the probe ran
961 generations. Original inventory prompts occur twice.

| Panel | Rows with packed differences | First tokens changed | Responses changed | Answers gained | Answers lost |
|---|---:|---:|---:|---:|---:|
| Original, 64 requests | 43 | 23 | 24 | 7 | 1 |
| Independent, 64 requests | 45 | 12 | 18 | 1 | 5 |

Two original requests each had exactly one changed E2M1 code and
no change to the scale bytes on the alternative trajectory. Coordinates
and output indices are zero based.

* For add/6, site 5 changed row 19, channel 337. The answer changed
  from 99273 to the correct 116473 starting at output index 0.
* For sort/2, site 12 changed row 51, channel 845. Output first changed
  at index 9. The alternative moved 37 from the fourth position to the
  end, losing a previously correct answer.

Only limits 0, 1 and 11 retained every production success. Across all
72 limits, each common limit missed at least four request instances
solved by one or more frozen vLLM controls. Independent lookup/2 was
never correct, even though fresh vLLM with its default token budget
answered it correctly. This rules out this particular family of common
prefixes as a complete fix. No result is used to choose a production
kernel or route an individual prompt.

## Reproduction

Use a local CLI with the dense CUDA plugin, the NVFP4 model directory,
the CUDA 13 environment and Python with tokenizers. The first command
builds in a new directory. The last command checks archived receipts.

```sh
T=replays/benchmarks/native_stock
work=$(mktemp -d)
python3 "$T/rms_causal.py" "$BIN" "$work/probe"
python3 "$T/rms_causal.py" "$work/probe/bin/muxrt" "$work/run.json" --model "$FP"
python3 "$T/check_rms_causal.py" "$FP"
```

Append `--require-parity` to require a single limit that retains every
production and control success. This stricter check currently fails.
