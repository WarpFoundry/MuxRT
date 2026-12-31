# First linear attention at 128 tokens

The recurrent output differs even on prefixes with identical observed inputs. For each of the seven [graph comparison](../graph-match/) prompts, stop before the first difference in either the packed QKV/Z/B/A projection or the convolved QKV. This retains 128, 77, 9, 10, 67, 126 and 3 rows respectively. All 420 retained rows differ at the recurrent output before gating (relative L2 0.002811) and at the output projection after gating (0.011585). Separately, all 860 rows with equal causal QKV windows of up to four tokens have identical convolution outputs.

| Boundary | BF16 words per row | Rows with any difference / 896 | Relative L2 |
|---|---:|---:|---:|
| Embedding | 8192 | 0 | 0 |
| Normalized input | 8192 | 0 | 0 |
| Mixed input | 2048 | 39 | 0.000072 |
| Packed projection | 12352 | 10 | 0.000099 |
| Convolution | 8192 | 36 | 0.000055 |
| Recurrent output | 4096 | 896 | 0.002780 |
| Output projection | 2048 | 896 | 0.011576 |
| Residual | 8192 | 896 | 0.012242 |

The [comparator](compare.cpp) divides the error norm by the Flare norm over each selected set. MuxRT converts sampled FP32 projection values to BF16 for comparison. Equality here does not establish identical internal arithmetic or state. The observation covers preparation and recurrence together. These synthetic inputs cannot attribute a development loss or establish speed.

## Reproduction

From this directory, run `bash check.sh` for offline consistency against the earlier residual report. For a fresh GPU comparison use the [same prerequisites](../graph-match/) and run

```sh
bash ../graph-match/capture.sh --first-path MODEL LAYOUT CORE FLARE_SOURCE FLARE PUBLISHER TRUST NEW_OUTPUT_DIR
```

The diagnostic uses a temporary native source copy and a private Flare build. It checks both observed and stock Flare twice against the archived top five, verifies native winners and logits, and compares [trace digests](files.sha256) and the [report](report.json). Each trace stores the eight arrays in table order for each prompt, 128 consecutive rows per array. The temporary build and raw arrays are removed on exit.

## Zero-state check

For position zero, the previous state vanishes. The [first-row check](initial.cpp) reads the observed convolved Q, K, V and the B projection and predicts the recurrent output. It rounds each normalized Q and K element, sigmoid(B), and the gain-weighted V to BF16. Keeping the scaled dot product in FP32 until the final multiplication gives 7,489 unequal values. Rounding it to BF16 first reproduces all 28,672 values across seven prompts and 32 heads. This arithmetic was selected after inspecting these traces. It does not determine the implementation uniquely or cover state decay and cross-token dependencies.

Use `--trial PATCH.gz` in place of `--first-path` to test a trusted local change against the same reference. The script applies the patch with `-p1` inside a private copy of extensions/mixed-moe, then adds the native observer and builds the candidate. It verifies the unchanged control first. The candidate report, raw digest and seven winners are saved separately.

## Carrying state across tiles

The [CPU replay](blocks.cpp) starts from the observed Flare inputs. It reads the first layer's two 32-element decay parameters from the verified original shards using the AxonMill layout. It solves the lower triangular correction within each tile, rounds coefficients and updates to BF16, and carries a matrix in FP32 between tiles. Each trial uses the same 3,670,016 output values. These are exploratory comparisons on the traces that informed the arithmetic.

| Rows per tile | Unequal values | Relative L2 |
|---:|---:|---:|
| 8 | 865,068 | 0.002473 |
| 16 | 529,320 | 0.002275 |
| 32 | 726,915 | 0.002620 |
| 128 | 894,644 | 0.003702 |

At 16 rows per tile the first tile differs in 199 of 458,752 values. The next row alone differs in 6,867 of 28,672. The prior state contribution remains unresolved. This experiment does not establish the reference tile size, native continuation equivalence or model accuracy. A streaming implementation must preserve the same causal history when a request ends mid-tile or a scheduler splits a grant.

Both capture modes above write blocks.json. Compare against the [position breakdown](blocks.json). The floating-point library can affect individual rounding ties. With a retained temporary trace, run `bash blocks.sh MODEL LAYOUT OBSERVED_TRACE` directly.
