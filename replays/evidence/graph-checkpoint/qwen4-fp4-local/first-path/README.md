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
