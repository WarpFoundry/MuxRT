# BF16 native panel on RTX 5060 Ti

MuxRT ac932e43, decoder archives built with version `bench`, AxonMill
2f73cd3, Qwen3-0.6B, driver 595.112.07. The stock offline bundle command
selected combined_graph with 16 direct stream turns. ONNX supplied the plan
and Torch Export supplied the cross-check. This capture uses one resulting
bundle. The checkpoint file, configuration, tokenizer and panel digests match
both [archived references](../paired-stream/). The physical layout changed.
The current audit verified 311 parameters. No other engine ran inside MuxRT.

Run the [native client](../../../benchmarks/decoder_panel/) with the original
panel to collect new observations. To recompute this report without a GPU,
run from the repository root.

```sh
dir=replays/evidence/graph-checkpoint/native-panel
bash replays/benchmarks/decoder_panel/compare.sh "$dir/native.json" |
  jq -e --slurpfile expected "$dir/summary.json" '. == $expected[0]'
```

Each entry gives median time to first ID and median time for the remaining
15 IDs in milliseconds. The two peer columns come from previously recorded
runs. The native column uses the second full capture, taken after compilation
and linting finished. Both native captures returned the same answers and IDs.

| Input IDs | MuxRT | vLLM 0.35.0 archived | SGLang 1.0.0 archived |
| ---: | ---: | ---: | ---: |
| 16 | 4.45 / 54.52 | 7.75 / 52.29 | 6.70 / 49.64 |
| 128 | 7.24 / 55.06 | 8.55 / 52.38 | 7.39 / 51.16 |
| 512 | 20.18 / 57.72 | 17.85 / 54.32 | 16.39 / 51.82 |

MuxRT answered 86 of 384 questions correctly. Both peers answered 87.
Against vLLM, MuxRT gained row 111 and lost rows 23 and 105. Against
SGLang it lost row 224. Row numbers start at zero. Quality, long prefill
and decode all remain open. This historical comparison provides no release
approval. It lacks contemporaneous peer launches and peak memory sampling.
