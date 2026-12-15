# Serial Qwen3-4B across 1024-token boundaries

On an RTX 5060 Ti with driver 595.112.07, worker 19abd77e ran the
same checkpoint files and token IDs as vLLM 0.35.0 within each
precision. Both provisioned two 4096-token sequences with 16-token
pages and 1152 MiB of BF16 KV. No pruning, speculation, prefix reuse
or sampling. BF16 used full reduction and NVFP4 used the existing
compressed-tensors checkpoint with the standard reduction policy.
MuxRT reserved 12025 MiB for BF16 and 6454 MiB for NVFP4.

Each engine warmed up once, then ran eight independent inventory
lookups forward and backward. Prompt lengths were 1025, 1536, 2047,
2049, 2560, 3072, 3584 and 4032. Generation continued for 64 tokens
even after EOS. The exact answer before the first stop marker counted
once per prompt. All 64 tokens were stable across order within each
engine. MuxRT retained all vLLM successes. The two additional NVFP4
successes were the 1025-token and 2560-token inputs.

| Precision | Engine | Prefill tok/s | Decode tok/s | Client output tok/s | Correct |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | vLLM | 5548.50 | 46.42 | 35.44 | 5/8 |
| BF16 | MuxRT | 5851.76 | 51.80 | 38.94 | 5/8 |
| NVFP4 | vLLM | 17549.96 | 111.64 | 90.62 | 3/8 |
| NVFP4 | MuxRT | 19460.22 | 114.84 | 94.43 | 5/8 |

Each length improved in both phases when pooling the two orders.
Aggregate BF16 gains were 5.47% prefill and 11.59% decode. NVFP4
gains were 10.88% and 2.87%. Prefill divides total prompt tokens
by summed TTFT. Decode divides 63 tokens per request by summed
first-to-last token time. MuxRT timestamps dispatch completion and
vLLM timestamps host delivery. Client output includes TTFT and
request overhead. There is one warm process per engine and precision,
MuxRT first. These eight examples cannot establish general quality
or concurrent throughput.

The NVFP4 tokenizer exports a 2048-token right truncation limit.
A preliminary run dropped the last four questions before length
padding and was discarded. This replay disables tokenizer truncation
and padding before assembling prompts. All four files share the same
schedule digest. The CLI chat adapter also disables export-time
truncation so the executor can reject an oversized request intact.

## Replay

Use the [extended plugin profile](../../../../extensions/dense-cuda/README.md#optional-longer-context).
The recorded descriptor inserts two spaces followed by
`"context_tokens": 4096,` on line two. Keep all other fields unchanged.
With local checkpoint paths BF and FP, audit the archived data using

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
python "$T/check_extended.py" "$BF" "$FP"
```

For fresh runs, use separate output paths and the vLLM Python
environment for the second command. Add --full-reduction on BF16 only
and isolate the full-reduction compile cache.

```sh
python "$T/prefill_slice.py" "$MODEL" "$CLI" native.json --serial --extended --slice-ms 0
python "$T/staggered_vllm.py" "$MODEL" stock.json --serial --extended
```

## Capacity and text entry

The installed context.py check passed on 4B BF16, 4B NVFP4 and
0.6B BF16. Two distinct 4032-token prompts each generated 65 outputs
and cached 4096 positions (the last output needs no KV slot). Each
matched solo output. A request needing a 4097th position failed and
the next legal request matched solo after page reuse.

After d832df3e the NVFP4 chat CLI answered 738 when asked for that
number after 2100 repetitions of a single-token word. A 4100-word
input raised a context error. The phase measurements above use raw
token IDs and the earlier math-preview CLI.
