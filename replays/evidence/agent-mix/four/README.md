# Four concurrent Qwen3-4B requests

The 0a78d7d9 worker ran on one RTX 5060 Ti, driver 595.112.07.
Both engines used the same files within each precision, 1024 context,
four slots, 576 MiB BF16 KV, 16-token pages, greedy selection and
64 generated tokens per request. No pruning, prefix reuse or speculative
decoding. vLLM 0.35.0 used full BF16 reduction for BF16 and the standard
compressed-tensors settings for NVFP4. MuxRT used gate-cache-36 for
BF16 and the installed SM120 plan for NVFP4. Resident grants were
11468 MiB and 5897 MiB respectively.

Each process warmed one group, then processed 16 groups of four
requests without a deliberate arrival delay. Each group contains two
short tasks and two inventory queries. Requests use the same token IDs
across runs. The MuxRT host may submit some prompts before the group
is complete and splits wider prefill dispatches into pairs internally.
The decoder has native graphs for widths one through four.

## Measurements

The first pass ran MuxRT before vLLM in each precision. Reverse runs
swapped engine order on the same inputs. Rates below use tokens/s.

| Run | Precision | Engine | Prefill | Decode | Client output | Short /32 | Lookup /32 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | BF16 | vLLM | 5686.82 | 186.41 | 160.16 | 27 | 27 |
| First | BF16 | MuxRT | 5911.57 | 192.71 | 164.45 | 28 | 28 |
| First | NVFP4 | vLLM | 20269.90 | 463.89 | 418.43 | 20 | 13 |
| First | NVFP4 | MuxRT | 25431.99 | 467.06 | 427.03 | 20 | 11 |
| Reverse | BF16 | vLLM | 5717.61 | 186.46 | 160.28 | 27 | 27 |
| Reverse | BF16 | MuxRT | 5855.40 | 192.67 | 164.18 | 28 | 28 |
| Reverse | NVFP4 | vLLM | 21981.40 | 465.29 | 421.95 | 20 | 11 |
| Reverse | NVFP4 | MuxRT | 23835.89 | 465.76 | 422.72 | 20 | 11 |

Prefill counts prompt tokens over time from the earliest accepted
request until all four have returned one token. Decode counts subsequent
tokens after this boundary until the last completion. Client output
counts all generated tokens over the wall time from submission through
receipt of all four outputs. Rates pool counts and times over groups.
Phase timestamps use internal dispatch completion for MuxRT and async
host delivery for vLLM. The two orders do not increase the number of
independent inputs. This measures a burst workload on one device.

## Quality

Scoring stops at the first end marker. A gain on another prompt cannot
offset a lost reference success. The first BF16 comparison retained
every vLLM success and gained lookup/3 and sort/2. The first NVFP4
comparison missed lookup/25, lookup/29 and lookup/31 and gained
lookup/15. This fails the four-way quality requirement.

Two additional NVFP4 controls kept four available slots and issued
one request at a time. The one-token control and the full 64-token
control produced identical first tokens within each engine. Each
engine scored 31/64 in isolation. In the first pass, MuxRT reproduced
all 4096 of its isolated tokens. vLLM changed 35 streams relative to
its isolated run, including six first tokens. The three successes
missing from MuxRT all changed on the first token in vLLM. This
locates the difference before decode and does not establish its
numerical cause. The four-way comparison remains the acceptance gate.

In the reverse run BF16 again gained lookup/3 and sort/2 with no losses.
NVFP4 retained exactly the same successes across engines this time.
MuxRT again matched all of its isolated NVFP4 tokens. vLLM changed 31
streams against its own isolated control including two first tokens.
The three first-pass misses remain open. All four MuxRT runs contained
1008 shared four-way decode steps. NVFP4 decode gains of 0.68% and
0.10% are too small to infer a repeatable advantage from two runs.

## Reproduction

Insert `"max_sessions": 4,` with two spaces of indentation on line
two of the qk-norm descriptor before import. Use the local 4B paths
BF and FP and run the audit from the repository root.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
python "$T/check_four.py" "$BF" "$FP"
```

The audit exits nonzero while either phase or per-item retention fails.
Use separate output files for new measurements. In the vLLM environment
add --full-reduction for BF16 and isolate its VLLM_CACHE_ROOT. Each
NVFP4 control adds either --first-token or --isolated to both commands.

```sh
python "$T/prefill_slice.py" "$MODEL" "$CLI" native.json --four --quality-seed 408024 --slice-ms 0
python "$T/staggered_vllm.py" "$MODEL" stock.json --four --quality-seed 408024
```
