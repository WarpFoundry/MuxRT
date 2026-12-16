# SmolLM2-1.7B-Instruct BF16 on RTX 5060 Ti

Worker revision `29d416bf` and vLLM 0.35.0 used the same unpruned
checkpoint, greedy sampling, BF16 KV, full reduction, four active slots,
1024 tokens per slot and 16-token pages (768 MiB KV). Both ran without
speculation or prefix caching. MuxRT reserved another 2328 MiB for
`row-cache-24`. We matched KV capacity, not total resident memory.

One warm-up burst precedes eight measured bursts of four prompts.
Prefill counts all input tokens through the last first token in each burst.
Decode counts only subsequent tokens until the last response. Both include
service and client costs. Generation continues for 64 tokens regardless of
stop markers. Scoring uses the first answer, allowing spaces after commas.

| Order | Prefill tokens/s, MuxRT / vLLM | Decode tokens/s, MuxRT / vLLM | Gains |
| --- | --- | --- | --- |
| MuxRT first | 9443 / 8423 | 508 / 437 | +12.11%, +16.35% |
| vLLM first | 9507 / 8779 | 511 / 437 | +8.29%, +16.84% |

Both engines got the same 17/32 correct in each order. Only `add/3`
differed (all 64 tokens, both wrong). This development panel covers copy,
counting, sorting and addition. It cannot establish general quality,
long-context speed, mixed-model throughput or NVFP4 behavior.

From the repository root set MODEL to the checkpoint and BIN to the
installed executable. To audit the checked-in reports run the last command
with OUT set to `replays/evidence/agent-mix/smol-window`.

```bash
T=replays/benchmarks/native_stock
PROFILE=extensions/dense-cuda/plain/plugin.json
OUT=$(mktemp -d)
for tag in bf16-muxrt bf16-vllm bf16-reverse-vllm bf16-reverse-muxrt; do
    opts=()
    if [[ $tag == *muxrt ]]; then opts=(--binary "$BIN"); fi
    python "$T/client_burst.py" "$MODEL" "$OUT/$tag.json" --stream --sequence-profile "$PROFILE" "${opts[@]}"
done
python "$T/check_client_burst.py" "$OUT" "$MODEL" bf16 --stream --sequence-profile "$PROFILE"
```
