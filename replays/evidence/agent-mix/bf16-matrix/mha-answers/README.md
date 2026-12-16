# Labeled SmolLM2-1.7B-Instruct BF16 replay

Candidate ccd4b23e lives on `experiment/mha64-bf16-span`. It shares
the CUDA span kernel between 128-channel grouped attention and
64-channel MHA. Each MHA tile normalizes 256 keys and prefill shares
that tile across four warps of queries. The dense worker changes
residual rounding around RMS normalization. Keep the production worker
at da4ef52d for these paths while the validation loss remains open.

The RTX 5060 Ti runs use the same unpruned checkpoint, tokenizer,
full BF16 reductions, four 1024-token slots, 16-token pages, BF16 KV,
greedy generation, no speculative decoding and no prefix reuse.
MuxRT uses row-cache-24 with 2328 MiB of extra weight views. Total
resident memory differs. Both engines emit 64 tokens per answer
through the same local streaming client. The first burst warms the
service. Each of the 32 subsequent bursts contains four requests.

Each seed yields 32 short tasks plus 96 inventory lookups split
evenly across prompts of 291, 531 and 771 tokens. We require the
complete answer before the first stop marker, ignoring outer
whitespace and one space following a comma. Timing includes all
64 tokens. Prefill ends at the last first token of each burst.
Decode counts only subsequent tokens through the last response.

## Development

On seed 408024 the previous worker at da4ef52d solved 17 short and
8 long tasks. The revised worker and vLLM 0.35.0 solved the same 17
short and 9 long tasks. The previous answer on inventory/48/19/2
stopped after 30. The candidate and vLLM both emitted 300. The development receipts
use one original vLLM run and a later candidate run for diagnosis.
Only the validation runs below test performance in both orders.

## Validation

The second seed 20261216 was held out until the candidate was built.
The revised worker and vLLM solved the same 16 short and 10 long
questions in each order. The previous worker solved 16 short and
11 long questions. It returned 106 for inventory/24/6/0. The candidate
and both vLLM runs returned 12. The score comparison against the
current external engine passes. The additional requirement to keep
all previous MuxRT successes fails. Both seeds are now development data.

| First service | Candidate prefill / decode tok/s | vLLM prefill / decode tok/s | Candidate gains |
| --- | --- | --- | --- |
| MuxRT | 13159.54 / 458.33 | 12733.95 / 406.75 | 3.34% / 12.68% |
| vLLM | 13158.16 / 459.43 | 12736.76 / 406.61 | 3.31% / 12.99% |

The previous worker reached 13056.58 / 473.44 tok/s in a separate
run. The candidate's decode cost increased. The validation check below
returns a failure for the lost answer. This small synthetic inventory
test has low absolute scores and cannot determine general quality.

## Replay

Use the shared BF16 client environment and an installed candidate and
previous worker. Run the two audit commands with the original local
checkpoint to check the archived data.

```bash
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix/mha-answers
P=extensions/dense-cuda/plain/plugin.json
for tag in ab-muxrt ab-vllm ba-vllm ba-muxrt previous; do
    opts=()
    case "$tag" in
        *muxrt) opts=(--binary "$NEW") ;;
        previous) opts=(--binary "$OLD") ;;
    esac
    python "$T/terminal_answers.py" "$SM" "$P" "$OUT/$tag.json" --seed 20261216 "${opts[@]}"
done
python "$T/check_terminal_answers.py" "$E/development" "$SM" "$P" --development
python "$T/check_terminal_answers.py" "$E/validation" "$SM" "$P" --seed 20261216
```
