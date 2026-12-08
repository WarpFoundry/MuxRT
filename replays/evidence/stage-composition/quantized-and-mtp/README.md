# Additional whole-package regressions

The W4A16 panel used the archived Qwen3-4B weight-only four-bit target with a DSpark draft. Four warm-ups preceded 42 batch-one requests capped at 64 tokens. The three Qwen3.5-4B arms used the AxonMill confirmation panel and its original packages. Sixteen warm-up prompts preceded 16 prompts × 5 repeats with 64 generated tokens. AR is the ordinary BF16 target, BF16 and INT8 select different proposal heads. All four panels used the real service, one in flight and worker CPUs 0–7 on the RTX 5060 Ti. Input IDs, prompt/repeat identity and all generated tokens were checked.

The older 4B MTP controls recorded whole-request wall time. Their worker-local decode clocks have a different endpoint from the service decode clock used for W4A16. The result compares each workload on its original timing boundary. The ordinary and BF16-proposal MTP arms remain slightly below historical request throughput. The INT8 proposal and W4A16 arms exceeded their throughput references in this run. [Rates and parity](summary.json)

After direct worker-frame parsing, the same three 4B arms were replayed with identical warm-up, output limits, CPU placement and clock boundaries. Each reproduced all 80 outputs. Whole-request throughput was 40.05, 70.95 and 76.49 tok/s for ordinary BF16, BF16 proposal and INT8 proposal respectively, compared with 39.89, 70.87 and 76.26 in the frozen controls. These are service observations across separate starts. Small differences include run-to-run variation. [Matched replays](frame-replay/summary.json)

The corresponding transport recheck on the 4B W4A16 target reproduced all 42 outputs at 226.41 decode tok/s, versus the frozen 225.35. Whole-request throughput was 187.11 versus 186.33 tok/s. [W4A16 comparison](frame-replay/w4a16.json)

## Original 0.8B service confirmation and transfer

The published Qwen3.5-0.8B edge package served the original eight GSM8K prompts for 16 repeats with a 64-token budget. Each start warmed all eight prompts. AR and INT8 used one start each, and BF16 used four starts with four measured repeats each, as in the frozen experiment. The mixed-topic transfer replay used one warmup and five repeats of eight prompts per profile. The client timed from submission to receipt of all output tokens.

| Panel | Profile | Archived request tok/s | Current request tok/s | Equal to archived MuxRT | Equal to archived SGLang MTP |
| --- | --- | ---: | ---: | ---: | ---: |
| GSM8K | AR | 73.39 | 74.52 | 128/128 | 128/128 |
| GSM8K | BF16 draft | 265.46 | 266.44 | 128/128 | 128/128 |
| GSM8K | INT8 draft | 290.12 | 292.01 | 128/128 | 128/128 |
| Transfer | AR | 73.06 | 75.09 | 40/40 | 20/40 |
| Transfer | BF16 draft | 247.12 | 248.12 | 40/40 | 20/40 |
| Transfer | INT8 draft | 275.02 | 276.26 | 40/40 | 20/40 |

Run the stage-composition panel with `--mtp --tokens 64` and the listed warmup count. Select the package's `ar`, `mtp-bf16` or `mtp-draft-int8` profile. For the BF16 GSM8K run split the reference by `service_session` and start the service for each group. Each raw row has the request ID, repeat, input and output IDs and elapsed seconds. The upstream comparisons use the archived SGLang runs. [GSM8K](08b-service/confirmation/summary.json) · [Mixed-topic transfer](08b-service/holdout/summary.json)
