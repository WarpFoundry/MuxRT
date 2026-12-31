# One reduction order for prompt and decode

The opt-in `--uniform-matrix` worker passed full-history recomputation for 42 synthetic requests on the RTX 5060 Ti. Development accuracy was 247/384. It missed eight questions answered correctly in both Flare runs. Keep the default worker unchanged.

## Recompute check

The [earlier matrix worker](../compute-mode/) changed scores on six of the first nine requests, including two changed winners. This run kept incremental and recomputed scores bitwise equal at all 27 positions of those nine requests and another 132 positions from 33 requests with varying chunk limits. The additional prompts span 1 to 2,045 tokens. The [input generator](inputs.sh) fixes all token IDs, output counts and chunk limits.

The direct stream harness resets a second session for each step and recomputes the entire history, including the generated suffix as prompt tokens. Each comparison checks the position and 248,320 FP32 scores. The incremental side uses the requested step size. The reference side uses the plan's 512-token limit. The 39,482,880 comparisons are within MuxRT and do not measure agreement with Flare.

The new policy keeps the paired normalization, three mixer partial sums, MXFP8 accumulation order and W4A16 matrix paths for short spans and decode. A single row uses separate warps for the three mixer planes, fixed column counts on eligible MXFP8 projections and eight-job expert tiles. Larger spans can use different workgroup shapes without changing reduction order. The model, storage types, weights, scales and memory plan are unchanged.

## Native runs

All three native builds reproduced all 720 generated IDs and winning logits across the 45 speed requests. The table shows median first-step milliseconds and decode tokens per second for five measured requests per length. These are native timings with full readout. Host activity included compilation and a checkpoint import during some runs.

| Build | 16 | 128 | 512 |
|---|---:|---:|---:|
| Uniform arithmetic, s1 | 94.43 / 19.70 | 110.72 / 19.57 | 272.70 / 19.36 |
| Specialized single rows, s2 | 88.41 / 57.44 | 118.47 / 56.92 | 283.38 / 54.76 |
| Integrated, s3 | 57.03 / 56.54 | 118.42 / 56.30 | 281.95 / 54.12 |

The first and integrated builds also matched all 384 development IDs and winning logits. They missed 15 and 12 questions correct in the respective Flare passes, eight in common. The [earlier matrix schedule](../routed-activation/) had 249 correct and six common misses. No holdout prompts were run.

Relative to the previous experimental matrix schedule, 21 of 384 development winners changed. Five changes gained a correct answer and seven lost one. Group A (under 128 input tokens) had four changes in 75 prompts, group B (128–512) had 17 in 303, and group C (over 512) had zero in six. These groups are descriptive only. The same policy served all lengths.

## Installed service

One installed run used 45 requests on the same card and matched all 720 native IDs. Each cell uses five measured prompts, with two warmups per round and length. The service returns log probabilities while the native stream returns winning logits. These score representations are not compared. The GPU UUID in the archived trace is replaced with GPU-0.

| Tokens | Device prefill ms | Client TTFT ms | Next 15 tokens ms | Decode tokens/s |
|---:|---:|---:|---:|---:|
| 16 | 53.57 | 54.41 | 259.75 | 57.75 |
| 128 | 114.26 | 114.65 | 261.73 | 57.31 |
| 512 | 279.33 | 280.13 | 271.06 | 55.34 |

At 512 tokens the [historical Flare measurement](../gb206-replay/) was 276.13 ms device prefill, 281.97 ms TTFT and 57.40 tokens/s. The uniform build still trailed on device prefill and decode. No paired Flare run took place here. The [previous matrix build](../mixer-schedule/) decoded faster at all three lengths. Keep this policy opt-in for consistency testing.

## Reproduction

From the repository root follow the [build instructions](../../../../../extensions/mixed-moe/matrix/) and run `bash extensions/mixed-moe/check-uniform.sh "$MODEL" "$LAYOUT"` on the pinned checkpoint. For the combined direct run, concatenate the 45 speed requests from [check-matrix.sh](../../../../../extensions/mixed-moe/check-matrix.sh), the 42 rows from inputs.sh, then the 384 development requests. Use the direct stream binary with the installed uniform descriptor. For the service, run `q4-speed probe-muxrt 5 "$HOST" "$DEPLOY"` after import with one session, 2,048 context tokens and reference storage.

Run `bash check.sh` here to recheck the archive. The two historical prototypes apply uniform.patch.gz or fast.patch.gz separately inside extensions/mixed-moe at 3f73c3fe using `patch -p1`. Both used the experimental matrix build and its original descriptor before the separate policy tag was introduced. The first recorded nine strict cases in a separate process, then speed and development. The specialized build ran the original nine before speed and the additional 33 separately. The integrated worker ran all 42 in one process. See [binary hashes](binaries.sha256).
