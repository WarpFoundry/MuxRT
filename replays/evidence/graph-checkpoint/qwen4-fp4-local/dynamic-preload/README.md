# First-route expert preloading on RTX 5060 Ti

Use this option for a long-running worker when startup latency and host
memory permit. Demand loading remains the default. This comparison covers
MuxRT only. The [independent Flare comparison](../gb206-replay/) still has
unresolved activation scale and answer differences.

## Same worker, two plans

The plans differ only by `routing.preload_experts=true`. Both use the
same Qwen4 FP4 checkpoint, BF16 routed inputs, FP8 KV cache, 512-token
chunks, 14,848 MiB device and 7,383 MiB host grants. The worker reads
packed expert bytes into 6,320 provisional GPU slots and 3,920 host slots
at startup. Each layer keeps the first 158 distinct experts in token and
rank order, exchanging unclaimed images as needed. The 357 replaceable
GPU slots remain available. The checkpoint, quantization and router stay
unchanged.

Each cell shows demand / preload medians over ten measured requests per
length. The last column gives client throughput after the first token.

| Input tokens | Device prefill ms | Client TTFT ms | Decode tokens/s |
|---:|---:|---:|---:|
| 16 | 170.42 / 77.22 | 170.77 / 77.59 | 56.86 / 65.65 |
| 128 | 384.29 / 305.56 | 384.71 / 305.94 | 51.90 / 63.13 |
| 512 | 1121.76 / 1054.82 | 1122.34 / 1055.19 | 57.36 / 62.96 |

The two demand runs differed substantially. At 512 tokens, median physical
reads fell from 164.47 to 2.74 MiB and TTFT fell from 1,446 to 1,035 ms.
The second run beat both preload runs (1,055 ms each). Filesystem cache
state was uncontrolled. Preloading did not consistently win at this length.
First response including startup took 60.4 and 30.9 seconds on demand,
80.9 and 42.2 seconds with preloading. Sampled peak anonymous memory rose
from 3,693 to 6,751 MiB. Disk medians omit four measured preload requests
without usable counters. All response timings are included.

## Reproduction

Build the mixed-moe worker with [the original plan](../routed-batches/a16.json)
and [the preload plan](preload.json). AxonMill ba47c5d generates the latter
with `--device-mib 14848 --host-mib 7383 --placement min-host --fit-prompt 512
--kv-dtype float8_e4m3fn --moe-prefill bf16 --fixed-order first-route --preload-experts`.
Import each with a 2,048-token context and one session. Use
[the pressure probe and GPU sampler](../request-pressure/#reproduction)
in order opt1, off1, off2, opt2. Each fresh process runs five rounds with
two warmups and one timed request per length, generating 16 tokens each.

```sh
MUXRT_PROBE_SCOPE=1 systemd-run --user --scope --quiet -p MemoryMax=18G \
    -p MemorySwapMax=512M "$CLIENT" probe-muxrt 5 "$HOST" "$DEPLOYMENT"
```

The earlier pilot used separate binaries with identical descriptors in
order base1, stage1, stage2, base2. Stage enabled preloading in the worker
before the plan flag existed. Pilot TTFT medians were 112 / 71, 385 / 307
and 1,123 / 1,054 ms. These runs are excluded from the table. A preliminary
probe stopped after three warmups on an inaccessible process I/O counter.
The corrected probe records unavailable counters and ran each pass in full.

Run `bash check.sh` here to validate normalized logs against archived
prompts, IDs and scores, recompute medians and check telemetry. Run
`extensions/mixed-moe/check-experts.sh` with the checkpoint and layout
to test packed bytes, projection metadata, promotions and eviction.

The enabled plan reproduced all 768 archived A16 answers (245/384 and
248/384 correct). The same 20 questions answered correctly by Flare in
both independent runs remain missed. Scored full and resumed requests
matched at 16, 128, 512, 513 and 1,009 tokens. The source manifest passed
before and after the tests, including all nine original shards.
