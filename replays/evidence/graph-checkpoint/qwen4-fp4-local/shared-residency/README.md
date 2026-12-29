# Three native workers on one RTX 5060 Ti

On December 29, 2026 we tested SmolLM2-135M-Instruct and Qwen3-0.6B
(BF16) alongside Qwen4-35B-A3B-FP4-Local with the original nine shards.
The only plan change from ../placement-trials/broad-plan.json was allocation.
The Qwen4 plan reserves 11,775 MiB on the GPU and 10,421 MiB on the host.
Run ./check.sh here to verify the compressed replies against isolated runs.
GPU UUIDs are replaced with GPU-0. The host SHA-256 was
9f2801be58a40d020dd58d5d711d25ca35f895b2b17ec71cc700164689f6a9b5.

| Deployment | Completed | Interrupted | Samples with three GPU processes | Sampled peak MiB |
|---|---:|---:|---:|---:|
| all.json | 15 | 1 | 179 / 433 | 13,706 |
| rev.json | 15 | 1 | 72 / 227 | 13,706 |

Each service handled five rounds of 16, 128, 512, 513 and 1,009 input
tokens. All 480 generated IDs and log probabilities matched isolated runs.
The extra Qwen4 stream in each service stopped after one matching token.
Both peers and a replacement Qwen4 request completed. Service intervals
overlapped for all three models in each of the four later rounds. This
does not establish concurrent kernel execution. The reversed manifest
changes declaration order. Actual load order depends on the scheduler.
Process-tree samples taken with decoder_panel/q4-speed/resources.cpp
can miss short-lived processes and peaks between observations.

## Limited capacity

With a logical cap of 13,000 MiB, the request order was SmolLM2, Qwen3,
Qwen4, SmolLM2, Qwen3. Fixed placement refused Qwen4 with 10,089 MiB
available and a 1,686 MiB deficit. All four peer responses matched.
With idle eviction enabled, Qwen3 released 2,085 MiB and Qwen4 later
released 11,775 MiB. All five responses matched, including reloaded Qwen3.
The Qwen4 request took 25.88 s including a 20.42 s load. These are
capacity and isolation tests. They cover neither physical OOM recovery
nor the matched Flare performance and accuracy gates.

## Replay

Use AxonMill offline to generate trio.json with the mixed plan compiler
and these options. Keep the original checkpoint in place.

```sh
--device-mib 11776 --host-mib 11264 --placement min-host --fit-prompt 512 \
--kv-dtype float8_e4m3fn --moe-prefill nvfp4
```

Build the mixed plugin with that plan and import Qwen4 under shared with
context 2048 and one session. Put the two dense package directories at
small and other as in all.json (context 1024, two sessions each).
Compare resolved plans and worker digests with placement.json. Set HOST
to the installed executable and GPU to the physical GPU UUID.

```bash
export MUXRT_LOCAL_STORAGE=reference
panel=../../../../benchmarks/decoder_panel
s=../scored-resume/SmolLM2-135M-Instruct-scored.json
o=../scored-resume/Qwen3-0.6B-scored.json
bash "$panel/check-resume.sh" "$HOST" shared --scores >isolated.json
bash "$panel/check-coexist.sh" "$HOST" all.json isolated.json "$s" "$o"
bash "$panel/check-coexist.sh" "$HOST" rev.json isolated.json "$o" "$s"
jq -s . isolated.json "$s" "$o" >refs
jq --arg dev "cuda:$GPU" '.memory_limits_mib={($dev):13000}' all.json >pressure.json
jq '.evict_idle_fixed=true' pressure.json >evict.json
./pressure.sh "$HOST" pressure.json refs
./pressure.sh "$HOST" evict.json refs
```
