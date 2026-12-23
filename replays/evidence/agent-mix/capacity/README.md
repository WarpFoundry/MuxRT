# CUDA fixed grant sizing

Measured on an RTX 5060 Ti 16 GiB on 2026-12-15. The controller stayed
unchanged. The new plugins were built from the sources through 4a3197f2.
See [the earlier replay](../README.md) for inputs, arrival schedule and
limitations. The [offline check](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/check_capacity.py)
compares stored results, interpolation-free nearest-rank latency and grants.

## What changed

The CUDA adapter estimates the peak from live allocation sizes with 192 MiB
each for context and outside-pool headroom, 32 MiB for pool rounding and
32 MiB for alignment. Each plan also includes its existing 16 MiB work
allowance. On load, the adapter still measures the actual context, allocates
the backing and verifies the receipt. Newly imported packages receive these
estimates. Reimport an older package to change its embedded worker and plan.

| Worker | Old grant MiB | New grant MiB | Old backing MiB | New backing MiB |
|---|---:|---:|---:|---:|
| Qwen3-4B | 9033 | 8800 | 8704 | 8480 |
| SmolLM2-135M-Instruct | 1131 | 826 | 800 | 480 |
| SD 1.5 | 4368 | 2980 | 4032 | 2656 |
| Whisper-tiny | 784 | 592 | 448 | 256 |
| Four-model total | 15316 | 13198 | 13984 | 11872 |
| Additional Qwen3-0.6B | 2666 | 2084 | 2336 | 1760 |

The [original](../comparison.json.gz) and [new](planned-mix.json.gz)
shared grouped runs completed 165 identical scheduled requests each.
The sampled process peak fell from 14,506 to 12,394 MiB (14.56%).
The measured completion rate moved from 5.441 to 5.445 requests/s.
Speech P99 moved from 73.8 to 75.8 ms. These are single runs.
The same plugins also benefit independent deployments. This saving
measures changing the plugins, with no evidence of a memory advantage
over independent deployments using the same build.

The SD arena shrank from 1536 to 480 MiB. Inspection simulates first-fit
ranges, including fragmentation, both decoder lifetimes and convolution
packing. The remaining savings come from sizing the CUDA pool. The
[default](plan-plain.json.gz) and [cooperative](plan-cooperative.json.gz)
runs matched every reference RGB hash on the three image fixtures.
Whisper counts its actual weight, feature, cache and activation layout
through a counting allocator before uploading parameters.

## Maximum dense shapes

[Before](dense-before.json) and [after](dense-after.json) use the same
deterministic inputs. Each model first fills two 1,024-token contexts at
256 tokens per session per turn. Each subsequent request uses 1,021
prompt tokens and emits four output tokens, filling the final three KV
slots. Widths two, one and two exercise both graph widths and page reuse.
Pool high water matched live bytes at load. The process readings increased
by 2 MiB after decode on this GPU. The Qwen3-0.6B file contains a serialized
output matrix even though its configuration ties the readout to embeddings.
Only the embedding allocation contributes to the new grant.

From the repository root, use the deployment from the [mixed run](../README.md)
and an additional deployment for the small checkpoint. The SDK probe
expects each dense package at `$DEPLOY/<model>/package`. It does not
prewarm unrelated models. Repeat with the original build and a fresh
directory for the before measurements.

```bash
T=replays/benchmarks/native_stock
python3 "$T/check_capacity.py"
python3 "$T/dense_capacity.py" "$ARCHIVE/bin/muxrt" "$DEPLOY" > dense.json
"$ARCHIVE/bin/muxrt" import "$MODELS/Qwen3-0.6B" "$SMALL/Qwen3-0.6B"
echo '{"models":[{"device":"gpu","path":"Qwen3-0.6B/package"}]}' > "$SMALL/deploy.json"
python3 "$T/dense_capacity.py" "$ARCHIVE/bin/muxrt" "$SMALL" > small.json
jq -s add dense.json small.json > combined.json
```

## Packaged regression

Linux archive `muxrt-0.2.0-rc4-linux-x86_64.tar.gz` SHA-256
`63f260334d8b7df270c5605a18bfef497e4609d978048906930b91b4c25c57e8`
was rebuilt from the same plugin sources. The archive and development
worker binaries have different hashes. The following results are from
the archive, independently of the development build above.

- [Text](rc4-text.json.gz) matched all 3,072 tokens for 48 requests
  across both Qwen3 sizes and SmolLM2. All three reached batch width two.
- [File and stream inputs](rc4-files.json.gz) passed image, audio, joint
  and repeated ASR checks, including silence.
- [Two panels](rc4-mixed.json.gz) combined Whisper and Qwen3-0.6B with
  SD 1.5 or Qwen2.5-Omni-3B.
- [Modal checks](rc4-modal.json.gz) include DDPM at 1, 8 and 50 steps
  plus red, blue, audio and joint Omni inputs.
- [SD 1.5](rc4-final-sd.json.gz) matched the existing three-image quality report.

The [rc4 control](rc4-control.json.gz) and [rc4 grouped run](rc4-mix.json.gz)
have identical binary and worker hashes. Both peaked at 12,394 MiB. The
same 165 requests completed in 31.09 and 30.35 seconds respectively.
Speech P99 fell from 130.2 to 73.5 ms and the longest chat rose from
3.94 to 4.30 seconds. A low-priority CPU build overlapped this pass.
Treat timings as a regression check. Use the following command to check
the two packaged reports.

```bash
D=replays/evidence/agent-mix/capacity
python3 replays/benchmarks/native_stock/check_agent_mix.py "$D/rc4-control.json.gz" "$D/rc4-mix.json.gz"
```
