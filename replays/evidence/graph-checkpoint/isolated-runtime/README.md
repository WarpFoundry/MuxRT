# Mixed service with a separate native runtime

On 2026-12-21 the full MuxRT host and optional builder from b270e94a
prepared SmolLM2-135M-Instruct (capacity 160) and DDPM CIFAR-10 32
deployments with AxonMill fdb13d6. All three Linux archives came from
a clean snapshot of the same commit with version joint-b270e94a.
The graph worker targeted sm_120. The isolated and mixed checks ran on
one RTX 5060 Ti using the separate graph runtime. The deployment packages
include their own workers. Preparing the diffusion deployment still uses
the checkpoint plugin from the full archive.

| Plan | Frontend | Interleaved pairs | Resident before / after (MiB) | Released on exit |
| --- | --- | ---: | ---: | --- |
| Fixed | ONNX | 4 | 1410 / 1410 | Yes |
| Fixed | Torch | 4 | 1410 / 1410 | Yes |
| Adaptive | ONNX | 4 | 1378 / 1378 | Yes |
| Adaptive | Torch | 4 | 1378 / 1378 | Yes |

The adaptive selector chose the smaller decoder workspace (10,467,072
versus 17,225,472 bytes per slot) and retained the original denoiser.
All mixed replies matched their isolated controls. Memory totals are
sums of process readings after warmup and after four pairs. These samples
do not measure peaks, accuracy on a labeled dataset or serving speed.

Use the AxonMill checkout at fdb13d6 and Python 3.12 to replay the
records from this directory. The verifier checks the optimizer identity.

```sh
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
(cd "$AXONMILL" && python3 -Bm axonmill.compilers.build_optimizer "$work/optimizer")
"$work/optimizer" verify-v1 adaptive.json --control fixed.json
```

The original run also passed verification with the trusted runtime archive.
Substituting the import host digest into the Torch mixed service record
failed validation. The archives and exports were temporary. Follow the
[installed suite instructions](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#分开验收构建机与轻量部署机)
to generate a new pair of reports with a fresh set of matching archives.
