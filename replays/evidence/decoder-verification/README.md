# Two frontend decoder verification

MuxRT fd155300 native host and graph worker (sm_120), AxonMill 29d083a
portable optimizer, prompt 1 8 15, four generated tokens. The installed
directory used a locally rebuilt host and worker, current graph importer
and an existing CUDA probe. This checks execution, not archive assembly.

Use the [installed test](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#安装目录联合检查)
for each row with the same exports. The Torch example used AxonMill
upgrade_torch before import. See upgrade.json for the example equality
check. The ONNX example used the standard graph directly. Both imports
produced the same weights, manifest and plan within each row.

| Report | Extra option for both graph_release and verify-decoder-v1 | Selected workspace bytes per session |
| --- | --- | ---: |
| fixed.json | none | 4,136,704 (seed in both searches) |
| feedback.json | --feedback | 2,447,104 |
| external.json | --strategy /path/to/AxonMill/evidence/external-mixed/strategy.py | 1,602,304 |

Run the original optimizer with verify-decoder-v1, the report path and
the indicated option. All three runs returned 198, 1, 520, 9531 for cold,
repeat and resumed calls. Workspace is a plan estimate. This panel does
not measure peer latency, quality or process peak memory.
