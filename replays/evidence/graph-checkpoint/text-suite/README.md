# 自回归预览包的双引擎验收

使用 MuxRT 459afe11 的验收工具、2b25b545 预览包、AxonMill 0c9b0e9 的构建记录和 aa1ec9a 的独立分析。直接恢复[文本检查选出的整图计划](../text-checks/)，未重新搜索。单卡 RTX 5060 Ti，BF16，单请求，贪心解码，容量 640，无剪枝或投机解码。每个检查点对照同一套 384 题。ONNX 和 Torch Export 分别检查两个顺序，性能测量使用 ONNX。

三项数值依次对应输入长度 16、128 和 512，分别以对照耗时除以 MuxRT 耗时。通过还要求两个执行顺序分别达标。

| 检查点 | 引擎 | 首 token | 后续 15 步 | 答对数 MuxRT / 对照 | 对照答对而 MuxRT 答错 | 峰值 MiB MuxRT / 对照 |
|---|---|---|---|---|---:|---|
| SmolLM2 | vLLM 0.35.0 | 2.387 / 2.207 / 0.930 | 1.082 / 1.060 / 0.997 | 44 / 43 | 0 | 546 / 634 |
| SmolLM2 | SGLang 1.0.0 | 2.354 / 2.023 / 1.098 | 0.956 / 0.995 / 0.926 | 44 / 44 | 1 | 546 / 1218 |
| Qwen3 | vLLM 0.35.0 | 1.744 / 1.130 / 0.963 | 0.972 / 0.966 / 0.941 | 86 / 87 | 2 | 1474 / 1762 |
| Qwen3 | SGLang 1.0.0 | 1.432 / 0.993 / 0.890 | 0.921 / 0.944 / 0.896 | 86 / 87 | 1 | 1474 / 2358 |

首 token 通过 8/12，后续 15 步通过 2/12，峰值显存通过 4/4。与[前次验收](../restored-suite/)相比，两个入口和两个对照的全部逐题答案均未变化。Qwen3 的 128 输入首 token 新增一项未通过，峰值高 20 MiB。单次测量无法归因到具体代码改动。

[方案分析](coverage.json)用外部最差顺序和汇总结果估算各长度所需的加速比，再与离线同入口、同面板、同顺序的成对中位数比较。28 和 16 个方案中分别有 20 和 12 个满足内部筛选约束。没有一个方案在所有条件下稳定达到估算目标。512 输入的解码分别需要约 1.081 和 1.120 倍加速。即使包含不合格方案和单组最有利测量，内部观察值也仅为 1.004 和 1.003 倍。两套输入不同，估算用于研发取舍，不能作为发布证据。

## 复算

在 MuxRT 根目录使用 AxonMill aa1ec9a 的 decoder-only 工具。预期退出码为 1，表示未通过正式验收。

```sh
D=replays/evidence/graph-checkpoint/text-suite
rc=0
"$VERIFIER" check-decoder-suite-v1 --plan-coverage \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen" \
  > replay.json || rc=$?
test "$rc" = 1
jq -e --slurpfile suite "$D/suite.json" --slurpfile coverage "$D/coverage.json" \
  'del(.plan_coverage) == $suite[0] and .plan_coverage == $coverage[0]' replay.json
```

重新实测时使用[相同流程](../restored-suite/README.md)，将 --trials 设为 replays/evidence/graph-checkpoint/text-checks，宿主和优化器均取自预览包 2b25b545。
