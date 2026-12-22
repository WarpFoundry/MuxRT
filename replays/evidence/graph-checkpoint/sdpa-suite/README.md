# SDPA 导出图的双引擎验收

2026-12-22，RTX 5060 Ti，驱动 595.112.07。复用[两套实测选择](../sdpa-resident/)及对应的原始 b30b8cb6 宿主、AxonMill f6e277b。单卡、单请求、BF16、容量 640、贪心采样，无剪枝、投机和量化。逐题使用 384 题，每个入口以两种顺序检查答案。性能测量用 ONNX 单流包，输入 16、128、512 个 token，分别记录首 ID 和后续 15 步。首 ID 含宿主开销。此项与[双槽位服务](../sdpa-service/)分开测量，不能用来判断组包对速度的影响。

下表为对照耗时除以 MuxRT 耗时，另要求两种测试顺序都通过。最后两列按 MuxRT 与对照顺序排列。

| 模型 | 对照 | 首 ID | 后续 15 步 | 对照答对而本次答错的题号 | 答对数 | 峰值 MiB |
|---|---|---|---|---|---|---|
| SmolLM2 | vLLM 0.35.0 | 2.176 / 1.630 / 0.738 | 0.838 / 0.769 / 0.641 | 无 | 43 / 43 | 546 / 634 |
| SmolLM2 | SGLang 1.0.0 | 2.297 / 1.619 / 0.878 | 0.741 / 0.723 / 0.600 | 8948 | 43 / 44 | 546 / 1218 |
| Qwen3 | vLLM 0.35.0 | 1.569 / 1.035 / 0.849 | 0.949 / 0.915 / 0.850 | 6828 | 87 / 87 | 1474 / 1762 |
| Qwen3 | SGLang 1.0.0 | 1.531 / 1.048 / 0.855 | 0.904 / 0.898 / 0.810 | 7682、8439 | 87 / 87 | 1474 / 2358 |

两种图来源的答案 ID 一致。首 ID 通过 8/12，后续 15 步通过 0/12，显存通过 4/4。四组比较中有三组存在对照答对而 MuxRT 答错的题，拒绝发布。与[先前记录](../text-suite/)相比，两种负载的答对数分别变化 −1 和 +1，均未解决逐题退步。运行时、图语义和候选集均有变化，无法单独归因给导出选项。

[覆盖分析](coverage.json)中，SmolLM2 有 1/16 个候选满足内部筛选，Qwen3 有 12/16 个。两者都没有能稳定覆盖全部目标的方案。512 输入的解码估计分别需要 1.668 和 1.238 倍加速，已有候选中最有利的单组观测也只有 1.391 和 1.002 倍。内外测量输入不同，估算仅用于决定是否继续在原候选间切换。保留默认 eager 捕获。下一步同时检查整图执行成本与数值语义，避免单纯增加路由选项。

## 离线复算

在 MuxRT 根目录使用对应 AxonMill decoder-only 工具。预期退出码为 1。下面的命令同时检查保存的判定和候选覆盖。

```sh
D=replays/evidence/graph-checkpoint/sdpa-suite
rc=0
"$VERIFIER" check-decoder-suite-v1 --plan-coverage \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen" \
  > replay.json || rc=$?
test "$rc" = 1
jq -e --slurpfile suite "$D/suite.json" --slurpfile coverage "$D/coverage.json" \
  'del(.plan_coverage) == $suite[0] and .plan_coverage == $coverage[0]' replay.json
```

重新采集沿用[恢复验收流程](../restored-suite/README.md)，将 --trials 指向 replays/evidence/graph-checkpoint/sdpa-resident，或将 --pairs 指向使用原工具恢复的两个目录的父目录。本次使用 --pairs。SGLang 使用与 vLLM 相同的 Python 解释器，另以 --sglang-path 指定 SGLang 1.0.0 所在的 site-packages。原工具摘要不匹配时需重新构建与选型。
