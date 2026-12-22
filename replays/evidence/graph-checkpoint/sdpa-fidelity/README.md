# SDPA 双入口数值边界

2026-12-22，RTX 5060 Ti，BF16，容量 640。沿用[外部验收](../sdpa-suite/)的题目及增量答案。重新导出两个检查点，四份源图摘要与验收记录完全匹配。AxonMill 10e74ee 的 decoder_drift 以导出图的注意力模式加载本地模型。本次采集使用 SDPA，提交前将识别逻辑收紧为逻辑图匹配，另用原始两份 PT2 确认识别结果。旧版固定 eager 的控制不能隔离 SDPA 图导出差异。

独立重编 MuxRT b30b8cb6。宿主摘要与历史验收不同，CUDA 执行器摘要一致。完整前向按新宿主的独立对照记录，未作为原宿主的 forward-trace 输入。对 ONNX 和 Torch Export 各自执行原生全图，无增量计划，两个入口最后有效位置前八名的 ID 和分数完全相同。下表是各阶段相邻首选 ID 差异数，每行 384 题。

| 检查点 | 原长到补零 | 补零到 PT2 | PT2 到原生全图 | 原生全图到已录增量 |
|---|---:|---:|---:|---:|
| SmolLM2 | 1 | 0 | 9 | 0 |
| Qwen3 | 0 | 0 | 19 | 0 |

补零到 PT2 的全词表分数在 Qwen3 第 138 行仍有差异，首选 ID 不变。四个对照答对而 MuxRT 答错的样本都在 PT2 到原生全图之间首次改变首选 ID。没有证据将这些差异归因于 KV 复用。此比较不能区分图导入、计算布局与设备算术的影响，未改变发布判定。

运行 `python3 -B replays/evidence/graph-checkpoint/sdpa-fidelity/verify.py` 核对报告并复算。重新采集沿用[题目转换与导出控制](../first-divergence/)和[完整前向](../native-forward/)的命令，使用 export_decoder 的 --attention sdpa、--capacity 640。用 check_weights 对未规划的两份基础包执行 --peer 检查，使用该次权重审计生成原生完整前向报告。两套报告分开保存。
