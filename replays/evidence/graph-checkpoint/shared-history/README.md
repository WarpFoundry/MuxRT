# 多个注意力层读取同一份历史

2026-12-22，RTX 5060 Ti。使用[固定测试定义](../../../../builders/graph/check_shared_history.py)和随机种子 13。开发图 SharedHistory 先计算注意力，再把残差结果投影成下一层查询，两次读取共享 K 和 V。最初 MuxRT 拒绝共享转置，AxonMill 也要求每个头转置只有一个使用者。修正后固定 MuxRT 629372e0 与 AxonMill 2be7efa 的前端和规划器，再构造 ForkJoin。两条并行分支只共享 K，各自持有不同的 V，合流后的第三次查询复用首条分支的 K 和 V。没有为第二张图改写前端、计划或原生代码。

[机器记录](result.json)包含两种来源各自的图、权重和计划摘要，完整生成 ID、首次分歧分数、并发解码宽度及会话归属。每份 Torch Export 由 AxonMill standard_onnx 另存为标准 ONNX，权重使用外部文件。MuxRT 分别读取两份输入并写出逻辑图与设备能力。AxonMill 对每个入口独立导出计划，MuxRT 使用同一份 2b25b545 预览宿主和 CUDA 执行器验证部署。此实验只覆盖导出的 ONNX，未单独手写 ONNX。

| 拓扑 | 节点数 | 历史生产者 | 原生增量与全量最大分差 | PyTorch 贪心序列 |
|---|---:|---|---:|---|
| SharedHistory | 9 | n1、n2 | 0 | 两组均相同 |
| ForkJoin | 11 | n1、n2、n3 | 0 | 长度 3 的提示词产生差异 |

每个入口使用长度 3 和 33 的提示词，分别生成 33 和 8 个 token。用原生生成序列补齐到固定容量，因果全量前向只比较有效位置。每个位置再用同一段历史做 PyTorch BF16 前向。另行保留自由生成序列。直接流与共享服务逐项比较输出分数，检查跨页续写和非法输入。三会话、两路合批的部署还会取消会话 1、以会话 3 复用名额，并发恢复另外两个会话，最后确认全部释放。

ForkJoin 在提示词 3、6、9 后共同生成 43，随后原生 token 2 和 3 的分数都是 0.921875。PyTorch 这两项分别为 0.91796875 和 0.921875。两个入口都在该位置产生同一差异。固定原生历史逐步对照时仅该位置首选不同。全量与增量一致不能证明与上游完全一致，差异来源仍需逐节点对照。当前不通过严格 token 一致性检查，不据此判断真实检查点的准确率或性能。

在能导入 torch、onnx 的环境中运行，HOST 和 WORKER 指向预览包中的 bin/muxrt 和 libexec/muxrt-graph/worker，TOOLS 指向 AxonMill 的 axonmill/compilers。命令先输出 JSON，再以非零状态报告严格一致性失败。临时模型与权重由测试自动清理。

```sh
python3 -B -m builders.graph.check_shared_history "$HOST" "$WORKER" "$TOOLS" > result.json
```
