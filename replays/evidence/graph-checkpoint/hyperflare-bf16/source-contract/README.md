# 冻结图的数值复现

2026-12-23，RTX 5060 Ti。MuxRT 072a2345，AxonMill 本地 4709834 和 52ea91b。保留原始测试期望。本轮没有重新测服务性能，未通过发布验收。

## 源图重放

用 AxonMill hybrid_export 转换本地 Qwen3.5-0.8B，再分别用 hybrid_plan 编译 PT2 和 ONNX。[制品摘要](graphs.sha256)与[容量复测](../window-service/capacity/graphs.sha256)的两个检查点一致。编译器现在检查每个权重角色对应的精度、秩和几何约束。离线算子取 Torch 参考函数，避免由已安装的加速包隐式切换执行路径。两个环境都对这同一份 PT2 执行 graph_trial，传入 --verify-source、原始 384 题和 [冻结答案](../graphs/reloaded.json)，对照用 capacity/bound/paired/pt2，--repeat-peer 用同轮 ONNX，--history 传入该轮全部 50 份历史。实际版本和文件摘要见各报告的 source_replay。

- [Torch 2.14.0+cu130、Transformers 5.25.1](verified.json) 重现 384/384 个源图选择。源图本身答对 103/384。
- [Torch 2.8.0+cu128、Transformers 5.5.4](mismatch.json) 有 24 个选择不同。两个环境均允许 BF16 矩阵乘使用低精度归约，这项许可不能保证算法相同。旧版本的递归参考在归一化后转 FP32，新版本先转 FP32。环境还涉及其他差异，不能把全部变化归因到这一步。

## 另一种图拓扑

用 tests/check_frozen_decoder.py 在上述两个环境生成独立的非周期合成图。旧环境的[输入清单](old-env/inputs.sha256)仅参考答案不同，新环境的[输入清单](frozen/inputs.sha256)和前四名分数均逐字节复现[冻结记录](../../frozen-decoder/)。以 --expected-inputs 传入原始清单，旧环境在启动前被拒绝。新环境下以 072a2345 的 SDK 和宿主、sm_120、cuBLAS、--trial-prefill 工作者执行 verify-topology.sh。两入口的 SDK 与服务输出及分数相同，逐步解码和固定前缀重算[均匹配 88/88 个 ID](frozen/comparison.json)。该项不证明与源图分数逐位相同。安装目录沿用 6e373a04 文本包并替换宿主、示例与 gated-blocks 工作者，未作正式安装包验收。

## 候选筛查

真实题集使用 6e373a04 开发宿主和与容量复测相同的图制品。base 工作者摘要与容量复测相同，复用其正逆序质量记录。boundaries 在干净代码应用 [实验补丁](experiment.diff) 模拟先在 BF16 完成归一化的边界，重跑 quality.sh --scores。两者均用 --trial-prefill，另用 trace.sh 和 device.sh 采集无标签生成及设备时间。两个环境的 hybrid_replay 分别使用默认完整归约和新环境的 --allow-bf16-reduction。check-operands.sh 的插桩构建也带 --trial-prefill，重复采集的中间数据摘要相同。原始张量已清理。

|方案|题集正确|历史漏题|首 ID 匹配|共同前缀|冻结拓扑完整前缀匹配|
|---|---:|---:|---:|---:|---:|
|base|108|3|30/30|413/480|88/88|
|boundaries|108|2|29/30|405/480|86/88|

实验通过 175 条窗口、16 条交错、1152 次题集分块请求，但在可复现环境的四档输入中均增加了 delta_filter 处不同元素的数量。另在默认递归上套用同一补丁，答对 102 题漏 7 题。两者均不启用。运行 bash recheck.sh 可核对冻结输入、逐位置 ID、中间张量摘要和两份离线报告。
