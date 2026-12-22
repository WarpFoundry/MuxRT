# 相同前缀的增量解码与完整重算

2026-12-23，RTX 5060 Ti，MuxRT 07142db8，AxonMill 本地 d5b459f。复用[相邻调用](../cross-order/)的独立部署、原生宿主、384 题和数值配置，使用 [check-continuation.sh](../../../../benchmarks/decoder_panel/check-continuation.sh)。先完整生成两步，再把第一步的实际选择追加到输入，在新进程从头计算下一步。用 bash recheck.sh 离线复核。

PT2 和 ONNX 的逐项结果相同。两步请求的首 ID 和分数逐条复现上轮安装包。第二步所有 384 个 ID 都与新进程重算一致，108 个对数概率改变，绝对差最大约 0.00596。原始长度为 16 的整数倍或再加一行达到该边界的 56 个输入全部出现分数变化。保持相同逻辑窗口并改变调度上限的检查另见[安装验收](../aligned-service/)。

另在相同源码副本应用 window.diff.gz，以 sm_120 和 cuBLAS 构建，替换解包目录中的 gated-blocks 工作者并重新导入 PT2。stable 只在输入窗口填满部署的块容量时启用分块递归和批量注意力。第二步仍有 384 个 ID 匹配，分数变化降到 37 个，但绝对差最大增至约 0.01092。

执行 quality.sh --scores、trace.sh、device.sh 和 AxonMill graph_trial --preserve-local，以上轮安装包的 PT2、ONNX 及其 56 份历史为对照。[筛查](stable-screen.json)保留原版 108 道正确题，仍漏三道历史题。128 行设备预填充从 5.72 升至 6.65 毫秒，512 行约 15.35 毫秒。没有复测服务时延。第二步分数差异不能解释仅计第一步选择的答题损失，未采用这次策略变更。
