# 分块与尾段的执行计划

2026-12-22，MuxRT 505a6804，AxonMill 4484f21。五个计划均未通过逐题保留。使用 6e373a04 的开发宿主和构建器，仅在临时目录替换 gated-blocks/worker。此旧包仍显示媒体帮助，不满足当前纯文本包检查，只用于诊断。沿用[整包验收](../bundle-check/)的 RTX 5060 Ti、Qwen3.5-0.8B、BF16 权重、激活与 KV、FP32 状态及已冻结的贪心对照。[摘要](sha256.txt)记录使用的二进制和输入。

在干净源码上使用 MUXRT_HYBRID_ARCH=sm_120 和带 cuBLAS 的 hybrid-cuda/build.sh --trial-prefill 构建。control 不加补丁，其余各自独立应用同名 diff。batch 放宽批量注意力对长度和对齐的限制。bulk 让多行投影和成对前馈投影处理不完整分块。unified 合并两项。split 在同一流上先提交完整分块的全部层，再从其状态执行尾段，只有最后一段返回选择。

每版运行 [trace.sh](../../../../benchmarks/decoder_panel/trace.sh)、[quality.sh](../../../../benchmarks/decoder_panel/quality.sh) 和 [device.sh](../../../../benchmarks/decoder_panel/device.sh)。control 的生成记录及正逆序答题与[上一轮](../rotary/graph/)逐字节相同。以 bundle-check/standard/paired/pt2 为对照目录，使用 graphs/reloaded.json 和相同题集运行 AxonMill graph_trial，按下表顺序传入目录，附加 --interaction control batch bulk unified。见[报告](trials.json)。计时面板均为整块长度，设备时间不能反映非整块路径的性能。本轮没有测服务延迟。

|方案|连续匹配位置 / 480|答对 / 384|漏掉源模型或对照正确题 / 106|
|---|---:|---:|---:|
|control|427|108|1|
|batch|428|104|2|
|bulk|427|107|2|
|unified|428|104|4|
|split|427|106|3|

相对 control，两项单独变更分别改变 17、13 个选择。合并后改变 16 个，其中 6 个在两项单独变更时均未改变，另有 12 个在合并后恢复原选择。合并版和分段版都丢失了源模型正确题。下一步需在完整计划上验证算术约定，不能从单项结果推断组合可用。
