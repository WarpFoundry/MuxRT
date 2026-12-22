# 旋转位置编码与尾段更新

2026-12-22，RTX 5060 Ti。MuxRT 34558ede，AxonMill b2b1a77。仍未通过逐题保留，默认计算保持原样。沿用[分层归约](../score-reduction/)的 Qwen3.5-0.8B BF16 权重、激活和 KV、FP32 递归状态、独立 Hyperflare 贪心记录和 PT2 图制品。

## 图和原生执行的运算顺序

[CUDA 探针](../../../../../extensions/hybrid-cuda/check-rotary.cu)向实际 rotate 内核输入单位对，分 511 行调用并带上真实偏移。每组 8192 个位置，旋转宽度 32、64、96、128、256，底数 10000 和 10000000。AxonMill 的 rotary_replay 直接调用导出操作使用的 rotary_factors。下表统计 9,437,184 个 BF16 元素的数值差异。

|顺序|不同元素|涉及组数|
|---|---:|---:|
|[负指数](original.json)|32702|10|
|[正指数后取倒数](inverse.json)|6532|2|
|[先乘宽度的倒数，再做正幂并取倒数](graph.json)|0|0|

中间方案只在宽度 96 留有差异。完整图方案只在测试构建启用。参照[构建说明](../../../../../extensions/hybrid-cuda/README.md#experimental-bf16-prefill)生成文件，AxonMill 侧执行 `python -m axonmill.compilers.rotary_replay rotations.bin`。比较文件的[摘要](sha256.txt)包含重新构建的测试工作者及对照代码段。

[重新导出](exports.txt)后 PT2 文件摘要发生变化，重新加载后 384 题首选 ID 与[上轮来源](../graphs/reloaded.json)逐项相同。ONNX 文件及两份导入配置、权重和分词器与[上轮摘要](../score-reduction/exports.txt)一致。

## 单请求回放

在 34558ede 上使用独立试验构建，分别应用 [inverse](inverse.diff)、[graph](graph.diff) 或 [suffix](suffix.diff)。combined 同时应用 graph 和 suffix。suffix 只在完整的 16 行组使用分块递归，尾行从同一 FP32 状态逐步续算。执行 trace.sh、device.sh 和 quality.sh，使用 AxonMill graph_trial 与上一轮服务记录[联合比较](trials.json)。

|方案|自然前缀匹配 / 480|答对 / 384|漏掉源模型或对照正确题|512 设备预填充 ms|
|---|---:|---:|---:|---:|
|tree|441|108|1|15.55|
|inverse|427|108|1|15.57|
|graph|427|108|1|15.54|
|suffix|441|107|2|15.54|
|combined|427|106|3|15.54|

graph 对齐了旋转系数，仍漏 7324。连续匹配比 tree 少 14 个位置。不能据此认定端到端质量提高。suffix 和 combined 均未采用。没有在本轮复测服务时延或显存。

首批运行的编译选项未跨进程传递，实际执行的是默认构建。[两份普通构建记录](standard/)仅用于区分构建，均不参与上表。修正后重新编译并验证分块内核符号。测试脚本现显式传入编译选项并核对二进制文件。重新构建的 graph 工作者的 .text 和 .nv_fatbin 与本轮 graph 回放工作者分别相同。

默认构建与旧主线逐项相同，独立测试构建与 graph 逐项相同，覆盖 480 个生成位置、对数概率和 384 题正逆序答案。双槽、分块及重算检查通过。
