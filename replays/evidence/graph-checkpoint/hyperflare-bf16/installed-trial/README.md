# 从安装包到原始权重的联合检查

2026-12-23，RTX 5060 Ti，MuxRT 2bd78916，AxonMill 本地 52ea91b，Qwen3.5-0.8B。沿用[容量对照](../window-service/capacity/)的 BF16 权重、激活和 KV、FP32 递归状态及 Hyperflare 0.7.8 本机贪心配置，单请求、1024 上下文、关闭投机与前缀缓存。试验包未通过发布验收。

## 安装及复测

用干净源码与本轮构建脚本执行 [SM120 试验打包流程](../../../../benchmarks/decoder_panel/README.md#test-installed-decoder-archives)，版本 0.1.0-dev。[构建日志](build.log)覆盖分块、容量和状态检查。试验包与旧版常规包互换文件名并重新计算校验和，两个方向都被安装检查拒绝。整包实测使用独立的试验包和标准构建器，没有解包替换可执行文件。

AxonMill hybrid_export 和 hybrid_plan 输出的[摘要](graphs.sha256)中 PT2 文件与上次不同，ONNX 及两个编译结果均与上次相同。本次重新导出复现全部九个摘要。独立拓扑使用与[冻结实验](../source-contract/)相同的离线数值环境。运行 check-bundle.sh 时传入 --trial-checkpoint 和 --topology，先检查独立拓扑的输入、SDK、服务及整前缀重算，再运行双入口服务检查。对照保留上一轮所有历史和两份新增记录。用 bash recheck.sh QUESTIONS_JSON 离线核对。

|输入|MuxRT 首 ID 毫秒|对照首 ID 毫秒|MuxRT 后 15 步毫秒|对照后 15 步毫秒|
|---:|---:|---:|---:|---:|
|16|5.09–5.24|9.78–9.83|60.89–60.95|62.49–62.56|
|128|6.38–6.56|9.95–10.27|61.01–61.12|62.54–62.64|
|512|16.17–16.33|16.76–17.42|61.83–61.90|62.64–62.72|

[四轮中位数范围](bundle/paired/report.json)的 24 项比较通过。10 毫秒间隔的显存采样最高为 1648 和 1658 MiB，不能排除采样间峰值。两入口均为 108/384，对照 106/384，原模型 103 道正确题全部保留。漏当轮对照 7677、11275，加上历史 7324 共漏 3 道。两次对照在 4896 有分数变化。见[判定](bundle/verdict.json)及[独立拓扑](bundle/topology/comparison.json)。

原始权重直接导入的正逆序共 1728 个位置与两条图路径相同，175 个窗口、1152 次题集切分、16 次交错请求均通过。双模型生命周期完成 300 轮。独立拓扑所有 88 个位置匹配。resume.log 省略了临时目录前缀。

## 执行计划筛查

用相同编译结果和 6e373a04 开发宿主分别运行 quality.sh --scores、trace.sh、device.sh。两版都使用 sm_120、cuBLAS 和 --trial-prefill。ordered 在 trials/shape.hpp 的 padded_rows 入口直接返回零，禁用分块递归和依赖它的调度对齐。matrix 在干净代码应用 [matrix.diff](matrix.diff)，使满足分块条件的预填充窗口中的投影尾行使用矩阵归约，保留词表投影。只用于实验。

以本轮 PT2 服务记录为基准、ONNX 为重复对照，带入全部 52 份历史和 --verify-source 运行 AxonMill graph_trial。[复核](verified.json)中本轮 PT2 重现源图全部 384 个选择。ordered 首 ID 匹配 29/30，连续匹配 419/480，答对 106，漏 4 题。matrix 首 ID 匹配 30/30，连续匹配 413/480，答对 107，漏 4 题。两版均未进入服务测试。
