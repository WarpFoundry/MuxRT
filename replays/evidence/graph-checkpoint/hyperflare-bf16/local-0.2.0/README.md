# 本地正式版本验收记录

2026-12-23，Linux x86_64，RTX 5060 Ti。只准备本地文件，未发布版本。MuxRT 0.2.0 采用 cb76111f 的 decoder-only 默认多架构包。AxonMill 0.1.0 使用 b08862a 的安装包导出，585b6e9 补齐策略配置、测试夹具和无设备测试。两个 wheel 中编译器、构建工具和运行时目录相同。

## 跨项目回归

在仓库外使用 AxonMill 的 hybrid-bundle，容量 1024，独立核对 PT2 与 ONNX 计划和权重字节。用安装后的 MuxRT 配合 decoder_panel/trace.sh 和 quality.sh --scores 运行。两模型均为 BF16 纯文本，递归矩阵使用 FP32。

| 模型 | 相对历史生成 ID | MMLU-Pro 子集 | 正逆序与历史选择及分数 |
|---|---:|---:|---|
| Qwen3.5-0.8B | 480/480 | 108/384 | 一致 |
| Qwen3.5-4B | 480/480 | 185/384 | 一致 |

生成对照分别采用 hyperflare-bf16/multiarch-service/bundle/paired/pt2/first.json 的本地输出及 grouped-recurrence/trace.json。两份质量报告逐字节匹配 grouped-recurrence 下的 small.json 和 quality.json。4B 未做 Hyperflare 对照。0.8B 另用 hybrid-export 和 hybrid-plan 分别编译两份制品。见 graphs.sha256 与 report-08.json、report-4.json。图文件本身的摘要允许随导出元数据变化。

## 同机服务对照未通过

仅 Qwen3.5-0.8B。使用 decoder_panel/check-bundle.sh 的正式安装路径和冻结拓扑，对照为本机修改过 KV 精度及贪心配置的 [Hyperflare 0.7.8](../greedy/)，独立运行。模型参数匹配 1504791232 字节，BF16 KV，FP32 递归矩阵，上限 1024，单并发，无剪枝、投机和跨请求前缀复用。按相同客户端、交替请求计时。每个入口独立两轮，每档八条正式请求。表中为四个中位数的范围，单位毫秒。

| 输入 | MuxRT 首 ID | 对照首 ID | MuxRT 后 15 步 | 对照后 15 步 |
|---:|---:|---:|---:|---:|
|16|5.16–5.25|9.63–9.88|60.92–60.96|62.48–62.55|
|128|6.35–6.59|9.98–10.23|61.08–61.12|62.51–62.61|
|512|16.04–16.34|16.77–17.01|61.83–61.87|62.65–62.75|

两入口合计 24 项时延通过。每 10 毫秒采样工作者显存峰值分别为 1648 与 1658 MiB，未测量采样间隔内的瞬时峰值。另见 [设备时间与逐轮结果](bundle/paired/report.json)。

本次两组均为 108/384 对 106/384，丢失 7730、11275。源图答对的 103 题全部保留。独立运行 profile-quality.sh 合并 60 份历史和 2 份新记录，对照始终答对 102 题，另有 7 题波动。MuxRT 保留 102 道稳定题及 4 道波动题，历史并集另漏 7127。没有以总分抵消逐题损失。[历史分布](profile.json)仅作解释，按[正式结论](bundle/verdict.json)仍未通过。

## 状态与安装

cargo test --workspace --locked 通过 464 项。两个归档分别校验 SHA-256。冻结拓扑在 SDK 与服务上匹配全部 88 个位置。原始模型直接导入后，正逆序各 864 个位置的 ID 和分数匹配两入口。175 个窗口、1152 次题集窗口与 16 次交错请求检查均通过。两个模型取消、恢复及隔离测试完成 300 轮，各工作者 79 次采样分别维持 1678、2318 MiB。resume.log 已去除临时目录行。

再单独解压 runtime，不安装 builder，清除 LD_LIBRARY_PATH、CUDA_HOME 和 MUXRT_CUBLAS_ROOT，PATH 仅包含运行时 bin。对原始 SafeTensors 模型执行 chat，输入 What is the capital of France?，输出上限 16。六次均返回成功且包含 Paris。只验证启动和文本生成，不据此认定与对照等价。

| 原始模型 | 可直接加载 | 同时验证 AxonMill 制品 |
|---|---|---|
| Qwen3.5-0.8B | 是 | 是 |
| Qwen3.5-4B | 是 | 是 |
| Qwen3-0.6B | 是 | 未验证 |
| Qwen3-4B | 是 | 未验证 |
| SmolLM2-135M-Instruct | 是 | 未验证 |
| SmolLM2-1.7B-Instruct | 是 | 未验证 |

## 离线复核

在本目录执行 `bash recheck.sh /path/to/questions.json /path/to/dist/0.2.0`。需要原始 384 题面板及两个安装包。脚本从配对记录重算时延、精度和历史保留，核对双图、安装清单、跨模型回归与安装包摘要。本次归档的预期结果为输出 `passed=false` 并退出 3，表示成功复现发布拒绝。该命令不启动 GPU 服务。
