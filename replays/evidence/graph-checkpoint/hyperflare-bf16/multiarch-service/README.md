# 默认多架构 CUDA 包验收

2026-12-23。MuxRT 基于 ee5ee8b2 加本次工作者改动，AxonMill 本地 d5b459f。RTX 5060 Ti，Qwen3.5-0.8B。沿用[独立 Hyperflare 0.7.8 贪心配置](../greedy/)，同权重、分词器、BF16 激活与 KV、FP32 递归状态，单请求并发，1024 上下文。双方无剪枝、投机或前缀复用。对照还返回文本。**逐题保留失败，未发布。**

## 构建与测量

本机使用 nvcc 13.0.88 和 cuBLAS 13 头文件构建 0.1.0-dev，未运行 GitHub 容器。取消 MUXRT_HYBRID_ARCH，分别执行 .github/scripts 下的 package-release.sh 和 package-graph-builder.sh，均传入版本与 --decoder-only。默认编入 compute_80 PTX 和 sm_120 设备代码。使用 MUXRT_REQUIRE_ALIGNED_PREFILL=1 执行 smoke-decoder.sh，检查两个入口的工作者和分块扫描符号。去除符号并重算摘要的测试包被拒绝。符号检查只验证打包，设备选择另由工作者负责。[设备测试](tests.log)依次为显式 sm_120 的常规和实验版。

AxonMill 重新生成的[双入口制品](graphs.sha256)与[上轮](../cross-order/)相同。[独立回放](standalone.json)使用 Torch 2.14、无 Transformers，复现 384 个源图选择。回放复用旧分数，独立于本轮在线验收。

按 [check-bundle.sh](../../../../benchmarks/decoder_panel/check-bundle.sh) 的 --checkpoint 和 --topology 模式执行，追加上轮两次采集，共 58 份历史。用 bash recheck.sh QUESTIONS_JSON 复算。下表为两入口各两轮的[服务中位数范围](bundle/paired/report.json)，设备列为两入口的预填充测量，单位毫秒。

|输入长度|MuxRT 首 ID|对照首 ID|MuxRT 后 15 步|对照后 15 步|MuxRT 设备预填充|
|---:|---:|---:|---:|---:|---:|
|16|5.14–5.50|9.59–10.04|60.84–60.98|62.40–62.48|4.52–4.53|
|128|6.37–6.55|9.90–10.34|61.05–61.15|62.60–62.69|5.722–5.725|
|512|16.25–16.44|16.83–17.23|61.80–61.93|62.61–62.77|15.33–15.35|

24 项时延均通过。两入口每 10 毫秒采样的工作者峰值为 1648 MiB，对照 1658 MiB，不能排除间隔内的更高值。

两入口答对 108/384，对照 106/384。源图答对的 103 题全部保留。对照的 4896 分数有变化，两次选择一致。当轮漏 7730、11275，历史另漏 7127。合并[60 份采集](profile.json)，对照每次都答对的 102 题全部保留，另 7 题保留 4 题。见[完整判定](bundle/verdict.json)。

## 状态与回退

原始权重直接导入，正逆序各 864 个位置的 ID 和分数均与两图一致。300 轮生命周期、175 次窗口、1152 次题集切分与 16 次双会话检查通过。[冻结拓扑](bundle/topology/)匹配 88/88 个位置。对同一安装目录再执行 verify-topology.sh，[额外 44 条输入](holdout/comparison.json)与上一版本相同，固定前缀复算仍有 4/352 处与源图不同，连续生成前缀匹配 342/352。两入口无状态差异，不能宣称数值等价。

使用相同安装包，清除 LD_LIBRARY_PATH、CUDA_HOME、MUXRT_CUBLAS_ROOT，将 XDG_DATA_HOME 指向空目录。对 PT2 执行 [check.sh](../../../../../extensions/hybrid-cuda/check.sh)，动态加载器日志记录 6 次查找 libcublas.so.13，未见初始化。[续写与切分](fallback.log)和重新导入后运行的[双槽请求](fallback.json)通过。未在其他物理 GPU 上复测。日志首行省略临时目录。

另从 runtime 压缩包独立解压，未安装 builder，沿用无 cuBLAS 的配置。将 PATH 限制在安装目录的 bin，按包内 README 的顺序两次交替运行两个本地检查点的 chat 示例。两次英文回答都包含 Paris，中文回答都包含北京，同一命令两次标准输出逐字节相同。这是命令行可用性检查，不计入 384 题评分。
