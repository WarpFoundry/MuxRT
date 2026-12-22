# 预填充调度的整包复测

2026-12-22 至 23 日，MuxRT fa47f9ec，AxonMill 本地 ef1c8a9，RTX 5060 Ti。**两套安装包都未通过发布验收。** 运行 `bash recheck.sh questions.json` 从原始记录复算时延、答题和历史正确题。成功表示复现了失败判定。

## 同机对照

从独立源码构建 Linux x86_64 文本包和构建器，版本 0.1.0-dev，Rust 1.88、CUDA 13、sm_120、cuBLAS。standard 为原始包。trial 替换 hybrid 与 gated-blocks 两个工作者，使用 build.sh --trial-prefill，另附 TRIAL.txt。两套包的宿主、构建器与基准客户端相同。两个独立的本地 Hyperflare 0.7.8 贪心进程先后启动，均恢复四项调度代价。单请求、同一 Qwen3.5-0.8B，BF16 权重、激活与 KV，FP32 递归状态，无投机、剪枝、前缀复用。

重新导出[两份图](graphs.sha256)，分别构建并安装。[权重审计](trial/paired/weights.json)匹配 1,504,791,232 字节。运行 check-bundle.sh，传入此前 history/history.sha256 的 36 份记录和 history、attention-slices 的两对逐题文件。每个图入口两轮，每档先预热两条再测八条，每次生成 16 个 ID。以下时延为四轮服务中位数范围，单位毫秒。

|实验包输入|首 ID|Hyperflare 首 ID|后 15 步|Hyperflare 后 15 步|
|---|---:|---:|---:|---:|
|16|5.21–5.43|9.64–9.89|60.88–60.94|62.42–62.54|
|128|6.41–6.78|9.95–10.19|61.04–61.10|62.48–62.68|
|512|16.14–16.76|16.68–16.89|61.80–61.85|62.72–62.82|

[实验包](trial/verdict.json) 24 项同轮时延通过，512 首 ID 最小余量约 0.13 毫秒。设备预填充见[联合报告](trial/paired/report.json)，512 为 15.37–15.40 毫秒。按 10 毫秒间隔采样，工作者与对照分别为 1680、1658 MiB，可能漏掉瞬时峰值。实验包答对 108/384，对照 106/384，漏当轮 2 题、历史并集 3 题。

[默认包](standard/verdict.json) 四轮 512 首 ID 均慢于对照，分别为 18.76–18.89 和 16.86–17.48 毫秒。其余服务时延通过。答对 105/384，漏当轮 3 题、历史并集 5 题。两套包均保留源图全部 103 道正确题，两个入口的对照分数在各自进程内相同。

## 限制窗口的独立测量

只使用实验包，运行 b980ac38 的 loopback.go，self timing 两个进程轮换先后，第二个进程依次使用 256、127、127、256 的上限。相同输入、配置和打分，比较 [完整记录](summary.json) 中的首 ID 耗时。以下均为 512 个输入 token。此处没有外部引擎参与。

|方案|未限制|上限 256|上限 127|
|---|---:|---:|---:|
|windows 原实验包|16.14–16.70|17.11–17.19|23.71–23.79|
|replay 分段图实验|16.03–16.36|16.79–16.91|23.69–23.89|

第二组只对同一源码应用 [replay.diff](replay.diff) 后重建实验工作者。按会话、起点、行数、原始窗口、是否输出和评分缓存预填充图，仍只保留四张图。对每个输入逐步比较八轮、两侧的选择和分数，全部一致。175 次额外窗口生成无分歧。127 档未观察到稳定的收益，未合入执行器。

## 原始分片权重与图制品

对两个包运行 [check-direct.sh](../../../../benchmarks/decoder_panel/check-direct.sh)，分别使用解包后的宿主、原始模型、samples.json、questions.json、对应的 paired 目录。只在导入和生成期间把 PATH 限制为运行包的 bin 目录。复核配置、分词器和分片权重，按 1024 上下文直接导入。组合 30 个 16 步生成和 384 个 1 步问题，正逆序各运行一次。[默认](standard/direct.json)和[实验](trial/direct.json)每包 1728 个位置的 ID 与对数概率均与各自两种图制品一致。复核脚本用每份图记录重建直接运行的回复摘要。直接运行默认包文档中的两个 chat 示例，英文输出含 Paris，中文输出为“中国的首都是北京。”。16 个生成 token 会截断英文的后续说明。

两套包均完成续写、图回放和 300 轮双模型生命周期测试，第二个模型为 Qwen3-0.6B。默认包与实验包分别用时 38.95 和 39.46 秒。两者工作者的采样值均保持在各自的 1678 和 2318 MiB。未发布安装包。

## 正确题波动复核

在上一级目录执行以下命令，QUESTIONS 指向冻结题集。预期退出 1，结果见 [profile.json](profile.json)。44 份记录包含重复测量，不能视为独立抽样。两种对照正确题集合分别出现 28 和 16 次，均无法覆盖并集。实验包漏题均属于对照有时答错的 7 题。按原标准仍不合格。

```bash
mapfile -t history < <(awk '{print $2}' window-service/trial/history.sha256)
../../../benchmarks/decoder_panel/profile-quality.sh "$QUESTIONS" graphs/reloaded.json \
  window-service/trial/paired/pt2/quality.json "${history[@]}" \
  window-service/standard/paired/{pt2,onnx}/quality.json window-service/trial/paired/onnx/quality.json
```

## 首层归一化修复后复测

2026-12-23，[fixed](fixed/verdict.json) 从 bf980ef3 的干净源文件构建，沿用上面的实验包和对照设置。AxonMill 本地 0302d25 重新导出、独立编译两种图。[导出文件](fixed/graphs.sha256) 中 PT2 容器摘要与前次不同，两个入口生成的配置、分词器和权重均与前次相同。25 个对照分片共匹配 1,504,791,232 字节。对照可执行文件与 trial 相同。历史输入扩至 44 份，包含上次两个包的四份逐题报告。

[四轮配对结果](fixed/paired/report.json) 的 24 项时延均通过，以下为每轮中位数的范围，单位毫秒。先完成所有服务计时，再单独采集显存。10 毫秒间隔下，两个入口的工作者与对照峰值样本均分别为 1680 和 1658 MiB。

|输入|首 ID|对照首 ID|后 15 步|对照后 15 步|设备预填充|
|---|---:|---:|---:|---:|---:|
|16|5.10–5.27|9.71–9.87|60.88–60.94|62.43–62.49|4.53|
|128|6.29–6.49|9.95–10.13|61.08–61.11|62.52–62.60|5.72–5.73|
|512|16.15–16.32|16.78–16.98|61.82–61.88|62.75–62.77|15.37–15.41|

两种入口的本地选择和对数概率均一致。对照第 4896 题分数变化。保留源图全部 103 道正确题，答对 108/384，对照 106/384。漏当轮两题和仅历史正确的一题，**未通过发布验收**。

[原始分片](fixed/direct.json) 与两种图入口正逆序共 1728 个位置的选择、分数均一致。回复摘要和 trial 一致。[300 轮双模型](fixed/lifecycle.json) 用时 39.23 秒，两个进程的 78 次采样各自稳定在 1678 和 2318 MiB。续写和双槽图回放通过。
在同一 PT2 部署上运行 [run.sh](../window-rounding/run.sh)，384 题正逆序在 512 和 16 两种上限间[无分歧](fixed/splits.txt)。

## CUDA 工作者重复构建

同一 CUDA 13 工具链在两个独立的源码及临时目录下构建。基于 bf980ef3，只有两个 build.sh 增加编译种子和清除调试信息的步骤。使用上面的 cuBLAS 配置，设置 MUXRT_HYBRID_ARCH=sm_120，在每个目录执行以下命令。

```sh
extensions/hybrid-cuda/build.sh trial --trial-prefill
extensions/dense-cuda/build.sh trial
extensions/hybrid-cuda/build.sh default
sha256sum trial/gated-blocks/worker trial/plain/worker default/hybrid/worker
```

[首次](rebuild/first.sha256)和[再次](rebuild/second.sha256)的三个文件逐字节相同。实验版替换工作者后复测[原始分片](rebuild/direct.json)，1728 个位置的回复摘要与 fixed 相同。未用这组新二进制复测整包性能。此检查只覆盖上述工作者和工具链，未验证跨工具链或完整归档可重复构建。
