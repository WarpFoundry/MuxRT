# 预填充切分与首层归一化

2026-12-23，RTX 5060 Ti，CUDA 13，sm_120，cuBLAS。使用 6e373a04 开发宿主和冻结部署，权重摘要与[上次安装包](../window-service/graphs.sha256)相同。以 0fbf4cd1 为起点，在临时包替换 gated-blocks 工作者，启用 --trial-prefill。默认构建路径保持原样。本次没有测整包时延，**未通过发布验收**。

## 切分复现

在独立的 1024 上下文部署上执行 `bash run.sh HOST DEPLOYMENT questions.json`。同一进程复用工作者，每题分别限制每次预填充最多 512 或 16 行，贪心生成一步并返回对数概率。逆序运行后还原顺序，逐字节比较。执行 `bash recheck.sh questions.json` 可离线核对归档。

原实验版按本次获准的行数切换 256 线程和 32 线程归一化，两者 FP32 平方和的累加次序不同。对比 [原输出](original-output.gz)，缩小上限改变 21 个选择和 312 个分数，答对转错 3 道，答错转对 2 道。现在按原窗口决定首层归约方式，只执行获准的行。[正序](final-output.gz)和[逆序](final-reverse.gz)的两种上限均与[上次完整窗口](../window-service/trial/paired/pt2/quality.json)一致。另测 [175 条各 8 步](windows.json) 和 [30 条各 16 步](trace.json)，ID 与分数分别符合切分和历史对照。

新增 CUDA 测试对 509 行不同量级输入覆盖 6 种宽度和 5 种上限。见[实验构建](build.log)、[普通测试](base-check.log)。临时恢复按行数选择时，之前 40 组测试仍通过，[新增测试失败](negative.log)。

## 执行计划筛查

在修复前用 quality.sh 正逆序运行，记录[工作者摘要](workers.sha256)。original 为原实验版。[divide](divide.diff.gz) 改写六处 SiLU 的运算次序，ff 只改前两处，state 只改后四处，fp32 只改最后一处，bf16 只改前五处。[suffix](suffix.diff.gz) 只在完整的 16 行块上启用分块递归，尾部逐行算。split 叠加 suffix 和 divide。original、ff、bf16 均为 108/384，漏 3 道。其余为 106/384，suffix 漏 4 道，其他漏 3 道。未启用这些变体。

AxonMill 本地 0302d25 的 graph_trial 使用 `--screen-only --coverage-tile 16`。以此前 40 份和上次安装包 4 份对照的正确题并集为准，共 109 道。允许每组独立取最少漏题数，忽略性能和资源开销，再加总得到以下乐观下界。长度向上取二次幂，尾长按除以 16 的余数分成 0、1–8、9–15。

|计划集|固定|长度|尾长|长度与尾长|
|---|---:|---:|---:|---:|
|[历史 26 份](archived.json)|3|2|2|1|
|[本次 8 份](fresh.json)|3|2|2|2|
|[合计 34 份](all.json)|3|1|2|1|

14 个组合分组至少仍漏一道。这只排除了所测计划和分组方式。运行时不使用题目标签。修复后完整窗口仍为 108/384，对照当轮 106/384，漏当轮 7677、11275 和历史 7324。
