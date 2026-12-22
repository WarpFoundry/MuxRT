# 固定历史，区分首处分歧和后续传播

2026-12-22，RTX 5060 Ti，沿用[分块布局实验](../tile-records/)的 5b8f5e48 纯文本开发包、PT2 图制品、单请求 BF16 配置和 Hyperflare 贪心记录。只做离线诊断，无新服务时延结论。四版均未通过逐题保留。

|工作者|自然生成前缀匹配 / 480|固定历史匹配 / 480|答对 / 384|丢失源模型或对照正确题|
|---|---:|---:|---:|---:|
|main 主线 bc1af913|436|474|105|3|
|vector 分块布局|430|474|107|2|
|pad 补齐投影尾行|430|474|106|4|
|binary 分组归约及二进制衰减|441|474|103|4|

[对比结果](comparison.json)使用 AxonMill 014d36a 的 graph_trial，对照目录为 [PT2 服务记录](../tile-records/paired/pt2/)。自然生成按首处分歧截断。固定历史则在第 j 步使用原始提示和对照前 j 个 ID 重算，独立比较每个位置。四版只有两个位置共同偏离，即从零计数的提示 5 第 3 步、提示 24 第 12 步。固定历史相同匹配数不代表同样的数值行为。

只看自然生成历史一致的解码步，主线 410 步中增量与重算均有 406 步匹配，两者在相同的四步偏离。vector 的 405 步中仅一步从偏离变为匹配。没有证据表明单独改增量解码就能解决质量问题。384 题只评分首个 ID，不经过后续解码。binary 的自然生成前缀最长，漏题却更多，不能以该指标挑选发布版。

## 复测

使用[上一轮的构建方式](../tile-records/build-trial.sh)，在打完 fragments.diff 后分别独立应用 [pad.diff](pad.diff) 或 [binary.diff](binary.diff)，执行 hybrid-cuda/build.sh。布局测试只适用于保持原算术的版本。主线不施加补丁。[工作者摘要](engines.sha256)记录本轮各二进制。

- pad 在具备 cuBLAS 的构建中，借用尚未写入分类结果的缓冲区，将多行预填充投影的尾组补零到 16 行，保留真实状态长度。计时面板提示均为 16 的倍数，正常生成不触发该分支。384 题中有 18 题相对 vector 改变。
- binary 参照[固定版本的分块计算](https://github.com/local-inference-lab/flashinfer/blob/1d45cfcf8ae0e0985cbac7667d1733cd5eb73519/flashinfer/experimental/b12x/sequence/_shared/delta_prefill/_cute_kernels.py)，按 8 个线程归约归一化因子，在以 2 为底的对数域累加衰减，先算衰减再乘门值。未验证对照内部张量逐位一致。

使用 decoder_panel 内 trace.sh、device.sh、quality.sh 分别产生同名 JSON。vector 复用[原记录](../tile-records/vector/)。以 [replay-prefixes.sh](../../../../benchmarks/decoder_panel/replay-prefixes.sh) 依次传入主程序、图目录、hyperflare-baseline/samples.json、上述 PT2 目录的 first.json、当前工作者的 trace.json，得到各目录的 forced.json。predictions 按提示、步序记录 ID 和对数概率。记录错序的测试输入被拒绝。

主线改用 repeat.json 重跑 480 个位置，完整结果逐字节一致。
