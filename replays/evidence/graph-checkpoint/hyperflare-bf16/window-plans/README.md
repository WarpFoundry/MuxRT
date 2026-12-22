# 两种拓扑的预填充计划

2026-12-23，RTX 5060 Ti，MuxRT f42f3810 和本次改动，AxonMill 本地 ec3a407。沿用[独立试验包](../installed-trial/)的 BF16 模型、输入和对照记录。只做本机重放和设备计时，未复测 Hyperflare 服务，未通过发布验收。

## 普通构建与调度

从干净源码使用 sm_120、cuBLAS 和 hybrid-cuda/build.sh 构建普通工作者。before 为改动前，planned 只改 worker.cu，shared 是本次默认构建。复用 6e373a04 开发安装目录，替换 gated-blocks 工作进程，1024 上下文、两会话。before 和 planned 的以下三组测试使用原开发宿主，shared 使用 f42f3810 构建的宿主。其余质量、拓扑和设备检查均用新宿主。见[二进制摘要](workers.sha256)和[双构建测试](cublas.txt)。

|运行内容|原默认版变化|只改调度|新默认版|
|---|---:|---:|---:|
|check-windows.sh 175 次中 ID 改变|9|0|0|
|同组分数改变|100|0|0|
|check-fragments.sh 16 次中回复改变|16|0|0|
|check-panel-windows.sh 1152 次中回复改变|328|0|0|

每列都和同一版完整窗口的输出比较。原实现把矩阵投影的对齐条件绑定到试验版的临时递归状态，按当前行数选择注意力。现在普通构建也按原始窗口决定投影尾行和注意力计划。没有为普通构建分配临时递归状态。

## 计算路径和源图

在 planned 基础上，canonical 使用原试验版的均值和旋转计算顺序，sliced 只启用 batched.cuh 的分批调度。balanced 在 sliced 上加入原试验版的成对归约和原始窗口归一化规则，shared 再加入先求 FP32 倒数的均值计算。trial 使用 --trial-prefill，保留试验版的旋转和分块递归。抽取公共逻辑前后的试验工作者摘要相同。执行 quality.sh --scores 和 AxonMill graph_trial --screen-only。参考为 installed-trial/bundle 的 PT2，重复对照为 ONNX，传入该轮 52 份历史和 graphs/reloaded.json。见[逐题筛查](screen.json)。

|方案|384 题答对|109 必保漏题|冻结位置匹配 / 88|额外匹配 / 352|
|---|---:|---:|---:|---:|
|before|105|5|分块检查中止|未测|
|planned|105|5|86|345|
|canonical|105|5|85|未测|
|sliced|105|5|87|348|
|balanced|108|3|88|347|
|shared|108|3|88|348|
|trial|108|3|88|348|

shared 保留 before 全部正确题，新增 4774、7020、7324。漏 7127、7730、11275。trial 漏 7324、7677、11275。没有根据输入或标签切换两版。普通版和试验版均无发布资格。

用 verify-topology.sh --expected-inputs 分别指定[冻结清单](../../frozen-decoder/inputs.sha256)和[额外清单](../attention-slices/topology/final-extra/inputs.sha256)。正序 SDK 与逆序共享服务比对，每条提示再以六种预填充上限比对 8 步 ID、分数和实际推进。before 在 PT2 的 66 次回复中出现 21 次变化，脚本拒绝继续。其他已测组的 PT2 和 ONNX 均通过切分检查且两入口记录一致，保留一份。表中匹配按源图固定前缀重算。额外输入仍有不匹配，脚本如期退出 1。shared 相对 planned 在额外 352 个位置中恢复 6 个，另有 3 个位置从匹配变为不匹配，不能保证任意输入无变化。

device.sh 依次运行 before、shared、trial，16、128、512 token 三档预填充中位数分别为 4.63/6.66/17.84、4.62/6.64/17.80、4.53/5.72/15.34 毫秒。各档仅 8 次正式测量，不据微小差距推断提速。执行 bash recheck.sh 可复核上述归档中的选择和切分结果。
