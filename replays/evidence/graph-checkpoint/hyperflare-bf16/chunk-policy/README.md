# 分离分块递归、尾行投影和并行调度

2026-12-22，RTX 5060 Ti，**实验未通过，不进入默认执行路径**。基于 MuxRT 5bd3775a，AxonMill 014d36a，Qwen3.5-0.8B。使用与[主线](../paired-mlp/)相同的 BF16 权重、激活、KV、FP32 递归状态、单请求、无剪枝、无投机、无前缀复用和独立 Hyperflare 贪心配置。

[配方的预填充选择](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/components/gated_delta.py#L705-L734)指定 sequential_k1。[对应版本的精度定义](https://github.com/local-inference-lab/flashinfer/blob/1d45cfcf8ae0e0985cbac7667d1733cd5eb73519/flashinfer/experimental/b12x/sequence/gdn_prefill/_impl.py)默认用 BF16 中间操作数、16 行分块及 FP32 状态。顺序限制作用于分块间的递归及键归约。这里根据配方和版本确定精度约定，未读取对照执行时的内部张量。

## 复现

在独立工作树中从上述 MuxRT 版本开始，依次用 git apply 施加以下补丁。每一步都用 MUXRT_HYBRID_ARCH=sm_120 重建 hybrid-cuda 到开发包副本中，分别执行 [trace.sh](../../../../benchmarks/decoder_panel/trace.sh)、[device.sh](../../../../benchmarks/decoder_panel/device.sh) 和 [quality.sh](../../../../benchmarks/decoder_panel/quality.sh)。[联合回放](joined.json)用 AxonMill graph_trial，参考目录为主线 paired-mlp/extended/pt2，源模型记录为 graphs/reloaded.json。

1. [isolated](isolated.diff) 复用[原有实验](../block-scan/)的 16 行因果矩阵，保留主线的尾行投影和末层行数。仅在键宽与值宽均为 128 且暂存区足够时启用。分块内使用 BF16 张量核，分块间顺序更新 FP32 主状态。
2. [overlap](overlap.diff) 将局部系数放到尚未使用的输出缓冲区，消除与门控投影读取归一化输入的冲突。沿用主线流依赖。双槽、分块、前缀重算通过。
3. [soft](soft.diff) 在以上基础上用 FP32 注意力分数、BF16 指数及延后归一化做诊断。关闭批量矩阵乘，速度不可用来推断单独改变舍入的收益。

|实验|512 设备预填充 ms|与对照前缀匹配位置 / 480|答对 / 384|丢失源模型或对照正确题|
|---|---:|---:|---:|---:|
|isolated|16.94|430|107|2|
|overlap|16.81|430|107|2|
|soft|19.13|434|103|5|

前两项的 480 个生成 ID、对数概率和 384 题结果一致，两个方案均保留源模型正确的 103 题，但都漏对照正确的 7127 和 7324，也丢失了主线独自答对的 2405。第三项还丢失源模型正确题。三个方案均不合格。

## 并行分块版配对复测

[重新导出](exports.txt)后仅采用第二步的工作者，执行 [run-paired.sh](../../../../benchmarks/decoder_panel/run-paired.sh)。已核对[工作者摘要](paired/sha256.txt)及[权重](paired/weights.json)。[联合报告](paired/report.json)按 PT2、ONNX 各两轮，每档预热 2 条、实测 8 条。四轮本地 ID 及分数与上述 overlap 回放一致。单位为毫秒。

|输入|MuxRT 首 ID|对照首 ID|MuxRT 后 15 步|对照后 15 步|
|---:|---:|---:|---:|---:|
|16|5.29–5.49|9.52–9.90|60.92–61.02|62.41–62.47|
|128|6.77–7.00|15.41–15.73|61.12–61.23|62.50–62.68|
|512|17.54–17.87|16.63–16.99|61.90–61.96|62.64–62.78|

512 首 ID 同轮慢 0.67–1.11 ms，设备预填充 16.82–16.86 ms。MuxRT 107/384，Hyperflare 105/384。逐题保留和延迟均未过线，脚本退出 1。
