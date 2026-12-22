# 原生混合注意力整模型实测

2026-12-22，MuxRT 32f8318a，RTX 5060 Ti，SM120。通过原生宿主直接导入 Qwen3.5-0.8B 标准目录。宿主使用 release 和 native-chat，工作进程使用 MUXRT_HYBRID_ARCH=sm_120。配置、分词器和分片摘要与[冻结输入](../hyperflare-baseline/samples.json)一致。执行完整 24 层文本解码器，BF16 投影、激活与 KV，FP32 矩阵递归状态，BF16 卷积历史。未使用剪枝、投机解码、跨请求前缀复用或外部推理后端。

## 串行客户端时延

Rust 客户端通过标准输入输出逐个向常驻的 muxrt run 进程提交请求，开始写入前起计，读完第一行记录首 ID，读完含全部 ID 的最后一行记录终点。客户端检查中间 15 个增量和最终序列一致。每轮预热 6 次，再按 16、128、512 轮转 8 次，每次生成 16 个 ID。表内均为毫秒中位数。首 ID 包括调度、计算、采样及传输。没有测量纯 GPU 预填充时间。

| 输入 | 首 ID 首轮 | 首 ID 复测 | 后 15 步首轮 | 后 15 步复测 |
|---:|---:|---:|---:|---:|
|16|9.83|9.92|82.12|83.73|
|128|26.99|27.34|85.00|85.89|
|512|106.75|107.46|90.96|90.75|

[首轮](first.json)及[复测](repeat.json)包含逐 ID 纳秒到达时间、ID、二进制与输入摘要。两轮包括预热的全部 480 个输出 ID 一致。按 case 从冻结输入取提示。24 条计时样本与旧兼容包首 ID 相同 24 条，完整序列相同 21 条。与 Hyperflare 首 ID 相同 18 条，完整序列相同 0 条。随机提示的相同率不代表准确率。

[Hyperflare 记录](../hyperflare-baseline/)使用 HTTP 流式接口、FP8 KV 和不同的预填充精度策略，未与本次交替执行。以上数据限于诊断，不能作为同条件发布结论。本轮 MuxRT 的窗口为 64，每次解码向宿主传回完整词表供采样，批内请求依次计算。优先检查长输入的分块执行、投影吞吐和宿主往返。

## 正确性

取 case 6、7、8，分别独立执行，在分块上限 64 和 17 时对照，并在两会话交错时对照串行结果。所有 ID 一致。逐个以提示和先前输出作为新请求重新预填充，48 个位置的预测与增量解码一致。

[384 题记录](quality.json)使用[六科 MMLU-Pro 子集](../../agent-mix/channel/README.md#quality)。用原分词器保留特殊符号还原完整题面及答案前缀，再用目标分词器重编码，检查解码文本逐题相等。每题只取一个贪心 ID，选项外输出算错。正序和逆序逐题一致，105/384 正确，0 个无效输出。未取得 Hyperflare 同题对照。仅保存题号、判断、生成 ID 和摘要。

## 复测

在仓库根目录设置 HOST 为安装的 muxrt，MODEL 为原始模型目录。OLD 是原 Qwen3 分词器文件，PANEL 是原始本地质量面板。后三行需要本地题集。

```sh
cargo build --release --locked -p muxrt --features native-text --example decoder_panel
client="${CARGO_TARGET_DIR:-target}/release/examples/decoder_panel"
ref=replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json
extensions/hybrid-cuda/check.sh "$HOST" "$MODEL" "$ref"
"$client" --native "$HOST" "$MODEL" "$ref" > first.json
"$client" --native "$HOST" "$MODEL" "$ref" > repeat.json
"$client" --prepare-quality "$OLD" "$MODEL/tokenizer.json" "$PANEL" > local-panel.json
replays/benchmarks/decoder_panel/quality.sh "$HOST" "$MODEL" local-panel.json > quality.json
jq 'del(.answers)' quality.json
```
