# Qwen3-4B 跨架构抽测

2026-12-23。MuxRT fc88452d，默认多架构 decoder-only 包，RTX 5060 Ti，原始 BF16 三分片权重，BF16 分页 KV，1024 上下文，两个槽位，串行贪心。没有剪枝、量化、投机或前缀复用。使用原生权重入口，未验证 AxonMill 导入。未找到本机 Hyperflare 0.7.8 配套的 Qwen3 全注意力基线，不能由本次结果判定发布。

使用 [decoder_panel](../../../benchmarks/decoder_panel/) 的 timing.json.gz 原序 30 条输入。用 trace.sh 的临时副本去掉分数请求和检查，仅记录各 16 个 ID，作为 --native 的本地时间面板。权重摘要见 source.sha256。独立运行两次，每次预热 6 条，三档各 8 条。两次输出和本地记录的 480 个 ID 一致。计时采用串行 JSONL，不与另一模型的 HTTP 对照测量混用。

|输入|首 ID 毫秒|后 15 步毫秒|
|---:|---:|---:|
|16|18.68–18.76|254.54–254.68|
|128|26.23–26.40|254.91–254.91|
|512|79.90–79.90|256.42–256.46|

quality.sh 使用[原 384 题面板](../../agent-mix/channel/README.md#quality)，按首个 token 计分。当前路径拒绝返回对数概率。正逆序选择相同，答对 168 题，无无效选项。按面板、分词器、配置与三份权重摘要核对旧版 MuxRT 的 bf16-prefix.json.gz。四个选择不同，4744 由对转错，315 由错转对，另两道均错。旧记录仅作回归参考。

同机另一模型 Qwen3.5-4B 在 import 时被拒绝，提示 unsupported projection or gate layout。其线性注意力有 16 个键头和 32 个值头，当前 hybrid-cuda 要求数量相等。
