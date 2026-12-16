# BF16 批内前缀复用后与 SGLang、vLLM 的同卡对照

**当前题集通过，合并历史题集后未通过。** 测量版本为主机 `3493280c` 和原生 CUDA 执行器
`afbc6073`。本目录不包含后续分页内核改动。测试使用 RTX 5060 Ti、SGLang 1.0.0 和 vLLM 0.35.0。

- 主机 SHA-256 为 `cb725a1f121f6ff206a49d2be3059fbbd6652c162fcae59310788e5ce56ab9c3`。
- 原生执行器 SHA-256 为 `c3b5f4cf4d682b5968a948f3c734af0d48c95ce222644426d557708a0a528b67`。

同一对照使用相同原始权重、BF16 权重和 KV、完整归约、贪心生成、四个 1024-token 槽位及同一内存预算。
不剪枝，不启用推测解码，不跨请求批次缓存前缀。原生执行器在单次前向中去除重复查询，
仍为每个会话写入独立 KV。SmolLM2 每组四个提示共有 24 个开头 token，263 行查询缩至 191 行。
Qwen3 只有 3 个共同 token，未触发复用。两端按同一份原始输入计数。

## 同一评测种子的结果

固定校准种子 94724631，选型允许 2% 的总耗时差。评测种子 20261229，未用于校准。
每个方向在预热后交替提交八组独立单 token 探测和八组各请求输出 64 个 token 的流式探测。
输入吞吐按单 token 探测到最后一次交付计算，包含服务开销。解码吞吐只计四条流均开始后交付的 token。
百分比分别是对照先启动、MuxRT 先启动。峰值为 20 毫秒间隔的进程组采样，可能遗漏短暂峰值。

| 模型 | 对照 | 预算 MiB | 输入吞吐增益 | 解码吞吐增益 | 整体吞吐增益 | MuxRT / 对照峰值 MiB |
|---|---|---:|---|---|---|---|
| Qwen3-0.6B | SGLang | 2884 | 92.48%, 101.92% | 18.99%, 19.29% | 21.42%, 21.57% | 2574 / 2884 |
| Qwen3-0.6B | vLLM | 2100 | 57.81%, 39.03% | 22.23%, 21.94% | 24.77%, 22.21% | 1902 / 2022 |
| SmolLM2-1.7B-Instruct | SGLang | 5328 | 63.27%, 55.71% | 18.14%, 17.06% | 19.40%, 18.30% | 4846 / 5328 |
| SmolLM2-1.7B-Instruct | vLLM | 4600 | 52.76%, 53.74% | 21.05%, 21.15% | 21.62%, 21.83% | 4398 / 4572、4552 |

[首次 Qwen3 与 vLLM 的对照](vllm/Qwen3-0.6B/initial/)中，vLLM 第一次采样峰值为 2236 MiB，
超过 2100 MiB，按预算检查失败。上表使用相同预算、部署及校准，完整重跑两个顺序的结果。
首次失败记录单独保留，不与复测拼接。没有证据证明 vLLM 每次都能在预算内启动。

当前八次对照的严格得分都是 17/32，已答对题目集合相同。两个原生模型各自在不同预算与顺序间的
生成 token 没有差异。跨引擎文本仍有差异。历史对照复用归档答案，不复用旧计时。
SmolLM2 对 vLLM 种子 20261218 保留 19/19，对 SGLang 种子 20261217 保留 19/20。
仍丢失 [add/1](../completion-slack/README.md#reproducing-the-lost-answer)。
[先前归约实验](../phase-parity/README.md)让不同预填充切分位置结果一致，但未恢复正确答案，
目前不能把错误归因于某一个算子。

## 复测

沿用[双顺序采集命令](../paired-release/README.md#selection-and-reproduction)和上述编译版本、预算。
将评测种子换为 20261229，按[历史题集命令](../live-release/README.md#verification-and-reproduction)
在两份 SmolLM2 部署上分别运行两个历史种子。下列命令审计归档，含历史检查时预期退出码为 1。

```bash
T=replays/benchmarks/native_stock
A=replays/evidence/agent-mix/bf16-matrix/alternate
Q=Qwen3-0.6B
S=SmolLM2-1.7B-Instruct
python "$T/check_bf16_release.py" "$A/batch-prefix" --seed 20261229 \
  --case "$HOME/models/$Q" extensions/dense-cuda/qk-norm/plugin.json 2884 2100 \
  --case "$HOME/models/$S" extensions/dense-cuda/plain/plugin.json 5328 4600 \
  --history "$S" sglang "$A/completion-slack/2/$S" 20261217 \
  --history "$S" vllm "$A/paired-release/vllm/$S" 20261218
```
