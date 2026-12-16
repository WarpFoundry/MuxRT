# BF16 批内公共前缀在持续争用时的效果

在 RTX 5060 Ti 上固定同一主机服务、同一执行计划和 7100 MiB 显存预算，
只替换原生 CUDA 执行器。对照来自 `836c015b`，候选来自 `afbc6073`。
两版使用相同 BF16 权重和完整归约，不做剪枝、量化或推测解码。
主机包含 [后台批次保护](../aged/README.md)，交互策略和协作让出均开启。

四路 SmolLM2-1.7B-Instruct 同时提交，每路请求生成一个 token。
每组提示长度为 73、52、81、57，共 263 个 token。四路开头的 24 个 token 完全一致，
实际投影行数从 263 减至 191。每层为后三路复制这 24 个位置的 K、V，
每个请求持有完整的独立页表。四路 Qwen3-0.6B 后台请求各生成 320 个 token，
共同开头仅 3 个 token，未达到省去 32 个重复查询行的启用条件。

## 同一服务的两个执行器

[第一组](first.json.gz)与[第二组](second.json.gz)各以对照、候选、候选、对照顺序启动四个进程。
每个进程丢弃一次预热，测八轮。每轮从后台启动后 30 ms 开始按固定时钟提交 32 组前台请求。
延迟从计划到达算到组内最后一条响应。P95 合并同一间隔的所有样本后按最近秩取值。
后台全程吞吐包含前台到达停止后的追赶阶段。

| 到达间隔 | 24 ms 内完成组数（共 256） | 前台 P95 ms | 到达期间后台 token | 后台最长输出间隔 ms | 后台全程 token/s |
|---|---|---|---|---|---|
| 40 ms | 244 → 256 | 23.926 → 18.134 | 5164 → 6776 | 26.55 → 21.78 | 672.25 → 747.12 |
| 30 ms | 242 → 256 | 24.227 → 18.112 | 2460 → 4040 | 28.76 → 22.76 | 677.15 → 745.79 |
| 24 ms | 213 → 256 | 24.850 → 18.286 | 700 → 2392 | 50.89 → 23.44 | 673.35 → 748.32 |
| 20 ms | 8 → 255 | 108.657 → 18.809 | 352 → 1248 | 111.19 → 35.74 | 673.66 → 745.72 |

20 ms 间隔下，前台平均执行时间从 21.364 降至 15.244 ms。执行时间低于到达间隔后，
新组到达时未完成的前序组数最多从 5 降至 1。仍有一组耗时 25.085 ms。
两个版本全部输出逐 token 一致，八次进程的 20 ms 间隔采样显存峰值均为 6396 MiB，
无法排除更短的峰值。这里的后台吞吐包含争用等待时间，不能作为独立 Decode 吞吐。
没有足够长公共前缀的请求不应预期同等收益。

## 完整生成与资源隔离

[种子 20261225](quality-20261225.json.gz)和[种子 20261226](quality-20261226.json.gz)
各有两套 32 题面板。分别提交四路同批提示，每路生成 64 个 token。
共 128 条、8192 个输出 token 逐个相同。取首个停止符之前的完整文本，去掉首尾空白并统一逗号空格后比对。
两版 Qwen3 分别答对 17/32 和 16/32，SmolLM2 两组均为 17/32。
这是同一引擎的回归检查，尚未验证对其他引擎的相对准确率和性能。

两个模型另用合成提示验证三路与四路公共前缀。预填充暂停后取消首条请求，
用不同前缀占用释放的槽位，再逆序单独恢复其他会话。各会话输出与独立运行相同，
固定池已用字节不变。CUDA 单测使用乱序物理页，覆盖整页和跨页的共享边界以及未触及的后缀。

## 复测

沿用[固定到达实验](../README.md)的模型路径、调优结果、native_stock 环境和相同的 CUDA 构建参数。
在两次提交分别运行 `bash extensions/dense-cuda/build.sh OUT`。复制同一份双模型解析目录 JSON，
只替换两个计划中 `release.worker.source` 和 `release.worker.sha256`，得到 OLD 和 NEW。
HOST 指向同一份包含后台保护的原生服务。以下命令在仓库根目录运行。

```sh
T=replays/benchmarks/native_stock
r=replays/evidence/agent-mix/shared-placement/sustained/fixed/prefix
python "$T/check_sustained_openings.py" "$r/first.json.gz" "$r/second.json.gz"
python "$T/handoff_summary.py" "$r/first.json.gz" "$r/second.json.gz"
export MUXRT_COOPERATIVE_YIELD=1 MUXRT_POLICY=interactive
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
python extensions/dense-cuda/tests/decode_handoff.py "$NEW"
python -m tests.plugins.native_paged_attention
for seed in 20261225 20261226
do
    python "$T/sustained_openings.py" "$HOST" "$HOST" "$OLD" "$QWEN" "$SMOL" "run-$seed.json" --alternate "$NEW" --fixed --seed "$seed"
    python "$T/batch_prefix.py" "$HOST" "$OLD" "$NEW" "$QWEN" "$SMOL" "$seed" > "quality-$seed.json"
    gzip "run-$seed.json"
done
python "$T/handoff_summary.py" run-*.json.gz
```
