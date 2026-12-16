# 交互请求的协作让出时机

对照 14078f73，候选 a0b98bec。RTX 5060 Ti，7100 MiB 预算，预热两个模型。
两版共用 [pipeline 执行器和校准配置](../README.md#cuda-submission-during-cooperative-prefill)，
四路 Qwen3-0.6B 后台解码与四路 SmolLM2-1.7B-Instruct 单 token 请求竞争同一计算队列。
BF16 原权重，不剪枝，不启用推测解码。只改变交互策略的提前让出条件。
当前台校准等待余量为 3325 微秒时，扣除预留后可等待的时间从 2993 微秒缩短至 2217 微秒。
调度器还要扣除已排队时间。硬时限、后台保护和执行器暂停位置保持不变。

固定间隔使用种子 20261225、20261226，按后台进度触发使用 20261226。
每个报告按对照、候选、候选、对照启动服务，每次预热一轮后测八轮。
固定间隔的延迟从计划到达算至组内最后一条响应，进度触发的延迟从实际提交算起。
P95 合并同一间隔所有组后按最近秩计算。后台全程吞吐包含前台停止到达后的追赶，
另列出到达期间各轮交付的后台 token 总数。两端输出逐 token 相同，20 毫秒采样峰值均为 6396 MiB，不能排除更短峰值。

| 触发 | 24 毫秒内完成组数 | P95 毫秒 | 到达期间后台 token | 后台全程 token/s |
|---|---|---|---|---|
| 40 ms | 214 → 246 / 256 | 24.623 → 23.970 | 5164 → 5168 | 672.00 → 673.44 |
| 30 ms | 221 → 242 / 256 | 24.392 → 24.011 | 2456 → 2464 | 674.48 → 675.50 |
| 24 ms | 172 → 217 / 256 | 25.152 → 24.848 | 732 → 716 | 674.70 → 671.92 |
| 20 ms | 4 → 8 / 256 | 105.983 → 106.772 | 348 → 356 | 671.56 → 671.67 |
| 后台进度 | 114 → 124 / 128 | 24.735 → 23.667 | — | 628.68 → 626.47 |

24 毫秒间隔下，两组输入的按时完成数分别从 77、95 提高至 102、115。
P95 分别从 25.167、24.658 变为 24.922、24.778 毫秒，第二组变慢。
候选后台最长输出间隔分别从 49.48、48.25 增至 52.34、51.25 毫秒。
20 毫秒间隔低于前台单组平均执行时间，积压仍然存在。预留比例是经验值，不保证所有负载达标。

## 复测

在仓库根目录使用 native_stock 环境。OLD 和 NEW 指向对应提交以相同参数
`cargo build --release -p muxrt --bin muxrt --features native-chat` 构建的二进制。
PIPE_CATALOG、QWEN 和 SMOL 沿用上级回放。以下命令先校验归档，再生成复测结果。

```sh
T=replays/benchmarks/native_stock
r=replays/evidence/agent-mix/shared-placement/sustained/fixed/reserve
python "$T/check_sustained_openings.py" "$r"/*.json.gz
python "$T/handoff_summary.py" "$r"/*.json.gz
export MUXRT_COOPERATIVE_YIELD=1 MUXRT_POLICY=interactive
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
for seed in 20261225 20261226
do
    python "$T/sustained_openings.py" "$OLD" "$NEW" "$PIPE_CATALOG" "$QWEN" "$SMOL" "third-$seed.json" --fixed --seed "$seed"
done
python "$T/sustained_openings.py" "$OLD" "$NEW" "$PIPE_CATALOG" "$QWEN" "$SMOL" third-closed-20261226.json --seed 20261226
gzip third-20261225.json third-20261226.json third-closed-20261226.json
python "$T/handoff_summary.py" third-*.json.gz
```
