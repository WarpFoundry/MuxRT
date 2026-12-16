# 后台批次等待两轮后的协作让出

在 [同一固定到达负载](../reserve/README.md)上对比 3da49320 和 3493280c。
两个版本共用一张 RTX 5060 Ti 和 7100 MiB 预算，共用相同 BF16 执行器、权重和校准结果。
同时运行四路 Qwen3-0.6B 后台生成和 32 组四路 SmolLM2-1.7B-Instruct 前台请求。
两端均无剪枝、量化或推测解码。每个种子按对照、候选、候选、对照顺序启动，
每次丢弃一轮预热结果。后台每路生成 320 个 token，前台每路生成 1 个 token。

在本测试的单队列中，每个批次占一个调度轮次。检查器校验共享轮次编号无缺失或重复，
再用相邻两次后台派发之间的其他轮次数判断等待时间。统计包含没有输出 token 的中断。
以下三项分别计数，避免把收到提示等同于真的中断。

- `aged` 表示已经等待至少两轮的后台批次数。
- `hinted` 表示其中收到协作让出提示的批次数。
- `paused` 表示其中实际以 `decode_layers` 暂停的批次数。

此次回放只含同优先级且无显式时限的请求。更高优先级和显式时限另由调度器测试验证。
等待轮次使用整机时钟，不能直接换算成固定的毫秒上限。

## 两组正式回放

| 到达间隔 | 前台 24 ms 内完成组数（共 256） | 前台 P95 ms | 后台最长输出间隔 ms | 到达期间后台 token | 全程后台 token/s |
|---|---|---|---|---|---|
| 40 ms | 243 → 247 | 24.029 → 23.853 | 26.69 → 34.97 | 5196 → 5196 | 675.53 → 672.90 |
| 30 ms | 247 → 239 | 23.963 → 24.715 | 29.27 → 30.13 | 2444 → 2464 | 672.18 → 678.19 |
| 24 ms | 216 → 226 | 24.602 → 24.477 | 49.22 → 49.73 | 712 → 693 | 671.52 → 672.11 |
| 20 ms | 7 → 7 | 108.557 → 109.603 | 198.38 → 113.43 | 332 → 356 | 670.50 → 669.13 |

20 ms 间隔下，对照有 71 个后台批次等待至少两轮，其中 5 个收到提示并暂停。
候选有 69 个这样的批次，均未收到提示。两个种子下最长输出间隔分别由 198.38 降至 113.43 ms、
154.95 降至 92.21 ms。保护仅限制执行中的打断，排队时仍可能连续等待多组前台请求。
前台单组执行时间已超过到达间隔，前台 P95 增加 1.046 ms，全程后台吞吐下降约 0.2%。
其余间隔没有后台批次等过两轮，不能把这些间隔的性能变化归因于年龄保护。

两组正式回放逐 token 比对通过。每 20 ms 采样一次，八次服务的显存峰值均为 6396 MiB，
短时尖峰可能漏采。探索实验中 20 ms 间隔的最长输出间隔从 157.19 降至 91.84 ms，
24 ms 间隔的前台 P95 从 24.600 增至 26.088 ms。

## 复测

沿用上级目录的 PIPE_CATALOG、QWEN、SMOL 以及构建方式。OLD 与 NEW 分别指向上述两个提交构建的服务。
在仓库根目录运行以下命令。归档中的 pilot 是提取公共判断函数之前的探索实验，
与正式候选的二进制哈希不同，单独校验，不参与汇总。

```sh
T=replays/benchmarks/native_stock
r=replays/evidence/agent-mix/shared-placement/sustained/fixed/aged
python "$T/check_sustained_openings.py" "$r"/*.json.gz
python "$T/handoff_summary.py" "$r"/aged-*.json.gz
export MUXRT_COOPERATIVE_YIELD=1 MUXRT_POLICY=interactive
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
for seed in 20261226 20261225
do
    python "$T/sustained_openings.py" "$OLD" "$NEW" "$PIPE_CATALOG" "$QWEN" "$SMOL" "aged-$seed.json" --fixed --seed "$seed"
    gzip "aged-$seed.json"
done
python "$T/handoff_summary.py" aged-*.json.gz
```
