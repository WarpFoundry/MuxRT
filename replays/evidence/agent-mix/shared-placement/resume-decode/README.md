# 解码被打断后如何使用下一轮时间片

## 对照条件

RTX 5060 Ti，宿主 `bfc473e4`，执行器对照 `3d2c16d8`，候选 `3f184477`。两组均为 7100 MiB 的 BF16 双常驻部署，原始权重与 KV、完整归约、贪心生成、默认两段 CUDA 图。前台生成 3 个 token 并流式返回，时限 50 ms，每 80 ms 一次。后台每次 4 路，各生成 65 个 token，设置 `decode_steps="auto"`。两组都开启协作让出，调度时间片均为 24 ms。每轮重启服务、预热、按固定时间提交 8 秒，再排空。每个方向交替运行旧、新、新、旧。

对照版恢复后只完成待提交的一个 token。候选版在当前批次宽度与暂停时相同、每个片段均有计时的前提下，用暂停前各片段的计算耗时加上恢复后的完成耗时，估计下一次前向的成本。历史工作量只参与估价，不扣减新时间片。多个会话共用同一批次计时，取最大已用时。恢复时仍检查新的让出信号和其他活跃会话。

## 关闭跟踪的端到端结果

[服务记录](service.json.gz)的时间单位为 ms，分位数按每轮 P95/P99 计算。后台完成量只计在 8 秒窗口内完整交付的请求。前台按三个 token 全部交付判定超时。

| 后台 | 版本 | 派发 | 首 token | token 间隔 | 超时 | 后台请求 | 输出 token | 排空 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 旧 | 2.120/2.217 | 12.212/12.364 | 9.080/9.333 | 0 | 88 | 5720 | 2761.73 |
| Qwen3-0.6B | 新 | 2.116/2.225 | 12.063/12.760 | 9.047/9.385 | 0 | 88 | 5720 | 2766.51 |
| Qwen3-0.6B | 新 | 1.930/2.238 | 11.994/12.247 | 9.058/9.200 | 0 | 88 | 5720 | 2767.77 |
| Qwen3-0.6B | 旧 | 2.113/2.338 | 12.177/12.388 | 9.053/9.396 | 0 | 88 | 5720 | 2758.86 |
| SmolLM2-1.7B-Instruct | 旧 | 4.376/4.754 | 8.750/9.614 | 3.760/4.521 | 0 | 44 | 2860 | 2343.24 |
| SmolLM2-1.7B-Instruct | 新 | 4.314/4.904 | 8.762/9.342 | 3.856/5.062 | 0 | 44 | 2860 | 2326.52 |
| SmolLM2-1.7B-Instruct | 新 | 4.664/4.918 | 9.322/9.638 | 3.862/5.033 | 0 | 44 | 2860 | 2262.34 |
| SmolLM2-1.7B-Instruct | 旧 | 4.393/4.934 | 8.744/9.465 | 3.818/4.831 | 0 | 44 | 2860 | 2284.4 |

两个方向窗口完成量均持平。SmolLM2 后台时，前台 token 间隔 P99 升至 5.033–5.062 ms。Qwen3 后台的首 token P95 降低，但首 token P99 一轮变长。该对照未通过持续竞争验收。

## 开启跟踪的执行器计时

[分段记录](trace.json.gz)按调度轮次去重，包含排空。每次解码暂停只累计最后一次未提交前向的成本，避免把同轮已完成 token 重复计入。恢复后如继续执行，校验已用时间加上该 token 跨轮的前向时间总和严格小于本轮预算。此为成本下界，真实决策还包含提交、采样和其他开销。核对每次 KV 提交及最终输出。跟踪组仅用于诊断。

| 后台 | 版本 | 解码轮次 | 恢复轮次 | 恢复后继续 | 继续后执行器超时 | 宿主超过 24 ms | 宿主最大 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 旧 | 938 | 78 | 0 | 0 | 0 | 23.04 |
| Qwen3-0.6B | 新 | 858 | 84 | 84 | 0 | 1 | 27.524 |
| SmolLM2-1.7B-Instruct | 旧 | 1102 | 89 | 0 | 0 | 0 | 23.199 |
| SmolLM2-1.7B-Instruct | 新 | 1013 | 91 | 90 | 0 | 0 | 23.328 |

候选版 175 次恢复中 174 次在同一轮继续执行，均未超出工作进程收到的预算。相同请求集的后台解码轮次由 2040 降到 1871，下降 8.28%。两版前向尝试次数分别为 6439 和 6447，包含暂停的未完成步骤。测得每轮执行器以外的开销约 0.2 ms，减少派发只有有限的时间收益。前向仍占宿主解码时间的 98% 以上。

候选版有一次普通解码超过软预算。第 738 轮的前五次前向分别为 3.518、3.515、3.503、3.510 和 3.764 ms，第五步结束时累计耗时 17.814 ms。第六次前向耗时 9.482 ms，工作进程和宿主整轮分别用时 27.316 和 27.524 ms。该轮没有从暂停恢复。已有[提前返回试验](../decode-guard/README.md)也发现过末步突增，简单增加提前返回次数可能降低窗口完成量。

16 轮回放输出逐 token 一致，前台均未超时，20 ms 采样显存峰值均为 6396 MiB。该结论仅覆盖本次负载。单步仍是默认值。

## 复核与复测

在仓库根目录使用基准工具的 Python 环境。HOST 是 release 宿主，OLD 和 NEW 分别为两个版本的 CUDA 工作进程。CATALOG 为本地双计划清单。交叉核对同一轮次的所有请求，检查到达时间、预算、分段计时、恢复位置和逐 token 输出。

```sh
T=replays/benchmarks/native_stock
D=replays/evidence/agent-mix/shared-placement/resume-decode
PYTHONPATH=. python tests/plugins/native_generation.py
python "$T/test_generation_timing.py"
python "$T/decode_load.py" "$D/service.json.gz" --compare-trace "$D/trace.json.gz"
python "$T/generation_timing.py" "$D/trace.json.gz" --control "$D/service.json.gz"

work=$(mktemp -d)
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1 MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
unset MUXRT_MEASURE_WORKER_STEPS MUXRT_CUDA_GRAPH_SEGMENTS
python "$T/decode_load.py" "$work/service.gz" --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$CATALOG"
MUXRT_MEASURE_WORKER_STEPS=1 python "$T/decode_load.py" "$work/trace.gz" --trace --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$CATALOG"
python "$T/generation_timing.py" "$work/trace.gz" --control "$work/service.gz"
```
