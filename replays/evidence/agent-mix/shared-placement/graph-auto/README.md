# 按批次耗时和近期竞争调整 CUDA 图同步

## 试验设置

单张 RTX 5060 Ti，宿主 `bfc473e4`，对照为执行器 `8b1365e0`，候选为 `3d2c16d8`。原始 BF16 权重和 KV，完整归约。对照仅在中点等待。候选均设置 `MUXRT_CUDA_GRAPH_SEGMENTS=auto`，在固定四段图上选择同步时机。两组后台均开启自动多步解码，时间片 24 ms。这个试验隔离图同步策略，未对标外部引擎，也未以单步解码为对照。

CUDA 后端按每个批次宽度分别估算从提交第一段到中点等待结束的主机耗时。剔除捕获和断点恢复，使用指数移动平均，新样本权重为 1/8，单次样本以此前估计的两倍为上限。该宽度在过去 128 ms 内发生过解码图让出且估计耗时超过 2 ms 时，在三处内部边界都等待。其他情况只在中点例行等待，第一段和第三段提交后立即检查信号，有信号时等到该段完成再保存状态。信号若稍后到达，可能要等下一次检查。这两个阈值属于本轮试验选择，默认策略仍为两段。

沿用[固定分段实验](../graph-checkpoints/README.md)的到达时间、预热与输入。每一方向按对照、候选、候选、对照顺序启动，运行 8 秒后排空。前台每 80 ms 到达，时限 50 ms，流式生成 3 个 token。后台四路一批，每条 65 个 token。只统计窗口内完整交付的后台请求。时间单位均为 ms，延迟列为每轮 P95/P99。

## 双常驻 7100 MiB

[服务回放](service.json.gz)关闭跟踪。

| 后台 | 策略 | 前台派发 | 首 token | token 间隔 | 超时 | 后台请求 | 有效 token | 排空 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 两段 | 2.010/2.226 | 12.066/12.993 | 9.096/9.253 | 0 | 88 | 5720 | 2778.4 |
| Qwen3-0.6B | 自动 | 2.135/2.223 | 12.169/12.460 | 9.143/9.535 | 0 | 88 | 5720 | 2777.34 |
| Qwen3-0.6B | 自动 | 1.910/2.082 | 12.080/12.558 | 9.097/9.305 | 0 | 88 | 5720 | 2819.9 |
| Qwen3-0.6B | 两段 | 2.130/2.233 | 12.180/12.731 | 9.093/9.295 | 0 | 88 | 5720 | 2803.19 |
| SmolLM2-1.7B-Instruct | 两段 | 4.447/4.566 | 9.086/9.219 | 3.809/4.621 | 0 | 44 | 2860 | 2329.86 |
| SmolLM2-1.7B-Instruct | 自动 | 3.964/4.527 | 8.537/8.866 | 3.858/4.807 | 0 | 44 | 2860 | 2296.91 |
| SmolLM2-1.7B-Instruct | 自动 | 3.081/4.339 | 7.968/9.271 | 3.830/5.061 | 0 | 44 | 2860 | 2283.83 |
| SmolLM2-1.7B-Instruct | 两段 | 4.448/4.877 | 8.926/9.205 | 3.800/4.467 | 0 | 44 | 2860 | 2340.22 |

两个方向的窗口完成量均持平。SmolLM2 后台时的派发 P95 和首 token P95 降低，token 间隔 P99 升高。Qwen3 后台的首 token P99 略降，间隔 P99 两轮都升高。每种组合仅两轮，不据此推断稳定增益。

[跟踪回放](trace.json.gz)逐请求核对输出 token、每次 KV 提交和暂停位置。按同方向两轮后台会话回执合计，两段对照分别在第 14 层和第 12 层暂停 336 和 340 次。自动策略的分布如下，批内每个会话各算一次。

| 后台 | 四分之一 | 中点 | 四分之三 |
|---|---:|---:|---:|
| Qwen3 | 4 | 300 | 0 |
| SmolLM2 | 112 | 236 | 180 |

回执表示实际暂停位置。提前轮询发现信号也可以在四分之一处暂停，无法由暂停次数直接推算等待次数。独立 CUDA 测试统计无竞争的一轮内显式流同步，固定四段有三次，自动有一次。已请求暂停时，两种策略均在返回前等待该段完成。按后台每批第一个会话核算，Qwen3 自动策略有一步提交 6 个 token 耗时 24.529 ms，超过 24 ms 软预算。其余轮次该口径未发现超限。

## 显存预算 6677 MiB

[独立状态回放](live.json.gz)覆盖两个方向的活跃 KV 换出、取消、四槽复用、卸载清零、重启和原会话恢复。预算由调度器设定，GPU 物理显存未耗尽。[持续到达](limited.json.gz)沿用相同工作进程、输入和到达顺序，关闭跟踪。

| 后台 | 策略 | 前台派发 | 首 token | token 间隔 | 超时 | 后台请求 | 有效 token | 排空 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 两段 | 2.152/2.233 | 12.130/12.348 | 9.107/9.206 | 0 | 84 | 5460 | 2925.06 |
| Qwen3-0.6B | 自动 | 2.183/2.281 | 12.117/12.577 | 9.137/10.209 | 0 | 84 | 5460 | 2923.71 |
| Qwen3-0.6B | 自动 | 2.076/2.305 | 12.379/12.591 | 9.112/9.271 | 0 | 88 | 5720 | 2826.42 |
| Qwen3-0.6B | 两段 | 2.010/2.355 | 12.023/12.446 | 9.058/9.133 | 0 | 84 | 5460 | 2928.56 |
| SmolLM2-1.7B-Instruct | 两段 | 4.642/4.852 | 9.193/9.589 | 3.818/4.534 | 0 | 44 | 2860 | 2409.39 |
| SmolLM2-1.7B-Instruct | 自动 | 3.775/4.634 | 8.146/9.066 | 3.809/3.847 | 0 | 44 | 2860 | 2409.61 |
| SmolLM2-1.7B-Instruct | 自动 | 3.457/4.345 | 8.205/8.730 | 3.885/5.046 | 0 | 44 | 2860 | 2409.88 |
| SmolLM2-1.7B-Instruct | 两段 | 4.579/4.842 | 8.829/9.636 | 3.877/4.802 | 0 | 44 | 2860 | 2400.85 |

SmolLM2 后台时，自动同步降低了派发和首 token 的 P95、P99，后台完成量持平。Qwen3 后台有一轮多完成 4 条，另一轮持平，两轮首 token 与 token 间隔 P99 都升高。这种变化不足以证明持续收益。

两档预算的 16 轮非跟踪回放中，1600 个前台请求均在 50 ms 内完成。每 20 ms 采样的进程树显存峰值，在 7100 MiB 预算下同为 6396 MiB，在 6677 MiB 预算下同为 6268 MiB。两档回放逐请求输出一致，独立状态测试中的四路基准也与常驻回放的前 32 个输出 token 一致。本试验未验证通用任务准确率、外部引擎差距或吞吐达标。

## 复核与重跑

从仓库根目录运行。使用基准工具的 Python 环境。HOST 是 release 宿主路径，OLD 和 NEW 是前述两个版本的 CUDA 工作进程，CATALOG 是本地 7100 MiB 双模型部署清单。OLD 不读取分段环境变量。校验工具会拒绝配置不同的对照和跟踪记录。原生产品路径不依赖这些 Python 工具。

```sh
T=replays/benchmarks/native_stock
D=replays/evidence/agent-mix/shared-placement/graph-auto
python "$T/graph_checkpoints.py" "$D/service.json.gz" "$D/trace.json.gz"
python "$T/pressure_decode.py" "$D/live.json.gz" --compare "$D/service.json.gz" "$D/limited.json.gz"
python "$T/test_graph_checkpoints.py"

work=$(mktemp -d)
native=src/plugins/devices/cuda/native
nvcc -std=c++17 -arch=native -O2 --default-stream per-thread -I"$native/include" "$native/tests/graph_checkpoints.cu" -o "$work/check"
"$work/check"
"$work/check" auto

export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1 MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
export MUXRT_CUDA_GRAPH_SEGMENTS=auto
unset MUXRT_MEASURE_WORKER_STEPS
python "$T/decode_load.py" "$work/service.gz" --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$CATALOG"
python "$T/decode_load.py" "$work/trace.gz" --trace --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$CATALOG"
python "$T/graph_checkpoints.py" "$work/service.gz" "$work/trace.gz"
python "$T/pressure_decode.py" "$work/limited.json" --write-catalog "$CATALOG"
python "$T/pressure_decode.py" "$work/live.gz" --run "$HOST" "$NEW" "$CATALOG"
python "$T/decode_load.py" "$work/limited.gz" --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$work/limited.json"
python "$T/pressure_decode.py" "$work/live.gz" --compare "$work/service.gz" "$work/limited.gz"
```
