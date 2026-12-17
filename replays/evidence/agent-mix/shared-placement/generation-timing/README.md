# BF16 双实例压力下的执行器分段计时

使用 `fad8f240` 宿主和 `6bf53e34` CUDA 工作进程，RTX 5060 Ti。复用[固定到达的显存压力回放](../decode-pressure/README.md)和同一份 6677 MiB 双实例配置。单步和自动两组的调度时间片均为 24 ms。每种后台角色按单步、自动、自动、单步顺序重启服务并运行，前台每 80 ms 到达一次，每轮持续 8 秒，之后排空。仅诊断计时启用 `MUXRT_MEASURE_WORKER_STEPS=1`。该记录不能用来比较关闭计时后的性能。

## 口径

[原生生成协议](../../../../../docs/interfaces.md#worker-execution-timing)在首个参与计算的会话上记录整批数据。按宿主轮次去重，跳过等待换入的行。将后台 decode 和 decode_layers 合并统计，包含窗口后的排空。一次前向可能因让出而只完成部分层，次数与已提交的 token 数不等价。检查每轮内的尝试次数、已提交数、KV 长度、按时间排序的分段和实际预算。额外检查每次继续执行前，剩余时间大于截至该步的平均步长。这是最低约束，执行器实际用最慢步长决定是否继续。

下表汇总同方向同策略的两次运行。前五类耗时为每个后台轮次的算术平均值，单位 μs。P99 和最大值为宿主记录的单轮时间，单位 ms。

|后台|策略|轮次|前向次数|前向|KV 提交|采样|执行器其余|执行器外|P99|最大值|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1 | 4434 | 4434 | 3451.43 | 0.07 | 0.11 | 9.20 | 195.97 | 3.949 | 7.815 |
| Qwen3-0.6B | auto | 962 | 4438 | 15884.84 | 0.31 | 0.52 | 15.54 | 220.58 | 21.503 | 24.386 |
| SmolLM2-1.7B-Instruct | 1 | 2021 | 2021 | 8599.06 | 0.08 | 0.14 | 10.08 | 210.58 | 9.486 | 13.607 |
| SmolLM2-1.7B-Instruct | auto | 1120 | 2020 | 15542.81 | 0.14 | 0.21 | 11.73 | 206.22 | 18.522 | 23.716 |

## 唯一一次超过时间片的轮次

[通过到达校验的回放](trace.json.gz)共 8537 个后台解码轮次，全部输出与同预算的[未计时对照](../decode-pressure/service.json.gz)一致。最大提交偏差 0.934 ms。Qwen3 首次自动策略运行第 436 轮，四路同时解码，宿主耗时 24.386 ms，执行器运行区间 24.257 ms。六次前向合计 24.220 ms，执行器外 0.129 ms。

| 前向序号 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 前向耗时 ms | 3.541 | 3.513 | 3.518 | 3.526 | 3.772 | 6.350 |
| 步末累计 ms | 3.542 | 7.057 | 10.576 | 14.105 | 17.879 | 24.233 |

第五步完成时还剩约 6.121 ms。此前最慢一步约 3.774 ms，执行器据此继续，但最后一次前向本身已超过剩余时间。即使消除该轮全部执行器外耗时也会超出时间片。单次记录不足以判断是设备执行、主机提交还是同步等待变慢。历史回放的 27.779 ms 记录没有内部计时，不能据此断定相同原因。

[初次回放](meter.rejected.json.gz)和[首次重试](repeat.rejected.json.gz)分别有一次晚发 6.050 ms 和 5.318 ms，原验证器会拒绝这两份记录，未计入上表。开启分段计时后，客户端改为先记录到达时间、收齐固定数量的响应帧再解析大段 JSON，避免与发送线程争用解释器。发送偏差容差仍为 5 ms，普通模式继续逐帧解析。

模型前向含 CPU 提交、设备执行与同步，以及模型实现在设备侧完成的 KV 写入和采样。KV 提交仅指运行时页表的提交。采样仅指共享执行器对采样方法的调用。执行器其余时间含准备批次、校验和构造结果。执行器外取宿主轮次减工作进程运行区间，含传输、资源管理和计时记录序列化等开销。这些差值不能直接当作排队时间或 GPU 内核时间。

## 复现

使用与原压力回放相同的两个固定池计划，在仓库根目录运行。前两条 Python 命令重新采集，最后两条可独立校验。

```sh
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
T=replays/benchmarks/native_stock
d=replays/evidence/agent-mix/shared-placement/generation-timing
work=$(mktemp -d)
python "$T/pressure_decode.py" "$work/limited.json" --write-catalog "$CATALOG"
MUXRT_MEASURE_WORKER_STEPS=1 python "$T/decode_load.py" "$work/trace.gz" --trace --auto-slice-ms 24 --run "$HOST" "$WORKER" "$work/limited.json"
python "$T/test_generation_timing.py"
python "$T/generation_timing.py" "$d/trace.json.gz" --control "$d/../decode-pressure/service.json.gz"
```
