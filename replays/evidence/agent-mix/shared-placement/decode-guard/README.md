# 自动解码中遇到单步耗时上升时的让出决策

**未通过，已在 `5ba86bc1` 撤回。** 关闭计时后，Qwen3 后台两次均少完成 4 个请求，SmolLM2 持平。保留原有自动解码算法及单步默认值。下文描述实验版本。

`27f446b7` 修改共享生成执行器的自动模式。宿主保留队列和时限决策，执行器只使用当前轮次已经完成的步骤。此前至少有三步时，若最新一步比此前最慢一步还慢，且增量超过此前最大与最小耗时之差，本次继续执行要求剩余时间大于两个最新步长。正常成本检查已经拒绝的步骤不计为新规则触发。每次派发重新开始采样，流式请求和默认单步策略不受影响。

## 旧数据上的推算

在[原始分段回放](../generation-timing/README.md)中，使用每一步的累计结束时间和已发放预算，逐步判断是否会更早交还控制权。仅检查实际继续执行过的步骤。原来耗时 24.386 ms 的第 436 轮会在第五步后返回。Qwen3 两次运行合计有 14 轮各延后一次前向，其中 13 轮本来就按时完成。SmolLM2 无变化。推算无法还原后续调度或测时点与实际检查之间的微小延迟，也无法估算吞吐收益。

## 独立真机对照

RTX 5060 Ti，宿主 `fad8f240`，上一版工作进程 `6bf53e34`，候选版 `27f446b7`。复用[6677 MiB 双实例压力配置](../decode-pressure/README.md)及同一份 BF16 权重、KV 精度、输入和采样配置。两个版本的后台均为自动解码，时间片均为 24 ms。每个方向按旧、新、新、旧的顺序分别启动服务并预热，运行 8 秒后排空。两次采集分别开关跟踪。

[逐步计时](timing.json.gz)按后台调度轮次去重，包含排空。新旧两组均未超过 24 ms，不能据此判断超时率降低。候选组 10 次提前交还均在第五步后发生。根据步末时间戳，其中 6 次相对此前最慢步的增量小于 10 μs。前几步波动很小时，规则也会对很小的变化作出反应。

|后台|版本|轮次|新规则触发|宿主 P99 ms|最大 ms|
|---|---|---:|---:|---:|---:|
|Qwen3|旧|951|0|21.531|22.303|
|Qwen3|新|956|10|21.505|21.874|
|SmolLM2|旧|1116|0|18.584|20.818|
|SmolLM2|新|1122|0|18.517|20.203|

[关闭跟踪的服务结果](service.json.gz)按窗口内完整交付的后台请求计数。前三组延迟为前台 P95/P99，单位 ms。前台每 80 ms 提交一次，三 token 完整交付时限为 50 ms。

|后台|版本|首次派发|首 token|相邻 token|超时|后台完成量|输出 token|排空 ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|Qwen3-0.6B| 旧 |1.993/2.225|12.024/12.122|9.060/9.178|0|88|5720|2818.84|
|Qwen3-0.6B| 新 |1.970/2.175|12.086/13.550|9.114/10.207|0|84|5460|2872.08|
|Qwen3-0.6B| 新 |2.230/2.340|12.301/12.729|9.120/9.222|0|84|5460|2844.18|
|Qwen3-0.6B| 旧 |2.095/2.237|12.328/14.094|9.150/9.551|0|88|5720|2809.28|
|SmolLM2-1.7B-Instruct| 旧 |4.381/4.942|8.822/9.642|3.759/4.539|0|44|2860|2368.47|
|SmolLM2-1.7B-Instruct| 新 |4.533/5.115|9.289/9.587|3.835/4.537|0|44|2860|2408.94|
|SmolLM2-1.7B-Instruct| 新 |4.518/4.896|9.228/9.674|3.733/3.837|0|44|2860|2405.42|
|SmolLM2-1.7B-Instruct| 旧 |4.494/4.769|9.006/9.258|3.829/4.489|0|44|2860|2411.37|

窗口内 Qwen3 后台完成量从 88 减至 84，下降 4.55%，相当于一个四路批次。两次排空时间也增加。SmolLM2 后台均为 44 个请求。前台尾延迟变化方向不一。两种模式的采样显存峰值均为 6268 MiB。每个方向按请求比对两版执行器与开关计时的全部结果，输出逐 token 一致。

八秒窗口会放大批次跨越截止时刻的影响，仅两次重复无法量化长期吞吐损失。关闭计时的回放不含触发记录，无法把每次下降归因于某个具体步骤。现有数据不足以支持更换自动模式的成本预测方法。

## 复测

在仓库根目录使用原生对照环境。`OLD` 和 `NEW` 分别指向两版工作进程，固定池目录中两个模型顺序为 Qwen3、SmolLM2。最后四条可单独校验历史数据和本次归档。

```sh
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
T=replays/benchmarks/native_stock
d=replays/evidence/agent-mix/shared-placement/decode-guard
work=$(mktemp -d)
python "$T/pressure_decode.py" "$work/catalog.json" --write-catalog "$CATALOG"
unset MUXRT_MEASURE_WORKER_STEPS
MUXRT_MEASURE_WORKER_STEPS=1 python "$T/decode_load.py" "$work/timing.gz" --trace --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$work/catalog.json"
python "$T/decode_load.py" "$work/service.gz" --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$work/catalog.json"
python "$T/test_generation_timing.py"
python "$T/generation_timing.py" "$d/../generation-timing/trace.json.gz"
python "$T/decode_load.py" "$d/service.json.gz" --compare-trace "$d/timing.json.gz"
python "$T/generation_timing.py" "$d/timing.json.gz" --control "$d/service.json.gz"
```
