# 双实例显存受限时的解码与会话回收

宿主 `a54887a0`，CUDA 执行器 `9addaede`，RTX 5060 Ti。沿用[常驻对照](../decode-auto/README.md)的模型、原始 BF16 权重、KV 精度、四槽容量、采样设置、优先级策略和 24 ms 时间片。将两个固定池改为按会话换出，各预留 64 MiB 锁页主存。两个实例原始预留合计 6725 MiB，GPU 调度预算从 7100 降到 6677 MiB。实际每次释放 64 MiB，给工作区留下 16 MiB。这是调度器的预算限制，物理显卡仍有余量。

## 持续到达

每个方向重新启动四次服务，顺序为单步、自动、自动、单步。预热后每轮 8 秒，前台每 80 ms 提交一路三 token 流式请求，后台四路一批，每路生成 65 个 token。输入和到达时间沿用常驻对照。[关闭跟踪](service.json.gz)的各轮结果如下。派发、首 token 和相邻 token 间隔均列 P95/P99。只计窗口内完整交付的后台请求，排空时间另计。

|后台|策略|派发 ms|首 token ms|间隔 ms|超时|完成请求|输出 token|排空 ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|Qwen3-0.6B|1|2.208/3.034|12.471/17.782|9.067/9.921|0|80|5200|3429.44|
|Qwen3-0.6B|auto|2.163/2.271|12.303/12.535|9.072/9.197|0|84|5460|2840.27|
|Qwen3-0.6B|auto|2.165/2.346|12.107/12.338|9.056/9.198|0|84|5460|2929.2|
|Qwen3-0.6B|1|2.116/2.286|12.321/13.812|9.126/9.741|0|80|5200|3440.99|
|SmolLM2-1.7B-Instruct|1|4.510/4.829|8.877/9.251|3.790/4.248|0|43|2795|2496.15|
|SmolLM2-1.7B-Instruct|auto|4.218/4.946|8.726/9.394|3.774/4.491|0|44|2860|2397.73|
|SmolLM2-1.7B-Instruct|auto|4.625/4.800|8.959/9.291|3.798/4.221|0|44|2860|2414.16|
|SmolLM2-1.7B-Instruct|1|4.402/4.622|8.850/9.209|3.838/4.096|0|40|2600|2517.15|

Qwen3 后台两次均多完成 4 个请求。SmolLM2 后台分别多完成 1 个和 4 个请求，结果受窗口边界影响。SmolLM2 后台时前台间隔 P99 两次均上升，继续保留单步默认值。两个方向的采样峰值均为 6268 MiB，采样间隔 20 ms，可能遗漏瞬时峰值。

[独立跟踪](trace.json.gz)的八轮各出现一条缓存等待回执。第二轮 Qwen3 自动策略中同批四条六步回执均报告 27.779 ms，超过 24 ms 软预算。两套回放合计 1600 个前台请求均在 50 ms 内交付。所有输出与常驻组逐 token 相同。单路前台通常可以使用空闲槽位，不能用此结果推断频繁换出活跃 KV 的开销。

## 取消与恢复

[生命周期回放](live.json.gz)交换前后台各运行一次。每次先单独执行四路 32 token 请求得到参考。随后四路后台流式请求各交付至少 12 个 token，再提交另一实例的四路高优先级流式请求。第一条前台增量到达时，资源快照显示八个会话同时存在，GPU 预算已用满。两个方向后台分别从 448 和 768 MiB 的 KV 池释放 64 MiB。

- 首次重叠时取消全部后台请求。八个取消请求均收到确认和对应终结错误。前台完成后只剩两个常驻实例。复用原请求 ID 和全部四个槽位，确认恢复 64 MiB、欠额归零，生成结果与参考一致。
- 停止两个实例，轮询至所有资源所有者消失、CPU 与 GPU 预留清零、NVML 服务进程组用量从 6268 MiB 降为零。服务进程保持运行，随后重新提交四路请求并检查输出。
- 再次重叠时允许后台继续。两个方向各有一个活跃会话在提交 12 个 token 后出现缓存等待。恢复后逐轮检查 KV 长度及最终 32 个 token。前后台所有完整结果均与各自独立参考一致，并与常驻对照对应输入的前 32 个 token 一致。

这里的生命周期回放按流式进度触发，不参与固定到达的性能比较。两项测试均为内部策略对照。

## 复测

在项目根目录使用原生对照环境，原始目录按 Qwen3、SmolLM2 排列。最后两条命令可独立校验归档。

```sh
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
T=replays/benchmarks/native_stock
d=replays/evidence/agent-mix/shared-placement/decode-pressure
work=$(mktemp -d)
python "$T/pressure_decode.py" "$work/limited.json" --write-catalog "$CATALOG"
python "$T/decode_load.py" "$work/service.gz" --auto-slice-ms 24 --run "$HOST" "$WORKER" "$work/limited.json"
python "$T/decode_load.py" "$work/trace.gz" --trace --auto-slice-ms 24 --run "$HOST" "$WORKER" "$work/limited.json"
python "$T/pressure_decode.py" "$work/live.gz" --run "$HOST" "$WORKER" "$CATALOG"
python "$T/decode_load.py" "$d/service.json.gz" --compare-trace "$d/trace.json.gz"
python "$T/pressure_decode.py" "$d/live.json.gz" --compare "$d/../decode-auto/service.json.gz" "$d/service.json.gz"
```
