# 解码图提交与停止检查

2026-12-22，RTX 5060 Ti，CUDA 13。MuxRT a9377701 干净源码，默认 compute_80，宿主来自 2b25b545 预览包。AxonMill 116bc41 从本地 SmolLM2-135M-Instruct、Qwen3-0.6B 检查点导出 BF16 eager 图，容量 640。Torch 和 ONNX 的图与权重摘要均与[原计划](../direct-history-suite/)相符。各自恢复 combined_contiguous 并开启 decode_graph。单会话贪心，未启用投机、剪枝或量化。

[早期实验](../step-overlap/)测了合计准备时间。本轮拆开主机捕获、更新、实例化、提交、停止等待和末尾回读。额外对照逐步检查停止 ID 的情况。输入为从 0 递增的 ID，输出 16 个。首个 ID 后恢复生成余下 15 个。stop 组设置停止 ID 0，实际未命中，执行 14 次延迟检查。没有测量提前结束。两组各按 16、128、512 输入轮转，预热各一次，再测各八次。

先用未插桩 ONNX 路径，然后用 Torch 路径分别只计数和开启事件。两种插桩沿用同一个私有执行器，未开启会关闭回放的步骤追踪。两个模型共 288 个测量请求，另有 36 个预热请求。每组的 ID 全部相同，两种插桩每请求均有 15 次捕获及提交，每进程首次实例化一次，之后更新全部成功。未插桩进程只观察输出和客户端时间。顺序固定，不能用三组差值估计导入器开销。

表内为每请求 15 步累计值的中位数，单位毫秒。前两列为未插桩首 ID 至末 ID。后四列来自事件组，图间间隔覆盖 14 处相邻提交。

| 负载 | 输入 | 无停止检查 | 开启检查 | 无检查图内时间 | 无检查图间间隔 | 检查时图间间隔 | 无检查主机更新 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2 | 16 | 19.99 | 20.19 | 19.326 | 0.011 | 0.124 | 0.229 |
| SmolLM2 | 128 | 20.48 | 20.70 | 19.790 | 0.011 | 0.134 | 0.229 |
| SmolLM2 | 512 | 21.80 | 21.96 | 21.052 | 0.011 | 0.132 | 0.224 |
| Qwen3 | 16 | 54.24 | 54.54 | 53.764 | 0.008 | 0.140 | 0.215 |
| Qwen3 | 128 | 54.81 | 55.00 | 54.305 | 0.008 | 0.133 | 0.214 |
| Qwen3 | 512 | 57.48 | 57.57 | 56.941 | 0.008 | 0.130 | 0.219 |

事件跨度包含图内等待，不能解读为 GPU 利用率。CPU 侧停止等待和末尾同步读回都可能包含此前已发射的计算。举例来说，Qwen3 长度 512 开启检查后，停止等待从 0 增至 50.66 ms，末尾回读从 54.28 降到 3.78 ms。两者与 GPU 执行重叠，不能相加求收益。无证据支持仅靠缩短图间空档补齐发布差距。后续比较跨拓扑的整图执行时间、图内依赖和设备资源使用。保留现有停止和状态提交语义。

## 复算与复现

[SmolLM2 原始记录](smol.json.gz)及[Qwen3 原始记录](qwen.json.gz)包含每个请求、生成 ID、计数、微秒分项、宿主和执行器摘要。根目录复算无需 GPU。

```sh
PYTHONPATH=. python3 -B replays/evidence/graph-checkpoint/submit-cost/recheck.py
python3 -B -m unittest replays.benchmarks.test_graph_submit
```

重新采集时在干净 MuxRT 根目录使用与构建环境匹配的 CUDA、Torch 和 ONNX。WORK 为新的临时目录，HOST 为预览宿主，AXONMILL 为源码根目录。指定 NAME 为 smol 或 qwen，MODEL 为对应本地检查点。两次采集可共用编译结果，保留 JSON 后清理临时制品。

```sh
export PYTHONPATH=".:${AXONMILL}"
sh extensions/graph-cuda/build.sh "$WORK/plain"
python3 -B replays/benchmarks/graph_cuda/build_submit_probe.py "$WORK/probe"
python3 -B -m axonmill.compilers.export_decoder "$MODEL" "$WORK/$NAME" --capacity 640 --external-data
python3 -B -m replays.benchmarks.graph_submit "$HOST" "$WORK/plain" "$WORK/probe" "$WORK/$NAME" \
  "replays/evidence/graph-checkpoint/direct-history-suite/$NAME/trials.json.gz" > "$WORK/$NAME.json"
```
