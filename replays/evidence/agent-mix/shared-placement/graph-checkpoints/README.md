# 同卡持续竞争下 CUDA 图的让出位置

宿主 `bfc473e4`，RTX 5060 Ti，两个模型均为原始 BF16 权重、BF16 KV 和完整归约。沿用[自动解码回放](../decode-auto/README.md)的 7100 MiB 双常驻配置。两组都使用 24 ms 时间片、后台自动解码和协作让出。旧执行器 `8b1365e0` 在中点让出，新执行器 `016c743f` 启用四段。只在接到让出信号时才保存会话，额外的图启动和同步则在每步都会发生。该对照用于隔离分段的影响，不能证明相对默认单步的增益。

每方向按旧、新、新、旧重新启动并预热，固定发送 8 秒，随后排空。前台每 80 ms 发送一个有 50 ms 时限的流式请求，每条生成 3 个 token。后台每批 4 条，每条生成 65 个 token。两个后台模型发批间隔分别为 240 和 560 ms。以客户端在窗口内收到的完整后台请求计数，未完成的请求不折算为产出。

## 关闭跟踪

[客户端记录](service.json.gz)各延迟列为 P95 / P99，单位 ms。排空时间从窗口结束开始计算。800 个前台请求均未超时，采样显存峰值均为 6396 MiB。

| 后台 | 分段数 | 首次派发 | 首 token | token 间隔 | 后台完成请求 | 有效 token | 排空 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 2 | 2.189/3.040 | 12.223/14.323 | 9.109/9.280 | 88 | 5720 | 2768.58 |
| Qwen3-0.6B | 4 | 1.365/2.066 | 11.570/13.762 | 9.127/9.534 | 84 | 5460 | 2854.24 |
| Qwen3-0.6B | 4 | 1.437/1.590 | 11.664/12.604 | 9.113/9.220 | 88 | 5720 | 2836.88 |
| Qwen3-0.6B | 2 | 2.058/2.306 | 12.215/12.870 | 9.123/9.356 | 88 | 5720 | 2792.46 |
| SmolLM2-1.7B-Instruct | 2 | 4.783/4.944 | 9.159/9.752 | 3.892/4.399 | 44 | 2860 | 2346.54 |
| SmolLM2-1.7B-Instruct | 4 | 2.367/2.927 | 6.948/9.271 | 3.828/4.774 | 44 | 2860 | 2337.43 |
| SmolLM2-1.7B-Instruct | 4 | 2.309/2.696 | 6.897/7.030 | 3.788/4.823 | 44 | 2860 | 2337.55 |
| SmolLM2-1.7B-Instruct | 2 | 4.398/4.895 | 8.992/9.226 | 3.876/4.662 | 44 | 2860 | 2277.81 |

四段的前台派发和首 token P95 在两个方向都降低。SmolLM2 后台时，前台 token 间隔 P99 在两轮都上升，后台完成量持平。Qwen3 后台时，一轮减少四条请求，另一轮持平，排空更慢。两次重复不能证明长期收益。保持两段默认值。

## 核对让出与恢复

[独立跟踪记录](trace.json.gz)保留每次解码暂停对应的回执位置和已完成层数。每组两轮合计，按会话计数，四个会话同批暂停记四次。

| 后台 | 两段的中点 | 四段的第一个边界 | 四段的中点 | 四段的最后一个边界 |
|---|---:|---:|---:|---:|
| Qwen3（28 层） | 300 | 148 | 152 | 168 |
| SmolLM2（24 层） | 364 | 160 | 184 | 188 |

两组均按层数在预期位置让出，暂停后继续相同 token 时层数须递增。逐会话核验每次 KV 提交和最终输出。跟踪开关、执行器版本和运行顺序都未改变输出。24 ms 是软预算。按后台每批第一个会话统计，旧版 Qwen3 一轮为 24.46 ms，四段 SmolLM2 两轮分别出现 24.06 和 25.98 ms 的步骤。不能据此前台时限达标推断每个后台步骤均在预算内。

独立 CUDA 测试覆盖奇数层、重新播放、非法恢复位置和捕获范围变化。两个模型均通过两段和四段的工作进程测试，覆盖连续暂停、取消、槽位复用和逆序恢复。测试前后 Qwen3 固定池用量为 1730210336 字节，SmolLM2 为 4379997216 字节。

## 复核

在仓库根目录运行。HOST 为 release 宿主，OLD 和 NEW 为上述两个版本的 CUDA 工作进程。CATALOG 为同一份本地双模型部署清单，包含可读取的 config.json。执行独立恢复测试前，将清单中的 worker 路径与摘要更新为 NEW，得到 NEW_CATALOG。

```sh
T=replays/benchmarks/native_stock
D=replays/evidence/agent-mix/shared-placement/graph-checkpoints
python "$T/graph_checkpoints.py" "$D/service.json.gz" "$D/trace.json.gz"
python "$T/test_graph_checkpoints.py"

work=$(mktemp -d)
native=src/plugins/devices/cuda/native
nvcc -std=c++17 -arch=native -O2 --default-stream per-thread -I"$native/include" "$native/tests/graph_checkpoints.cu" -o "$work/check"
"$work/check"
for parts in 2 4; do
  MUXRT_CUDA_GRAPH_SEGMENTS="$parts" python extensions/dense-cuda/tests/decode_handoff.py "$NEW_CATALOG"
done

export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1 MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
export MUXRT_CUDA_GRAPH_SEGMENTS=4
unset MUXRT_MEASURE_WORKER_STEPS
python "$T/decode_load.py" "$work/service.gz" --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$CATALOG"
python "$T/decode_load.py" "$work/trace.gz" --trace --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$CATALOG"
python "$T/graph_checkpoints.py" "$work/service.gz" "$work/trace.gz"
```
