# 解码图内分支的时间重叠与实际收益

2026-12-22，单张 RTX 5060 Ti，CUDA 13。MuxRT 28b6a2e0 的干净源码和 2b25b545 预览宿主，AxonMill 4a5dc60。沿用[逐步提交实验](../submit-cost/)中的两个 BF16 检查点、容量 640、相同计划和请求边界。只改变解码录图时是否允许独立分支并行。两边都保留逐步录图、更新、启动和相同的计算实现。未加载其他推理引擎。

## 观察

AxonMill 为每个模型、图入口、长度独立采集一次 CUPTI 活动。预热一次后测四次。普通分析器要求串行发射，无法对这类图按时间顺序逐个绑定投影。新诊断逐步对区间求并集，包括嵌套和三路重叠。下表为 15 步每请求均值，单位毫秒。

| 负载 | 输入 | 来源 | 内核时长之和 | 内核时间并集 | 至少两条记录重叠 | 阶段跨度 |
|---|---:|---|---:|---:|---:|---:|
| SmolLM2 | 16 | ONNX | 21.391 | 19.221 | 2.167 | 19.781 |
| SmolLM2 | 16 | Torch | 21.425 | 19.250 | 2.172 | 19.812 |
| SmolLM2 | 512 | ONNX | 23.271 | 21.075 | 2.192 | 21.627 |
| SmolLM2 | 512 | Torch | 23.233 | 21.046 | 2.183 | 21.627 |
| Qwen3 | 16 | ONNX | 61.251 | 53.807 | 7.444 | 54.351 |
| Qwen3 | 16 | Torch | 61.247 | 53.794 | 7.454 | 54.341 |
| Qwen3 | 512 | ONNX | 64.402 | 56.949 | 7.453 | 57.501 |
| Qwen3 | 512 | Torch | 64.420 | 56.968 | 7.452 | 57.519 |

两个负载的记录峰值分别为三路和两路。存在依赖关系的采样内核也有微小的时间戳交叠。记录重叠只能帮助分析时间分布，无法独立证明并行度、SM 利用率或节省的时间。阶段跨度包含步间空档，不含客户端开销。

## 未插桩对照

每个进程按 16、512 轮转，各预热四次、测量八次。ONNX 先串行后生产版，Torch 顺序相反。共 128 个正式测量请求，64 个预热请求，所有生成 ID 都与两种入口的采集结果一致。下表给出从收到首个 ID 到收到其余 15 个 ID 的中位毫秒数。节省比例为两组中位数之差除以串行中位数。

| 负载 | 输入 | 来源 | 强制串行 | 现有分支调度 | 节省 |
|---|---:|---|---:|---:|---:|
| SmolLM2 | 16 | ONNX | 22.590 | 19.836 | 12.19% |
| SmolLM2 | 512 | ONNX | 24.343 | 21.638 | 11.11% |
| SmolLM2 | 16 | Torch | 22.672 | 19.959 | 11.97% |
| SmolLM2 | 512 | Torch | 24.411 | 21.566 | 11.65% |
| Qwen3 | 16 | ONNX | 55.956 | 54.537 | 2.54% |
| Qwen3 | 512 | ONNX | 59.239 | 57.772 | 2.48% |
| Qwen3 | 16 | Torch | 57.413 | 54.524 | 5.03% |
| Qwen3 | 512 | Torch | 60.714 | 57.861 | 4.70% |

[重新打包后完整复测](repeat/)再次采集八份报告并重复相同数量的请求。SmolLM2 节省 10.13%–11.75%，Qwen3 节省 2.18%–2.59%。两轮制品摘要和生成序列一致。首轮 Qwen3 的 4.70%–5.03% 未稳定复现。

Qwen3 的重叠时间更长，相对收益更小，且不同运行顺序的幅度有差异。保留现有分支调度。AxonMill 仍须用未插桩的整图结果选计划，禁止按重叠时长直接排名。此处测量现有能力相对人工关闭分支的收益，不计作新版本性能提升。未复验真实题集或外部引擎。

## 复算与采集

[SmolLM2](smol.json.gz) 和 [Qwen3](qwen.json.gz) 包含八份聚合分析报告、文件摘要与客户端逐次测量。原始 CUPTI 文本随临时目录清理。从 MuxRT 根目录运行下列命令校验报告中各项时间关系、部署身份、输出和速度比。

```sh
D=replays/evidence/graph-checkpoint/branch-activity
PYTHONPATH=. python3 -B "$D/compare.py"
```

重新采集时使用干净检出。WORK 为有足够空间的临时目录，按[逐步提交实验](../submit-cost/)将两个模型分别导出至 WORK 下的 smol 与 qwen 目录，解包原宿主至 WORK/bin。按 AxonMill 的 docs/prefix-plan.md 编译 activity.so 至 WORK 根目录。控制组仅在私有副本将独立分支判断替换为 false。两套执行器均使用默认 compute_80。完成后仅需保留 WORK 根目录下两份 json.gz 文件。

```sh
export PYTHONPATH=".:${AXONMILL}"
sh extensions/graph-cuda/build.sh "$WORK/worker"
mkdir -p "$WORK/control/extensions"
cp -r extensions/graph-cuda "$WORK/control/extensions/"
ln -s "$PWD/src" "$WORK/control/src"
sed -i 's/bool branch=step.edges.before(inst.op,inst.args,f,spec,dst);/bool branch=false;/' "$WORK/control/extensions/graph-cuda/worker.cu"
grep -q 'bool branch=false;' "$WORK/control/extensions/graph-cuda/worker.cu" || exit 1
(cd "$WORK/control" && sh extensions/graph-cuda/build.sh "$WORK/serial")
python3 -B "$D/prepare.py" "$WORK"
python3 -B "$D/compare.py" "$WORK"
```
