# 回放、融合与独占工作区的交叉验证

2026-12-22，RTX 5060 Ti，驱动 595.112.07，CUDA 13，BF16，容量 640。MuxRT 单流工具来自 49320338 的干净检出，双槽位组包器补入 b3ad5064 的 group.py，宿主与执行器不变。AxonMill b83f2ee 选型，c512672 独立复核组包。优化器只在离线使用。

## 为什么做这组对照

上次 [SDPA 验收](../sdpa-suite/)对应的 32 个候选中，19 个因延迟被排除。SmolLM2 的末行查询回放方案在某轮 16 token 输入时，首 ID 用时中位数从 2.12 ms 增至 2.33 ms。同一轮 512 输入的后续 15 步从 32.75 ms 降至 23.92 ms。首 ID 与解码分别设底线，因此仍被淘汰。原搜索在有跨节点改写时缺少保留种子结构的回放对照。

本轮比较原计划与四个组合。后四者都使用连续历史和逐步 CUDA Graph 回放。seed 保持种子图边界，combined 允许跨节点改写。每种结构都比较按会话分配和装载时预留。复算脚本要求同结构两份计划只差 reserved_session。所有候选均需通过设备检查、输出 ID 和前八名分数检查。筛选与留出输入分开，两次独立导入，各按正反序测量，输入 16、128、512，输出 16，每组七次。

下表为相对本次原计划的最低速度比，取每种来源、面板、长度和顺序的最小值。两列最低值可能来自不同请求。

| 模型 | 结构与分配 | 首 ID | 后续 15 步 | 通过内部筛选 |
|---|---|---:|---:|---|
| SmolLM2 | seed 动态 | 0.948 | 1.133 | 否 |
| SmolLM2 | seed 预留 | 0.922 | 1.132 | 否 |
| SmolLM2 | combined 动态 | 0.981 | 1.196 | 否 |
| SmolLM2 | combined 预留 | 0.967 | 1.200 | 否 |
| Qwen3 | seed 动态 | 0.966 | 1.025 | 否 |
| Qwen3 | seed 预留 | 0.971 | 1.025 | 否 |
| Qwen3 | combined 动态 | 1.038 | 1.082 | 是 |
| Qwen3 | combined 预留 | 1.040 | 1.083 | 是 |

SmolLM2 保留 original。Qwen3 筛选集选中 combined_graph 并通过留出检查，禁止依据留出集另选赢家。工作区预留没有跨负载稳定改善首 ID。测量期间另有 CPU 编译、导出与测试活动，不据细微时差更改默认分配方式。此次没有重新测量 vLLM、SGLang 或冻结题集。不要将内部速度比当作对外提升。

## 双模型服务

为主动覆盖两个不同的预留来源，使用 SmolLM2 的 seed_graph_reserved 和 Qwen3 的 combined_graph_reserved。这两个都是测试候选，均非本轮自动选出的部署。重导出后比对来源摘要，从 trials.json.gz 中取原始计划分别导入 ONNX 和 Torch Export。单流按测量记录绑定 direct_stream。组包前后核对两套原始清单、权重及 worker 文件摘要。构建器先验证原始预留标志，再独立检查双槽位布局。组包副本移除单会话的回放与预留标志，保留来源记录。

每个入口独立启动服务，对照隔离执行，96 个输出 ID 一致。各测试两次队满时取消、拒绝旧会话追加、续写及槽位释放。两入口组包清单摘要相同。2016 MiB 为整组计划预留量。未测量服务吞吐和峰值显存。

## 复核

在 MuxRT 根目录设置 AXONMILL 指向 c512672 源码。无需权重即可复算选型、检查制品记录和回放服务输出。实际权重字节校验需要完整本地部署。

```sh
D=replays/evidence/graph-checkpoint/replay-storage
PYTHONPATH="$AXONMILL" python3 -B "$D/verify.py"
```

重新测量时使用新目录，分别传入两套本地检查点。HOST 为安装版 muxrt，OPT 为独立优化器。

```sh
"$OPT" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" --capacity 640 \
  --attention sdpa --auto-tune --reserve-session --max-session-mib 128 \
  --decode-first --bundle-runtime --audit-weights --save-trials "$TRIALS" --output "$BUNDLE"
```

组包后按[双模型服务流程](../sdpa-service/)运行 graph_group，指定 --decode 15。重新采集时须在对应的工作目录下以 graph_resident.resolve 获取两包的独立参考，按本目录 binding.json 的结构保存。将本脚本与实测服务、选型记录放在一起，运行 verify.py onnx "$GROUP" 或 verify.py pt2 "$GROUP" 完整检查本地部署。文件名应与本目录一致。
