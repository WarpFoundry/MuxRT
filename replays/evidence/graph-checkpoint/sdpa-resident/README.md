# 从实测图恢复到同卡交错执行

2026-12-22，RTX 5060 Ti，CUDA 13。运行时和导入工具来自 MuxRT b30b8cb6 的干净检出，使用 compute_80。离线实验程序更新到同一版本的加载接口，用 sm_120 编译。AxonMill f6e277b。目标是验证[借鉴策略](../../../../docs/hyperflare-adoption.md)中的重建、会话隔离与预算，未启动第三方引擎。

两个本地 BF16 检查点分别以 SDPA 导出，容量 640，无量化、剪枝或投机。离线各比较 16 个候选，两个独立测量记录均含筛选、留出和正反序，每组七次。SmolLM2-135M-Instruct 保留 original，Qwen3-0.6B 选出 terminal_query_graph。重新导出恢复的两个源摘要与初次保存的一致。两次构建的权重审计文件逐字节相同，分别验证 272、311 项参数。与[历史 eager 记录](../text-checks/)相比，两套权重摘要不变，逻辑图摘要均变化。

每个入口单独运行，输入 ID 1024 至 1087，输出 16 个 ID。两种预算各按独立、共用、共用、独立进程运行。每组预热四对后测八对，轮换先后顺序，每组另各取消两个模型一次。首步后先尝试重复占用同一槽位，确认被拒绝，再取消其中一个请求。128 对测量与 32 次取消后的幸存输出全部匹配各自隔离参考。两入口参考 ID 也相同。

| 进程与预算 | ONNX 驱动报告合计 MiB | Torch Export 驱动报告合计 MiB |
|---|---:|---:|
| 独立进程 | 2020 | 2020 |
| 共用进程，保持总预算 | 2018 | 2018 |
| 共用进程，减去一份 192 MiB 上下文预算 | 1826 | 1826 |

减少 194 MiB 包含主动调整的预算。共用进程保持原预算只减少 2 MiB。ONNX 通过两种预算下的成对速度比较，Torch Export 在完整预算的第二组两模型预填充均有退步。两个入口分时测量，不能归因为导入格式。保留实验选项。以上是固定池回执与串行交错执行，未验证真实并发服务、设备传输故障、共享 KV、冻结题集或对外性能。

## 复核

从 MuxRT 根目录以 AXON 指向对应 AxonMill 源码。脚本从保存的记录复算选型、核对部署摘要、取消结果、显存回执与逐 ID 输出。重新验证原始权重需要本地检查点。

```sh
D=replays/evidence/graph-checkpoint/sdpa-resident
PYTHONPATH="$AXON" python3 -B "$D/recheck.py"
```

重新采集使用[共驻实验](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md)的 resident.cu 编译命令。HOST 为解包后的 bin/muxrt，OPT 为独立优化器，WORK 是空目录。SMOL 和 QWEN 指向各自的检查点。不同机器或重建工具后选择可能不同。

```sh
for name in smol qwen; do
  ck="$SMOL"
  if [ "$name" = qwen ]; then ck="$QWEN"; fi
  "$OPT" decoder-v1 --muxrt "$HOST" --checkpoint "$ck" --capacity 640 \
    --attention sdpa --auto-tune --max-session-mib 128 --decode-first --bundle-runtime \
    --audit-weights --save-trials "$WORK/trials/$name" --output "$WORK/bundles/$name"
  "$OPT" restore-decoder-v1 --muxrt "$HOST" --optimizer "$OPT" --checkpoint "$ck" \
    --capacity 640 --trials "$WORK/trials/$name" --output "$WORK/pairs/$name"
  cmp "$WORK/bundles/$name/weight-audit.json" "$WORK/pairs/$name/weight-audit.json"
done
for origin in onnx pt2; do
  for mode in plain reduced; do
    flag=
    if [ "$mode" = reduced ]; then flag=--share-context; fi
    python3 -B -m replays.benchmarks.graph_resident "$HOST" "$WORK/resident" \
      "$WORK/pairs/smol/$origin" "$WORK/pairs/qwen/$origin" --length 64 --decode 15 \
      --pairs 8 $flag > "$WORK/$origin-$mode.json"
  done
done
```
