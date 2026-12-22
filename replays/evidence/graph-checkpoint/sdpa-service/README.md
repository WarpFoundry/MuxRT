# SDPA 双模型服务验收

2026-12-22，RTX 5060 Ti，CUDA 13。沿用[共驻实验](../sdpa-resident/)的两套 BF16 图、单流候选和实际权重。使用原始构建器 b30b8cb6 和 AxonMill f6e277b 重建源包，核对历史工具摘要后才恢复计划。服务和组包工具使用 108bb1b0 加 68711618、390b6fd4 的实现，版本字符串为 108bb1b0，独立验收使用 AxonMill 9e5e9bd。两次从不同目录构建的修订版运行时逐字节一致。旧版包含源码路径，同源码换目录会改变二进制摘要。

每种图来源分别从两份独立导入构建一个双模型部署，使用原生服务套接字。两组输入分别为从 1024 开始的 32、64 个连续 ID，生成 16 个 ID。每个入口先核对四个并发请求，再核对两个跨任务请求的调度轮次交错。每个入口 96 个输出 ID 全部与独立运行一致，两种图来源的映射摘要不同，组包清单相同。2016 MiB 为计划预留，未测量峰值。

单会话流配置只保留在成员来源记录。Qwen3 的单会话 CUDA Graph 回放在双槽位包中关闭。构建器分别检查原计划和双槽位计划，独立检查器还原原始标记以复算来源摘要。SmolLM2 的原计划没有此标记。组包服务性能需要单独测试。

每个入口另做两次取消实验。两任务各停在首 ID 之后，第三个请求由服务确认接收，此时资源表仍仅含两个原会话。依次测试取消不同任务，排队请求接替已释放槽位。对旧 ID 追加输入均返回 unknown session，两个当前会话仍保持所有权，并行续写的结果均与独立执行一致。结束后会话所有者列表为空。该实验不覆盖 GPU 正在写入时强制中断或进程崩溃。

## 复核

历史记录可离线复算。原始权重及可执行文件的字节检查仅在带本地部署的完整复跑中执行。

```sh
D=replays/evidence/graph-checkpoint/sdpa-service
PYTHONPATH="$AXONMILL" python3 -B "$D/recheck.py"
```

使用本地已恢复的源包复跑时，PAIRS 下应有 smol、qwen 两个目录，各自包含 onnx、pt2。HOST 指向新宿主，WORK 指向空目录。切换工具版本时应重新测量并保留配套的共驻实验记录。

```sh
R=replays/evidence/graph-checkpoint/sdpa-resident
for f in onnx pt2; do
  A="$PAIRS/smol/$f"
  B="$PAIRS/qwen/$f"
  G="$WORK/group-$f"
  "$HOST" import --graph --group "$A" "$B" "$G" --tasks small large
  python3 -B -m replays.benchmarks.graph_group "$HOST" "$G" "$A" "$B" --decode 15 > "$WORK/$f.json"
  PYTHONPATH="$AXONMILL" python3 -B -m axonmill.compilers.check_resident \
    "$R/$f-plain.json.gz" "$R/$f-reduced.json.gz" "$G" "$WORK/$f.json" --require-slots
done
```
