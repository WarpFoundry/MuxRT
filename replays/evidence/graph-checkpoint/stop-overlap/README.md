# 自回归停止条件与图准备

在 RTX 5060 Ti 上使用相同 BF16 权重、部署计划和宿主，分别从 1ee26737 和本次修改构建 CUDA 执行器。以 [独立分支记录](../independent-branches/)恢复 Torch Export 和 ONNX 部署。ONNX 先旧后新，Torch Export 先新后旧。每组每种模式预热 6 条，记录 24 条。仅统计首个 ID 返回后完整生成 15 个 ID 的请求，两个入口合并取中位数。提前停止的请求只核对输出。

| 检查点 | 输入长度 | 完整请求 | 原耗时 ms | 新耗时 ms |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 16 | 16 | 21.598 | 19.224 |
| | 128 | 16 | 21.991 | 19.601 |
| | 512 | 16 | 23.708 | 21.266 |
| Qwen3-0.6B | 16 | 16 | 56.317 | 53.891 |
| | 128 | 14 | 56.831 | 54.472 |
| | 512 | 10 | 60.313 | 57.973 |

表中使用部署声明的 EOS。固定步数无 EOS 的对照变化在 0.22% 以内。该测试只比较 MuxRT 两版，不能替代外部性能或准确率验收。

两个入口和新旧执行器的输出 ID 一致。另对 36 步序列中每个不同 ID 首次出现的位置检查停止行为，分别覆盖 12 和 26 个位置，包括分段请求、命令边界及后续复用。

在仓库根目录运行以下命令，从压缩记录复算。

```sh
python3 -B replays/evidence/graph-checkpoint/stop-overlap/recheck.py
```

重测时用 AxonMill 4813db6 的 restore-decoder-v1 和 94ea4d53 预览宿主恢复两个目录。执行器与恢复目录须在同一文件系统。

```sh
base=replays/evidence/graph-checkpoint
for s in smol qwen; do
  ck="$smol"
  if [ "$s" = qwen ]; then ck="$qwen"; fi
  "$verifier" restore-decoder-v1 --muxrt "$host" --optimizer "$optimizer" \
    --checkpoint "$ck" --capacity 640 --trials "$base/independent-branches/$s" --output "$work/$s"
done
PYTHONPATH=. python3 -B "$base/stop-overlap/replay.py" "$host" "$old" "$new" "$work" "$smol" "$qwen"
```
