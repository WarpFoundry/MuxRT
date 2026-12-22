# 自回归整图方案的独立文本检查

使用 MuxRT 2b25b545 构建脚本、5fa2f8d6 执行器和 AxonMill 0c9b0e9。单卡 RTX 5060 Ti，BF16，容量 640。每套检查点独立编码相同的 8 条未标注文本。ONNX 和 Torch Export 分别实测，文本检查在计时外执行。

| 检查点 | 方案数（含原始） | 选中方案 | 首 token 加速比 | 解码加速比 |
|---|---:|---|---:|---:|
| SmolLM2-135M-Instruct | 28 | calibrated_terminal_graph | 1.078 | 1.265 |
| Qwen3-0.6B | 16 | terminal_graph | 1.057 | 1.086 |

加速比来自 policy.json 中选中方案的 holdout，分母为选中方案耗时，分子为同次构建的原始图耗时。没有与其他预览包或外部引擎比较。所有候选在这 8 条文本上的首 token 都与原始图一致，因此这组文本未淘汰任何方案。两套最终部署的 16 个首 token 全部复现。不能据此判断逐题准确率。

使用本机预览包和导出环境，HOST 指向解压后的 bin/muxrt，OPTIMIZER 指向对应的 axonmill，AXON 指向 AxonMill 源码目录。SMOL 和 QWEN 指向两个检查点。离线复算需要 tokenizers 和两套 tokenizer.json。

```sh
D=replays/evidence/graph-checkpoint/text-checks
PYTHONPATH="$AXON" python3 -B "$D/recheck.py" "$HOST" "$OPTIMIZER" "$SMOL" "$QWEN"
```

重新构建时使用新目录 WORK。复测的耗时和选中方案可能变化。将同次构建的五份 JSON 报告放在对应的 smol 和 qwen 子目录，与 recheck.py 和 texts.json 同级。脚本接受原始或 gzip 格式。将 WORK 追加为脚本最后一个参数可额外验证对应部署的输出。

```sh
for s in smol qwen; do
  ck="$SMOL"
  if [ "$s" = qwen ]; then ck="$QWEN"; fi
  "$(dirname "$HOST")/muxrt-build-decoder" "$OPTIMIZER" "$ck" "$WORK/$s" \
    --auto-tune 128 --decode-first --event-trials --check-texts "$D/texts.json" \
    --save-trials "$WORK/$s-trials"
done
```
