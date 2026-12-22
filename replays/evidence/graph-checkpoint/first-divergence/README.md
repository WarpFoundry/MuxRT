# 双入口首次分歧回放

2026-12-22，RTX 5060 Ti。AxonMill 492f230 在[已冻结的两组外部对照](../text-suite/)上分别计算每个对照与 MuxRT 首次产生不同 token 的位置。冻结的生成结果有 24 条测量请求，每个检查点分别与两个引擎对照。选择题每个检查点各 384 条。表中按对照分别计数，同一条请求可能出现两次。

| 检查点 | 对照 | 选择题答案不同 | 对照答对而 MuxRT 答错 | 生成首步不同 | 生成首次在解码不同 |
|---|---|---:|---:|---:|---:|
| SmolLM2 | vLLM | 7 | 0 | 2 | 5 |
| SmolLM2 | SGLang | 9 | 1 | 2 | 7 |
| Qwen3 | vLLM | 23 | 2 | 1 | 6 |
| Qwen3 | SGLang | 19 | 1 | 1 | 3 |

[离线结果](suite.json.gz)去掉各工作负载的 divergence 和顶层 plan_coverage 后与原 suite.json 等价。计划覆盖估计与原 coverage.json 相同。原始验收仍未通过。

本机恢复两套已测计划，在 ONNX 和 Torch Export 各自部署上实际回放。核对宿主、执行器、检查点、图、计划和输入摘要。以首次不同的 token 为界，先重放原生轨迹，再以提示词加共同生成前缀重新预填充，比较同一位置。位置从 0 开始，consumed 不含刚采样的 token。记录的分数为 MuxRT 的原生输出，未采集对照引擎分数。诊断在计时之外执行。

- [SmolLM2](smol.json) 和 [Qwen3](qwen.json) 的两个入口在 58 个选择题比较项和 27 个生成比较项上前两名 ID 与分数均一致。21 个解码分歧处的增量与重算前两名也一致。6 个首步分歧处只重复了预填充。
- 4 个答错项中，8948 和 715 的前两名并列，6828 和 8439 的分差分别为 1.25、0.125。正确答案都排第二。没有修改并列选择规则。
- 以上结果仅定位可观察到的首次输出差异。两个前端可能共享同一个数值误差。无法由此排除内部状态误差或判断对照引擎的舍入行为。

## 输入长度与导出控制实验

对[SmolLM2](smol-control.json.gz)和[Qwen3](qwen-control.json.gz)各 384 题执行原始 BF16 模型前向，再在末尾补零到 640 个 token，对比相同长度下原模型与重新加载的 Torch Export 图在最后一个有效位置的全词表分数。重新导出的 PT2 用恢复回执核对 ONNX 摘要、原生清单和权重。控制实验包含旧的三方共同前缀摘要，逐对首次生成差异以 suite.json.gz 为准。

| 检查点 | 原模型变更输入长度后首选 ID 改变 | 同长度原模型与 PT2 分数不同的题数 | 同长度原模型与 PT2 首选 ID 不同 | PT2 与原生部署首选 ID 不同 |
|---|---:|---:|---:|---:|
| SmolLM2 | 9 | 0 | 0 | 5 |
| Qwen3 | 22 | 1 | 0 | 13 |

Qwen3 第 138 行（从零计）有 136168 个分数变化，最大绝对差为 0.40625，首选 ID 未变。四道对照答对而 MuxRT 答错的题中，未补零的原模型均与 MuxRT 同选。补零后的原模型和 PT2 都在 8948 和 8439 上改为正确答案，另两题仍答错。输入形状对结果有影响，现有数据不能把四道题归因为同一处引擎错误。后续比较应显式区分有效长度、实际计算行数和固定导出容量，保持原验收门槛。

## 复现

在 MuxRT 根目录运行。HOST 和 OPTIMIZER 来自 2b25b545 预览，AXONMILL 指向优化器源码目录，VERIFIER 使用 AxonMill 492f230 的 decoder-only 工具，PANEL 指向原冻结问题，QWEN 与 SMOL 指向对应检查点。WORK 指向本次独占的空临时目录。需要能运行图导出和 CUDA 的 Python 环境。

```bash
D=replays/evidence/graph-checkpoint
S="$D/text-suite"
rc=0
"$VERIFIER" check-decoder-suite-v1 --plan-coverage \
  --workload smol "$S/smol/labels.json.gz" "$S/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$S/qwen" \
  > "$WORK/suite.json" || rc=$?
test "$rc" = 1
gzip -dc "$D/first-divergence/suite.json.gz" | cmp - "$WORK/suite.json"
python3 -B -m replays.benchmarks.graph_panel "$PANEL" "$QWEN" "$SMOL" "$WORK/converted"
for name in smol qwen; do
  label_file=replays/evidence/agent-mix/channel/labels.json.gz
  source="$QWEN"
  panel="$PANEL"
  labels=()
  if test "$name" = smol; then
    label_file="$S/smol/labels.json.gz"
    source="$SMOL"
    panel="$WORK/converted/panel.json"
    labels=(--converted-labels "$WORK/converted/labels.json.gz")
  fi
  "$VERIFIER" restore-decoder-v1 --muxrt "$HOST" --optimizer "$OPTIMIZER" \
    --checkpoint "$source" --capacity 640 --trials "$D/text-checks/$name" --output "$WORK/$name"
  python3 -B -m replays.benchmarks.graph_divergence "$HOST" "$WORK/$name" "$source" \
    "$panel" "$WORK/suite.json" "$name" "${labels[@]}" > "$WORK/$name.json"
  PYTHONPATH="$AXONMILL" python3 -B -m axonmill.compilers.decoder_drift "$label_file" \
    "$S/$name"/{vllm,sglang}-{answers,perf}.json.gz --replay "$source" "$panel" --full-panel \
    --exports "$WORK/$name/exports" --pair-receipt "$WORK/$name/pair.json" > "$WORK/$name-control.json"
done
```
