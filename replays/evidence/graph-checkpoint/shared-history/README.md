# 多个注意力层读取同一份历史

2026-12-22，RTX 5060 Ti。使用[固定测试定义](../../../../builders/graph/check_shared_history.py)和随机种子 13。开发图 SharedHistory 先计算注意力，再把残差结果投影成下一层查询，两次读取共享 K 和 V。最初 MuxRT 拒绝共享转置，AxonMill 也要求每个头转置只有一个使用者。修正后固定 MuxRT 629372e0 与 AxonMill 2be7efa 的前端和规划器，再构造 ForkJoin。两条并行分支只共享 K，各自持有不同的 V，合流后的第三次查询复用首条分支的 K 和 V。没有为第二张图改写前端、计划或原生代码。

## 历史结果与原始失败

[机器记录](result.json)包含两种来源各自的图、权重和计划摘要，完整生成 ID、首次分歧分数、并发解码宽度及会话归属。每份 Torch Export 由 AxonMill standard_onnx 另存为标准 ONNX，权重使用外部文件。MuxRT 分别读取两份输入并写出逻辑图与设备能力。AxonMill 对每个入口独立导出计划，MuxRT 使用同一份 2b25b545 预览宿主和 CUDA 执行器验证部署。此实验只覆盖导出的 ONNX，未单独手写 ONNX。

| 拓扑 | 节点数 | 历史生产者 | 原生增量与全量最大分差 | PyTorch 贪心序列 |
|---|---:|---|---:|---|
| SharedHistory | 9 | n1、n2 | 0 | 两组均相同 |
| ForkJoin | 11 | n1、n2、n3 | 0 | 长度 3 的提示词产生差异 |

每个入口使用长度 3 和 33 的提示词，分别生成 33 和 8 个 token。用原生生成序列补齐到固定容量，因果全量前向只比较有效位置。每个位置再用同一段历史做 PyTorch BF16 前向。另行保留自由生成序列。直接流与共享服务逐项比较输出分数，检查跨页续写和非法输入。三会话、两路合批的部署还会取消会话 1、以会话 3 复用名额，并发恢复另外两个会话，最后确认全部释放。

ForkJoin 在提示词 3、6、9 后共同生成 43，随后原生 token 2 和 3 的分数都是 0.921875。PyTorch 这两项分别为 0.91796875 和 0.921875。两个入口都在该位置产生同一差异。固定原生历史逐步对照时仅该位置首选不同。全量与增量一致不能证明与上游完全一致，差异来源仍需逐节点对照。当前不通过严格 token 一致性检查，不据此判断真实检查点的准确率或性能。

在能导入 torch、onnx 的环境中运行，HOST 和 WORKER 指向预览包中的 bin/muxrt 和 libexec/muxrt-graph/worker，TOOLS 指向 AxonMill 的 axonmill/compilers。命令先输出 JSON，再以非零状态报告严格一致性失败。临时模型与权重由测试自动清理。

```sh
python3 -B -m builders.graph.check_shared_history "$HOST" "$WORKER" "$TOOLS" > result.json
```

## 逐节点定位

[分支图诊断](ForkJoin-nodes.json.gz)和[串行图诊断](SharedHistory-nodes.json.gz)均保存同一组长度 3、4、33 的前缀。固定权重、原始图、贪心预测和输入，各自对照 Torch Export 与 ONNX。为捕获张量，使用 2b25b545 源码单独编译插桩执行器，禁止录图、融合和省略中间位置的分数。每个前缀只执行一次预填充。两种入口的原生张量流摘要逐图完全相同。另用 028273fb 的干净 CUDA 源码重做分支图 ONNX 路径，结果与前一份张量流逐字节相同。插桩执行器与原始发布二进制不同，采集时复核了每条原生预测。

AxonMill 在 CUDA 上执行两种比较。完整的 Torch 计算保留上游误差，局部计算逐节点使用 MuxRT 实际输入。对于生成分歧前的共同历史 `[3,6,9,43]`，前四个节点完全一致，首次不同的是 n4。下表按输出元素计数。

| 节点 | 使用原生输入时与 Torch SDPA 不同 | 最大绝对差 | 使用原生输入时与显式 BF16 步骤不同 |
|---|---:|---:|---:|
| n4，第一条分支 | 93 | 0.00390625 | 0 |
| n6，第二条分支 | 72 | 0.0078125 | 0 |
| n8，合流后的查询 | 86 | 0.00390625 | 0 |

全部六组图与前缀组合中，只有注意力出现局部误差。原生输出与显式分步计算一致。后者在点积、缩放后和概率写回时使用 BF16。该对照无法单独确定哪一次舍入导致最终平分。当前通用图将标准 SDPA 和显式分步注意力归入同一执行语义。后续应保留源图要求的数值行为，不能通过改用分步参考或修改平分规则判定通过。严格 token 验收仍然失败。

### 重做诊断

使用同一虚拟环境，工作目录为 MuxRT 根目录，配置好 nvcc、CUDA 和 nlohmann/json 头文件。以下命令以分支图为例。将 MODEL 改为 SharedHistory 可复测另一张图。HOST 指向预览版宿主，AXONMILL 指向 AxonMill 源码。操作会在临时目录产生原始张量。

```sh
export MODEL=ForkJoin
export D="$(mktemp -d)"
python3 -B - <<'PY'
import gzip, json, os, torch
from pathlib import Path
from builders.graph import check_shared_history as fixtures
name, d = os.environ["MODEL"], Path(os.environ["D"])
path = Path("replays/evidence/graph-checkpoint/shared-history") / (name+"-nodes.json.gz")
(d/"cases.json").write_text(json.dumps(json.loads(gzip.decompress(path.read_bytes()))["inputs"]))
torch.manual_seed(13)
model = getattr(fixtures, name)().eval().bfloat16()
torch.export.save(torch.export.export(model, (torch.arange(64),)), d/"decoder.pt2")
PY
tools="$AXONMILL/axonmill/compilers"
python3 -B "$tools/standard_onnx.py" "$D/decoder.pt2" "$D/decoder.onnx" --external-data
python3 -B -m replays.benchmarks.graph_intermediates "$HOST" "$D/decoder.pt2" "$tools/prefix.py" \
  "$D/cases.json" "$D/trace" --select token_cases --onnx "$D/decoder.onnx"
PYTHONPATH="$AXONMILL" python3 -B -m axonmill.compilers.node_error "$D/decoder.pt2" "$D/trace" --compare-eager
```

去掉 `--onnx` 及其参数并换用新的输出目录，可采集直接 Torch 入口。对照依赖同一逻辑图和权重摘要，检查在编译执行器之前完成。

## 区分计算语义后的复测

[复测原始结果](sdpa.json.gz)保留原提示、种子、权重及预览宿主。将上面的 WORKER 换为当前源码编译的 graph-cuda 执行器，TOOLS 指向新版 AxonMill，输出改存 sdpa.json。命令返回 0。两张图各自的 Torch 和 ONNX 入口生成相同的逻辑图、权重及计划摘要。与旧记录相比权重摘要不变，图摘要改变。

每张图每个入口的 33 和 8 个贪心 token 均与 PyTorch 一致，相同历史下的首选差异为空。原生增量对全量最大分差为 0，对 PyTorch 最大分差为 0.0078125。标准 SDPA 保留 FP32 分数及归一化分母，未归一化的指数转 BF16 后参与值矩阵乘，累加结果再除以分母。此处没有承诺所有框架及设备逐位一致。

另以头宽 8、16 的显式分步 BF16 图核对两入口身份和原生 run、stream 回放，误差均为 0。旧执行器拒绝 causal_sdpa，换用旧图摘要的计划被拒绝。以上为兼容性检查，不能替代真实模型质量和服务性能验收。
