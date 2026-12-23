# 拆分历史布局、图回放与工作区预留

2026-12-22。RTX 5060 Ti，驱动 595.112.07，BF16，SDPA，容量 640。独立构建 MuxRT b0543edc 的单卡自回归宿主与图构建器，AxonMill b6a2621 生成候选。两份原始检查点各导出 ONNX 和 Torch Export，按 ONNX 规划并独立验证 Torch Export，两个入口均参与计时。每次输出 16 个 ID，输入长度分别为 16、128、512。无剪枝、无投机。每一阶段的测量都包括筛选和留出两块面板、正反两种执行顺序和两份独立导入，每个长度七次采样。

[前一组试验](../replay-storage/)仅在原图之外测量四个回放方案。它无法辨别连续 KV 寻址与图回放各自的影响。这里补足直接执行对照，保留原有独立阶段底线和留出规则。行内向右每次只打开一个开关。两行同列比较跨节点改写的整体影响。

| 结构 | 分页直接执行 | 连续直接执行 | 连续回放 | 连续回放与工作区预留 |
|---|---|---|---|---|
| 种子图 | original | contiguous | seed_graph | seed_graph_reserved |
| 跨节点改写 | combined | combined_contiguous | combined_graph | combined_graph_reserved |

## 复现

在对应版本的两个仓库中分别构建运行时、图构建器和离线规划器。下列命令对两个检查点分别执行，输出目录独立。运行复算时把 AxonMill 仓库根目录加入 PYTHONPATH。保留 sources.json，将 trials、policy、run-0、run-1 四份 JSON 的原始字节用 gzip 压缩。服务或外部引擎数据不参与本次选型。

```sh
"$OPT" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" --capacity 640 \
  --attention sdpa --auto-tune --reserve-session --max-session-mib 128 \
  --decode-first --bundle-runtime --audit-weights --save-trials "$TRIALS" --output "$BUNDLE"
python3 -B replays/evidence/graph-checkpoint/layout-replay/verify.py
```

[复算脚本](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/layout-replay/verify.py)先从两个原始报告重放选型，校验输入格式、逻辑图、权重、执行器和入选计划，再比对八份计划的字段差异。相邻两列在同一来源、面板、顺序和长度内取七次中位数之比。每对共 24 个比值。表中速度比大于 1 表示右侧更快。相邻比值用于解释差异，不参与选型。首 ID 包括预填充及首个输出，后续 15 步合计单独计时。

## 结果

以下各项为后续 15 步的最低速度比和中位速度比。每格对应 24 组匹配观察。工作区预留只在连续回放上测试。

| 检查点和结构 | 分页改连续 | 直接改回放 | 动态改预留 |
|---|---|---|---|
| SmolLM2 种子 | 1.022 / 1.085 | 1.088 / 1.103 | 0.993 / 1.000 |
| SmolLM2 跨节点 | 1.032 / 1.094 | 1.067 / 1.079 | 0.994 / 0.999 |
| Qwen3 种子 | 1.004 / 1.007 | 1.020 / 1.025 | 0.998 / 1.000 |
| Qwen3 跨节点 | 1.001 / 1.007 | 1.025 / 1.030 | 0.997 / 1.000 |

四行的回放对照在 96 组解码观察中均加速。相同对照的首 ID 速度比中位数在 0.998 至 1.004 之间，四行各自的最低比值均小于 1。工作区预留没有稳定的额外解码收益。保留预留选项，不将其设为默认。

两组筛选都选中 combined_graph。相对 original 的最低速度比如下。

| 检查点 | 首 ID | 后续 15 步 | 最终交付 |
|---|---:|---:|---|
| SmolLM2-135M-Instruct | 0.9993 | 1.1990 | original |
| Qwen3-0.6B | 1.0534 | 1.0829 | combined_graph |

SmolLM2 留出面板出现首 ID 退步。其 combined 对照两列最低值为 1.0104 和 1.0494，但不能根据留出结果重新挑选候选。Qwen3 保持同一份历史布局和工作区策略即可获益。本轮仍没有理由为不同阶段装载两份权重或引入跨布局热切换。

两包另用 MuxRT 7604140f 的 stage-runtime-v1 重新打包后迁移目录，使用同版 smoke-decoder-bundle.sh 复核。分流与整段结果相同，清空环境并将 PATH 限定到包内 bin 后冷、热启动输出相同。保留 runtime.json 与 weight-audit.json，其中权重审核分别覆盖 272、311 个参数张量。复算检查收据关联，重现生成需重新构建模型包。以上为内部对照，未测外部引擎，也未复验逐题正确率。
