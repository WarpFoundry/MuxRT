# 通用分页注意力的历史 KV 读取

在 RTX 5060 Ti 上，固定主机 `3493280c`，四次独立启动依次使用执行器
`67b02e70`、`4aa616cb`、`4aa616cb`、`67b02e70`。
优化仅涉及 CUDA 后端。每个 warp 先加载四个历史位置再计算 softmax，
当前 token 在尾部单独处理。不同 warp 负责合并不同输出列，每列累加顺序保持不变。

| 模型 | 提示长度 | 同时请求 | 输入吞吐 | 解码吞吐 | 端到端吞吐 | 两版峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 778–807 | 4 | +0.64% | +26.84% | +13.17% | 612 |
| Huihui-MoE-1B-A0.6B-SFT | 601–629 | 4 | +0.07% | +4.36% | +2.81% | 2884 |
| SmolLM2-135M-Instruct | 52–81 | 4 | +2.25% | +3.95% | +3.62% | 612 |
| Huihui-MoE-1B-A0.6B-SFT | 33–61 | 4 | −1.08% | +1.56% | +1.49% | 2884 |
| Huihui-MoE-1B-A0.6B-SFT | 601–629 | 1 | +0.05% | +13.93% | +11.21% | 2884 |

两轮合并计时。每轮 32 个请求，每个请求单独测首 token，再流式贪心生成 64 个 token。
输入吞吐用请求的完整输入量除以各批独立首 token 用时之和。
解码统计每批所有请求都返回首 token 后的交付窗口，端到端覆盖整批流式请求。
表中显存为采样峰值。每组内四轮完整输出逐 token 一致。小幅变化可能来自运行波动。
该比较无法证明与外部引擎的速度差距或任务准确率。

四路 Dense 的 36 个查询块可在本卡 36 个 SM 上执行内联追加。
四路 MoE 有 64 个查询块，采用独立追加和注意力两步。单路 MoE 用于观察较少查询块时的表现。
模型的算子构成和头维度也不同，仅凭这组服务结果无法将增益差距归因于某个因素。

## 复核与重放

从仓库根目录运行，tiny 与 moe 指向[上一轮记录的原始权重](../paged-prefix/README.md)。
短提示使用默认模板。长提示将 sequence_panel.py 种子 20261103 的前八组问答作为上下文，
按各自的聊天模板编码，见 [plain.json](plain.json) 和 [qk-moe.json](qk-moe.json)。
它们仅用于构造请求。两版运行相同的部署，BF16 权重和 KV，四个 1024-token 槽位，
未启用剪枝、量化、推测解码或批间前缀缓存。即使单路也保留全部四个槽位。

```bash
result="replays/evidence/agent-mix/bf16-matrix/paged-history"
check_history() {
    python replays/benchmarks/native_stock/check_native_burst.py "$result/$1/${2##*/}" "$2" "$3" --seed 20261229 --budget 5328 --width "${4:-4}"
}
check_history long "$tiny" "$result/plain.json"
check_history long "$moe" "$result/qk-moe.json"
check_history short "$tiny" extensions/dense-cuda/plain/plugin.json
check_history short "$moe" extensions/dense-cuda/qk-moe/plugin.json
check_history solo "$moe" "$result/qk-moe.json" 1
```

重新采样时，old 和 new 分别指向加载两版执行器的主机程序，为每组设置独立空目录 out，
使用上面对应的 model、profile 和 width。

```bash
export MUXRT_LOCAL_STORAGE=reference MUXRT_CPU_PLACEMENT=pair
unset MUXRT_COOPERATIVE_YIELD MUXRT_POLICY
for t in a b c d; do
    binary="$old"
    if [[ $t == b || $t == c ]]; then binary="$new"; fi
    python replays/benchmarks/native_stock/client_burst.py "$model" "$out/$t.json" \
        --seed 20261229 --width "$width" --isolate-first --budget-mib 5328 \
        --sequence-profile "$profile" --binary "$binary" || exit 1
done
```

执行 `python tests/plugins/native_paged_attention.py` 复核算子。attention.cu 在乱序物理页上，
分别对 64 和 128 维注意力头比较分组预填充、非分组预填充与逐 token 追加，
检查上下文长度 1 到 1024 的每个位置是否逐位一致。
