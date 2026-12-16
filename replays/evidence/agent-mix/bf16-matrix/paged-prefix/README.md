# BF16 分页执行器的同批公共前缀复用

在 RTX 5060 Ti 上固定主机 `3493280c`，按旧、新、新、旧的顺序测试执行器
`afbc6073` 和 `67b02e70`。每次运行测量 8 批，每批 4 个请求，每个请求贪心生成 64 个 token。
各组四轮的输出逐 token 一致。下表按两轮合计时间计算吞吐增益。输入吞吐按客户端提交的全部 token 计，
包括复用部分。峰值为 GPU 采样值，新旧相同。

| 输入 | 每批公共长度 | 实际查询行变化 | 输入吞吐 | 解码吞吐 | 端到端吞吐 | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 24 | 263 → 191 | +23.19% | +1.98% | +3.23% | 612 |
| Huihui-MoE-1B-A0.6B-SFT 默认模板 | 3 | 184 → 184 | +0.90% | +0.73% | +0.73% | 2884 |
| 同一 MoE 加公共系统指令 | 25 | 272 → 197 | +16.40% | +0.22% | +0.89% | 2884 |

默认 MoE 模板仅能省去 9 行，未达到 32 行门槛。该组用来观察未启用优化时的波动。
第三组仅通过 [shared.json](shared.json) 改变测试输入，模型部署保持原样。
各组只做组内比较。小幅解码差异不足以证明加速。每个请求独占 KV 页，批次间无前缀缓存。
这是 MuxRT 内部回归，无法证明外部引擎对标或任务准确率达标。

## 复核

从仓库根目录运行，设置 tiny 和 moe 指向对应原始模型目录，末级目录名与表中模型名一致。
两个 model.safetensors 文件的 SHA-256 依次为
`5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` 和
`0ef43b78252b8960cc6ba8ee75e7901a6098a702bc9e688d6f12a23432fceb11`。

```bash
result="replays/evidence/agent-mix/bf16-matrix/paged-prefix"
check_panel() {
    python replays/benchmarks/native_stock/check_native_burst.py "$result/$1/${2##*/}" "$2" "$3" --seed 20261229 --budget 5328
}
check_panel compare "$tiny" extensions/dense-cuda/plain/plugin.json
check_panel compare "$moe" extensions/dense-cuda/qk-moe/plugin.json
check_panel shared "$moe" "$result/shared.json"
```

新采样时为每组另建空目录 out，model、profile 对应上述第二、第三个参数。
old 和 new 指向加载对应执行器的同版主机程序。使用原始 BF16 权重和 BF16 KV，四个 1024-token 槽位，
不剪枝、不量化、不开启推测解码。原始记录内的 worker 字段标识实际执行器哈希。

```bash
for t in a b c d; do
    binary="$old"
    if [[ $t == b || $t == c ]]; then binary="$new"; fi
    python replays/benchmarks/native_stock/client_burst.py "$model" "$out/$t.json" \
        --seed 20261229 --width 4 --isolate-first --budget-mib 5328 \
        --sequence-profile "$profile" --binary "$binary" || exit 1
done
python replays/benchmarks/native_stock/check_native_burst.py "$out" "$model" "$profile" --seed 20261229 --budget 5328
```
