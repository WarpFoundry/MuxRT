# 根据 CUDA 内核驻留能力选择分页解码路径

固定主机 `3493280c`，在 RTX 5060 Ti 上按旧、新、新、旧顺序启动
`4aa616cb` 和 `fe72b248` 两版执行器。原始权重、四个 1024-token 槽位、BF16 权重及 KV、
5328 MiB 预算与[上一轮跨长度对照](../paged-history/README.md)保持一致。
未剪枝、未量化、无推测解码，不跨批复用前缀。

原有计划在每个 SM 上只计一个线程块。实测本卡有 36 个 SM，
内联追加的 BF16 内核每个 SM 可驻留两个线程块。新计划使用实际加载内核的驻留上限。
四路 16 头的 MoE 共 64 个查询块，允许直接在注意力内写入当前 KV。
四路 9 头的 Dense 共 36 个查询块，新旧计划均内联。
多个 token 存在因果依赖时仍要先完成追加，分组预填充继续独立选择。

| 四路负载 | 输入吞吐 | 解码吞吐 | 端到端吞吐 | 两版采样峰值 MiB |
|---|---:|---:|---:|---:|
| Huihui-MoE-1B-A0.6B-SFT，601–629 token | +0.16% | +1.95% | +1.27% | 2884 |
| Huihui-MoE-1B-A0.6B-SFT，33–61 token | −2.97% | +0.85% | +0.78% | 2884 |
| SmolLM2-135M-Instruct，778–807 token | −0.85% | +0.19% | +0.04% | 612 |

按两轮合计时间计算。每轮 8 批、32 个请求，每条生成 64 个 token。组内各轮逐 token 一致。
MoE 短提示在两个顺序下的输入吞吐均下降。此改动只在独立解码请求上放宽融合条件，
尚未证明输入回落的原因。Dense 作为路径不变的对照，小幅波动不作加速结论。

## 内部复核

在仓库根目录设置 tiny 和 moe 为[原始权重目录](../paged-prefix/README.md)。
重采命令沿用[上一轮](../paged-history/README.md)，只替换执行器并固定并发为 4。

```bash
result="replays/evidence/agent-mix/bf16-matrix/resident-decode"
T=replays/benchmarks/native_stock
check_wave() {
    python "$T/check_native_burst.py" "$result/$1/${2##*/}" "$2" "$3" --seed 20261229 --budget 5328
}
check_wave long "$tiny" "$result/../paged-history/plain.json"
check_wave long "$moe" "$result/../paged-history/qk-moe.json"
check_wave short "$moe" extensions/dense-cuda/qk-moe/plugin.json
```

`tests/fixtures/native_pages/attention.cu` 对照实际 CUDA 驻留查询，并模拟不同 SM 数量、
分组阈值和容量边界。四路 16 个查询头、8 个 KV 头的测试覆盖 64 和 128 维头，
逐位对照内联和独立追加的全部输出与 KV 页。
`extensions/dense-cuda/tests/paged_readout.py` 复核贪心与固定随机种子采样。

## 外部 MoE 对照未通过

使用[已有的可选描述文件](../routed/bf16-logits/descriptor.json)，启用无损专家权重打包和 BF16 词表输出。
与上面的默认配置分开测量。三方使用同一份[显式保存共享输出头的权重](../routed/README.md#tied-head-audit-and-explicit-bf16-baseline)，
SHA-256 为 `7e1644080a64ed2c6f13fc1cfd426f2a4698ab2d053538924c62ed012f1f0f33`。
四路、每路 1024 个位置、BF16 权重和 KV、6144 MiB 预算。无剪枝、量化或推测解码。
下表为种子 20261229 的客户端吞吐增益和严格答对数。正序先启动参考服务，反序先启动 MuxRT。

| 参考引擎 | 顺序 | 输入 | 解码 | 端到端 | MuxRT / 参考答对数 |
|---|---|---:|---:|---:|---:|
| SGLang 1.0.0 | 正序 | +46.27% | +48.74% | +48.12% | 15 / 16 |
| SGLang 1.0.0 | 反序 | +32.70% | +48.62% | +47.91% | 15 / 16 |
| vLLM 0.35.0 Triton | 首次正序 | +64.97% | +18.88% | +20.25% | 15 / 15 |
| vLLM 0.35.0 Triton | 首次反序 | 拒绝 | 拒绝 | 拒绝 | — |
| vLLM 0.35.0 Triton | 复测正序 | +83.57% | +18.21% | +20.49% | 15 / 16 |
| vLLM 0.35.0 Triton | 复测反序 | 拒绝 | 拒绝 | 拒绝 | — |

MuxRT、SGLang 和 vLLM 的采样峰值分别为 2884、4182 和 3104 MiB。
两次反序中 vLLM 的单 token 探测与流式首 token 不同，首次为零起算批次 6、槽位 0 的 785 和 23，
复测为批次 0、槽位 0 的 18 和 785。不能据正序认定 vLLM 验收通过。

两次 SGLang 和复测正序 vLLM 对照均损失 copy/0。要求仅返回数字时，
MuxRT 在正确的数字前附加了英文说明，末尾附加句点。保留原严格评分。
六次原生运行与前版执行器 `4aa616cb` 的[独立回放](external/control.json.gz)
在同一配置下的全部首 token 和 64-token 序列均相同。该差异已在前版出现，根因仍待定位。

### 外部复核

```bash
export PYTHONPATH="$PWD/replays/benchmarks/native_stock:$PWD:${PYTHONPATH:-}"
R=replays/evidence/agent-mix/bf16-matrix
python "$R/resident-decode/verify.py" "$EXPLICIT"
```

预期打印 `All native outputs match. All external pairs passed: False` 并返回 1。
重新采样时，将上述描述文件装到本轮原生执行器的 plugins/qk-moe/plugin.json。
在对应引擎环境执行下列命令，分别使用新的输出目录。每次调用会完整采集两个顺序，最后执行验收。

```bash
bash "$R/routed/replay.sh" "$BIN" "$EXPLICIT" "$OUT/vllm-explicit" 20261229 vllm-explicit
bash "$R/routed/replay.sh" "$BIN" "$EXPLICIT" "$OUT/sglang" 20261229 sglang
bash "$R/routed/replay.sh" "$BIN" "$EXPLICIT" "$OUT/repeat" 20261229 vllm-explicit
```
