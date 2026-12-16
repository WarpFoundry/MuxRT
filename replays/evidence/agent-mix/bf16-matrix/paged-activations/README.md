# 分页 BF16 激活精度与 MoE 回归

**本轮四次同卡对照和两组历史题集通过。** 结论仅适用于本目录的[可选描述文件](descriptor.json)、
Huihui-MoE-1B-A0.6B-SFT 和当前请求负载。默认配置未变。合成样例仍有逐 token 差异。

## 同卡对照

主机 `3493280c`，执行器 `fefad741`，RTX 5060 Ti。使用与[上次失败对照](../resident-decode/README.md)相同的
显式共享词表权重，SHA-256 为 `7e1644080a64ed2c6f13fc1cfd426f2a4698ab2d053538924c62ed012f1f0f33`。
原生描述文件在已有 BF16 词表输出、无损专家布局之上增加 `paged_activation_dtype=BF16`。
三方均使用 BF16 权重和 KV、FP32 累加、16-token 页、4 个 1024-token 槽位、6144 MiB 预算和贪心解码，
不剪枝、不量化、不开启推测解码或批间前缀缓存。vLLM 使用 Triton MoE 后端。
SGLang 的运行时回执确认共享输出头与嵌入权重相等。

种子 20261229，8 批共 32 个请求。每批单独探测首 token，再流式产生 64 个 token，
交替改变探测与流式请求的先后。输入吞吐包含从提交到所有首 token 返回的服务开销，
解码按四路共同生成窗口计，排除提前发出的 token。正序先启动参考服务，反序先启动 MuxRT。
以下为 MuxRT 相对参考引擎的吞吐增益。括号内是同次运行对八批请求配对重采样得到的 95% 区间，
不包含不同启动轮次之间的波动。

| 参考引擎 | 顺序 | 输入 % | 解码 % | 端到端 % | 答对题数，原生 / 参考 | 峰值 MiB，原生 / 参考 |
|---|---|---:|---:|---:|---:|---:|
| SGLang 1.0.0 | 正序 | 46.15 (18.24–68.53) | 51.00 (50.38–51.66) | 50.70 | 16 / 16 | 2884 / 4182 |
| SGLang 1.0.0 | 反序 | 67.78 (48.06–80.54) | 48.73 (47.63–49.79) | 49.57 | 16 / 16 | 2884 / 4182 |
| vLLM 0.35.0 | 正序 | 73.72 (39.54–107.27) | 19.45 (18.46–20.48) | 21.74 | 16 / 15 | 2884 / 3104 |
| vLLM 0.35.0 | 反序 | 80.41 (49.21–112.21) | 19.85 (18.62–20.97) | 23.07 | 16 / 15 | 2884 / 3104 |

四次原生运行的 32 条完整输出逐 token 一致。各参考引擎答对的题目全部保留。
copy/0 恢复为仅输出数字。跨引擎生成文本仍有差异。显存按 20 ms 采样，可能遗漏瞬时峰值。
本轮 vLLM 两个顺序均通过首 token 一致性检查，先前失败记录继续保留。
这些速度差异包含引擎的其他优化，不能全部归因于本次精度变更。

## 数值核对

[逐层检查](norm.json)单独运行 SGLang，关闭图捕获以读取算子输入和输出，不参与计时。
对 copy/0 的 52 个输入位置、28 层注意力后的 RMSNorm 共检查 1,490,944 个元素。
所有保存的残差都等于将两项 BF16 输入相加后舍入到 BF16 的结果。
用 FP32 和做 RMSNorm 再舍入，复算值与观测值有 8 处不同。
改用已舍入的残差做 RMSNorm 则有 353,080 处不同。此观察支持在下一次加法前才舍入残差。
它没有证明单个舍入点可以解释生成差异。新策略也调整投影、归一化和旋转的舍入位置。

历史题集使用新执行器重新生成，不复用旧计时。各行按题目 ID 核对历史两个顺序中答对题目的并集。

| 种子 | SGLang 答对 | 旧版原生答对 | 新版原生答对 | 丢失 |
|---|---:|---:|---:|---:|
| 20261217 | 13 | 14 | 14 | 0 |
| 20261229 | 16 | 15 | 16 | 0 |
| 20261231 | 16 | 16 | 16 | 0 |

**合成测试未全部通过。** 使用 `extensions/dense-cuda/tests/routed.py --audit-reload`，
[默认配置](release-mismatches.json)相对内存生成的参考模型有 0/40 条不一致，相对从权重重载的参考有 8/40。
[可选配置](opt-mismatches.json)分别为 6/40、2/40。后两条为两个会话容量下同一个 1018-token 输入，
重载参考的候选 342 和 585 得分相同，严格 token 检查仍判失败。
[两个参考之间的差异](../routed/README.md#checkpoint-reload-audit)涉及未序列化的旋转频率。
合成测试比较的是两套完整配置，其中词表输出精度也有变化。

## 复核

在仓库根目录设置 EXPLICIT 为[显式权重目录](../routed/README.md#tied-head-audit-and-explicit-bf16-baseline)。
对应环境需能运行原有的服务对照。

```bash
T=replays/benchmarks/native_stock
R=replays/evidence/agent-mix/bf16-matrix
A="$R/paged-activations"
export PYTHONPATH="$PWD/$T:$PWD:${PYTHONPATH:-}"
python "$A/verify.py" "$EXPLICIT"
```

重新采集时将描述文件安装到新构建的 plugins/qk-moe/plugin.json，BIN 指向该版本的主机程序。
使用新输出目录 OUT。SGLang 和 vLLM 命令分别在各自的环境运行。

```bash
python "$T/probe_residual_norm.py" "$EXPLICIT" "$A/descriptor.json" "$OUT/norm.json" --seed 20261229 --index 0
bash "$R/routed/replay.sh" "$BIN" "$EXPLICIT" "$OUT/sglang" 20261229 sglang
bash "$R/routed/replay.sh" "$BIN" "$EXPLICIT" "$OUT/vllm-explicit" 20261229 vllm-explicit
export MUXRT_LOCAL_STORAGE=reference MUXRT_CPU_PLACEMENT=pair
mkdir -p "$OUT/history"
for seed in 20261217 20261231; do
    python "$T/client_burst.py" "$EXPLICIT" "$OUT/history/$seed.json" --isolate-first \
        --width 4 --budget-mib 6144 --seed "$seed" --binary "$BIN" \
        --sequence-profile extensions/dense-cuda/qk-moe/plugin.json
done
python extensions/dense-cuda/tests/routed.py "$BIN" --audit-reload
```

最后一项为独立的合成回归，预期返回非零。验收器对历史题目和当前外部对照分别检查，
不把合成回归并入实际权重的速度或题目得分。
