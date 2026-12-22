# 0.1.0-dev 本地解包复测

2026-12-22，RTX 5060 Ti。运行时与 builder 由 19138f82 加 6c3dcd66 的工作进程实现构建，使用默认 compute_80 PTX。见[本机文件摘要](sha256.txt)。仅供开发验证。

## 原始检查点

沿用[上轮协议](../README.md)的硬件、Qwen3.5-0.8B 权重、BF16 KV、FP32 递归状态、30 个请求与串行 JSONL 客户端。窗口上限从 64 提到 512。贪心采样只回传胜出 ID。下表均为毫秒中位数，包含服务开销。原始记录见[首轮](package.json)和[复测](repeatpkg.json)。

| 输入 | 首 ID 首轮 | 首 ID 复测 | 后 15 步首轮 | 后 15 步复测 |
|---:|---:|---:|---:|---:|
|16|9.53|9.50|79.36|79.50|
|128|24.02|23.74|81.20|81.76|
|512|58.56|58.59|89.41|89.32|

两轮各 480 个 ID 都和上轮相同。双会话、17 token 分块、48 个位置独立重算通过。正反序评分文件与[原 384 题记录](../quality.json)逐字节一致，105 题正确，无无效输出。另一个实验配置总分 106，丢失题号 7610、7677、2405，未纳入运行包。

同一 GPU 上将 Qwen3-0.6B 和 Qwen3.5-0.8B 共同预热，校验联合提交、单条非法 ID 的拒绝与隔离、逆序重放。五个有效请求均与各自单独加载时一致。

## 独立图制品

AxonMill 1426b19 在独立构建环境用 Qwen3-0.6B 重新导出容量 640 的标准图。双入口构建核验 311 个参数。再分别从 pt2 和 ONNX 独立打包，宿主、设备工作进程、分词器和打包权重均逐字节相同。两包通过冷、热启动生成。只在 PATH 中放置原生程序，按 16、128、512 个合成 ID 分别提交首步与续写 15 步，三组共 48 个 ID 相同。见[来源与权重核验](graphs.json)和[输出](paired.json)。

在仓库根目录按上轮复测指引采集新质量文件，另可执行以下检查。

```sh
b=replays/benchmarks/decoder_panel
jq -es -f "$b/quality-regression.jq" replays/evidence/graph-checkpoint/native-hybrid/quality.json quality.json
bash "$b/catalog.sh" "$HOST" "$HYBRID" "$DENSE"
bash "$b/graph-pair.sh" "$PT2_BUNDLE" "$ONNX_BUNDLE"
```

## 尚缺的发布证据

上述图一致性结果只覆盖常规 Transformer。混合模型通过原生插件执行，仍需同一模型的两条独立图路径验证。现有 [Hyperflare 记录](../../hyperflare-baseline/)使用 FP8 KV、部分 FP8 查询和 HTTP 流式接口。未完成同精度同边界交替测量、同题评分、设备预填充与峰值显存测量。不能用历史差值判断正式验收。
