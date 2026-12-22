# Hyperflare 单卡对照

此实验只使用独立的 HTTP 服务。MuxRT 与 AxonMill 不导入 Hyperflare。对照工作量与推荐用法见[借鉴策略](../../../../docs/hyperflare-adoption.md)。不计入 SmolLM2 或 Qwen3 的发布门槛。

## 固定输入

- 本机 NVIDIA RTX 5060 Ti，SM120，驱动 595.112.07。
- [flare 0.7.8](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.8) 的 Linux amd64 压缩包 SHA-256 为 `197c0dc09a533ea3ea5b04ac06956023500e4eba895e7724b497ef6ae28b3e6d`，解压后程序为 `2062c7111cee22c8899e34587e7bfef5368468d1fd127308f44bc6ff7f68c811`。
- [Ignition 源码](https://github.com/NVIDIA/hyperflare-inference/tree/b55f58a3a2f5ee031d70876a5376d1da3d74133e) 和[配方](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/docs/models/qwen38.md#L307-L326) 使用各自固定的检出版本。FlashInfer 固定为 `1d45cfcf8ae0e0985cbac7667d1733cd5eb73519`。准备环境使用 Python 3.12 和配方开发脚本的 BUILD_NVEP=0、FLASHINFER_BUILD_NO_PIP=1。
- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) 使用未量化 BF16 权重、TP1、无剪枝、无投机。检查点分片和 tokenizer.json 已分别核对 SHA-256，配置、索引和分词辅助文件已核对 Git blob ID。官方配方在 GB10 的冒烟测试不能代替本机验证。

## 2026-12-22 本机结果

导出、三份签名验证、存储数据核对与原生服务启动通过。导出阶段准备 44 项任务，运行时装载 226 个内核、8 张图。服务按默认策略为缓存预留 13.6 GiB，不代表请求的实际峰值。[输入摘要](preflight.json)与[原始到达记录](samples.json)一致。[服务计数](metrics.txt)覆盖 6 次预热与 24 次测量，输入 6560 个 token，生成 480 个 token，GPU 与主机缓存复用均为零。

| 输入 token | 首 ID 中位数（ms） | 后续 15 步中位数（ms） |
|---:|---:|---:|
| 16 | 9.655 | 62.597 |
| 128 | 9.824 | 62.656 |
| 512 | 16.455 | 62.974 |

**混合精度参考。** [状态池](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/recipes/qwen38_dense/pool.py#L74-L78)对全注意力层使用 FP8 E4M3 KV。[查询类型选择](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/recipes/qwen38_dense/decoder.py#L214-L219)在 SM120 单序列、头维 256、预填充图输入行数至少 128 时使用 FP8。本机确认编译了 FP8 预填充内核。不可仅凭权重标签把结果计入纯 BF16 验收。后续引擎比较需要分别记录权重、激活、KV 和其它持久状态的精度。

## 复现协议

在独立的配方准备环境中运行下列导出命令。用实际输出目录设置 CORE，SOURCE 指向已核对的原始检查点。按上游签名流程验证本地生成的制品。仅在回环地址运行。

```bash
ignition export qwen3.5-0.8b --gpus 0 --max-concurrency 1 --prefill-chunk-size 512 --compile-workers 2 --language-model-only
flare run "$CORE" --publisher-keys "$HOME/.config/flare/development-publisher.json" \
  --trust-store "$HOME/.config/flare/trust.toml" --host 127.0.0.1 --port 18789 --no-advertise --gpus 0 \
  --max-concurrency 1 --mtp-draft-tokens 0 --prefix-cache-memory 0 \
  --prefix-cache-disk-limit 0 --served-model-name reference --verify-weights
```

服务就绪后从 MuxRT 根目录调用。客户端只依赖 Python 标准库。

```bash
python3 -B -m unittest replays.benchmarks.test_hyperflare_baseline
python3 -B -m replays.benchmarks.hyperflare_baseline "$SOURCE" 18789 reference > samples.json
```

按种子 42 从基础词表的有效非特殊 ID 采样。每轮按 16、128、512 顺序提交，预热两轮，随后八轮。记录完整输入、16 个输出 ID 和客户端收到各条 SSE 数据行的相对时间。首个 ID 从发起 HTTP 请求前计时，解码 15 步取最后和首个 ID 到达的差。各长度分别取中位数。温度为零且忽略 EOS，启用 logprobs=0 和 ID 格式化以识别每步。遇到合并 ID、异常结束、缺少用量或数量不符时整次拒收。

计时包含服务端的概率计算和序列化、回环网络与客户端读流。关闭主机和磁盘前缀保留不保证 GPU 从无命中。随机输入只检查吞吐工作量，不能评价准确率。正式对比需要两边重放相同输入、检查缓存命中和精度、统一服务接口与观测开销，并另跑质量回归。

## 同权重诊断复测

2026-12-22，MuxRT d10576a0 从干净源码编译默认宿主，使用现有 ABI 1 包 AxonMill-Qwen3.5-0.8B-release-v1，包内 recipe 没有变换，PyTorch 2.8.0+cu128、Transformers 5.5.4。权重和 tokenizer 文件与 Hyperflare 的 SHA-256 一致，配置按 JSON 值相等。服务使用同一张 RTX 5060 Ti，单请求、无剪枝、无投机、无跨请求命中，逐项重放 samples.json 的输入。6 次预热后测 24 次，限 16 个输出，忽略 EOS。两轮 MuxRT 的全部 480 个输出 ID 一致。以下为[首轮](abi1.json)及[复测](abi1-repeat.json)中位数，单位为毫秒。

| 输入 | MuxRT 工作进程预填充 | MuxRT 工作进程后续 15 步 | MuxRT 整请求 | Hyperflare 后续 15 步到达间隔 | 首 ID 相同 | 全序列相同 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 19.91 / 20.08 | 190.42 / 191.36 | 219.67 / 221.52 | 62.60 | 7/8 | 0/8 |
| 128 | 20.41 / 20.30 | 190.64 / 191.01 | 219.93 / 221.02 | 62.66 | 5/8 | 0/8 |
| 512 | 24.79 / 24.81 | 189.47 / 191.83 | 223.60 / 226.20 | 62.97 | 6/8 | 0/8 |

这些结果只用于排查。MuxRT 的工作进程在每步同步 CUDA 并取回贪心 ID，整请求通过标准输入输出计时。此 Python 兼容包报告未加载快速线性注意力路径，使用 Torch 实现。Hyperflare 是此前的 HTTP 流式记录，含 FP8 KV，计时边界与计算精度均不同。两者不能计算正式引擎加速比。随机 prompt 不带答案标签，输出相同率不代表准确率。

原生路径另测 AxonMill cd0a1c8 的 export_decoder，容量 528、eager。Torch 导出后，forward_graph.lower 将 reshape 按标准注意力解释，在 to_21 处找不到预期的转置节点，未生成原生部署。模型配置的 24 层中 18 层为线性注意力，6 层为完整注意力。后续需要验证跨步递归状态及因果卷积历史。不可用本诊断包代替原生图发布验收。

### 复测命令

在 MuxRT 根目录执行。HOST 为默认功能编译的宿主，PYTHON 指向与该 ABI 包匹配的解释器，PACKAGE 为受信任的本地 ABI 1 包，SOURCE 指向原始检查点。只对已核验采样实现的包运行。独立临时目录用于缓存，测量后清理。

```bash
D=replays/evidence/graph-checkpoint/hyperflare-baseline
work=$(mktemp -d)
export MUXRT_CACHE="$work/cache"
"$PYTHON" src/products/muxrt/tools/catalog.py "$PACKAGE" > "$work/catalog.json"
"$PYTHON" -B -m replays.benchmarks.hyperflare_replay "$HOST" "$work/catalog.json" "$SOURCE" "$D/samples.json" > replay.json
```
