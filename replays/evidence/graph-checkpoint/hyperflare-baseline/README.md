# Hyperflare 单卡对照

此实验只使用独立的 HTTP 服务。MuxRT 与 AxonMill 不导入 Hyperflare。对照工作量与推荐用法见[借鉴策略](../../../../docs/hyperflare-adoption.md)。不计入 SmolLM2 或 Qwen3 的发布门槛。

## 固定输入

- 本机 NVIDIA RTX 5060 Ti，SM120，驱动 595.112.07。
- [flare 0.7.8](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.8) 的 Linux amd64 压缩包 SHA-256 为 `197c0dc09a533ea3ea5b04ac06956023500e4eba895e7724b497ef6ae28b3e6d`，解压后程序为 `2062c7111cee22c8899e34587e7bfef5368468d1fd127308f44bc6ff7f68c811`。
- [Ignition 源码](https://github.com/NVIDIA/hyperflare-inference/tree/b55f58a3a2f5ee031d70876a5376d1da3d74133e) 和[配方](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/docs/models/qwen38.md#L307-L326) 使用各自固定的检出版本。FlashInfer 固定为 `1d45cfcf8ae0e0985cbac7667d1733cd5eb73519`。准备环境使用 Python 3.12 和配方开发脚本的 BUILD_NVEP=0、FLASHINFER_BUILD_NO_PIP=1。
- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) 使用未量化 BF16、TP1、无剪枝、无投机。检查点分片和 tokenizer.json 已分别核对 SHA-256，配置、索引和分词辅助文件已核对 Git blob ID。官方配方在 GB10 的冒烟测试不能代替本机验证。

## 复现协议

在独立的配方准备环境中运行下列导出命令。用实际输出目录设置 CORE，SOURCE 指向已核对的原始检查点。按上游签名流程验证本地生成的制品。仅在回环地址运行。

```bash
ignition export qwen3.5-0.8b --gpus 0 --max-concurrency 1 --prefill-chunk-size 512 --compile-workers 2 --language-model-only
flare run "$CORE" --host 127.0.0.1 --port 18789 --no-advertise --gpus 0 \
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
