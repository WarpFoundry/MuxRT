# MuxRT

[English](README.md) · **简体中文**

[![CI](https://github.com/WarpFoundry/MuxRT/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/WarpFoundry/MuxRT/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20CUDA-087f8c)

**单张 NVIDIA 显卡就能跑本地语言模型，无需 Python。** 直接加载 BF16 SafeTensors 目录，原生 CUDA 工作进程负责预填充和逐步解码。Rust 主程序调度请求、管理显存并隔离会话。

![Rust 主程序加载本地权重或 AxonMill 制品并调度 CUDA 工作进程](docs/pipeline.svg)

[文档](docs/README.md) · [完整测评](docs/measurements.zh-CN.md) · [AxonMill](https://github.com/WarpFoundry/AxonMill)

> **开发预览** · 当前可从源码构建 BF16 文本推理流程。逐题精度仍在验证中。

## 快速开始

在 Linux x86_64 上准备 Rust 1.88+、C++17 编译器、nlohmann JSON 头文件和 CUDA 工具包。把原始 Qwen3.5-0.8B 模型放在 `$HOME/models` 下，从仓库根目录运行。

```sh
sh .github/scripts/package-release.sh 0.2.0 --decoder-only
cd dist
sha256sum -c muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz.sha256
tar -xzf muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz
cd muxrt-0.2.0-linux-x86_64
bin/muxrt chat "$HOME/models/Qwen3.5-0.8B" "What is the capital of France?" 16
```

已有运行包时，直接在包所在目录从校验步骤开始。分词器、配置、索引和权重需要放在同一个模型目录里。[首次对话与排查](docs/getting-started.md)

## 支持的模型

| 模型系列 | 已验证直接加载的规格 | AxonMill 导出验证 |
|---|---|---|
| Qwen3.5 | 0.8B、2B、4B | 三种规格均已验证 |
| Qwen3 | 0.6B、4B | 未验证 |
| SmolLM2 Instruct | 135M、1.7B | 未验证 |
| Llama 3.2 Instruct | 1B、3B | 未验证 |

直接加载时可跳过编译器。需要在部署前核对两条图导入路径时，再使用 AxonMill。当前仅覆盖文本生成。

## 本机基准测试

**Hyperflare 0.7.8 → MuxRT 0.2.0 加载 AxonMill 制品** · RTX 5060 Ti 16 GiB，输入 512 个 token，权重与 KV 缓存均为 BF16。Hyperflare 使用本地配方对齐 KV 精度。两边使用相同权重与输入 ID，单并发贪心解码，关闭剪枝、投机解码和前缀复用。

| Qwen3.5 | 首 token（ms）↓ | 解码（tok/s）↑ | 解码提升 | 正确率 ↑ |
|---|---:|---:|---:|---:|
| 0.8B | 16.83–17.25 → 16.19–16.52 | 238.9–239.4 → 261.9–262.5 | **+9.5–9.8%** | 27.9% → 29.2% |
| 2B | 36.67–37.11 → 36.32–36.57 | 104.5 → 132.3–132.4 | **+26.6–26.7%** | 36.7% → 37.5% |
| 4B | 84.51–85.30 → 82.51–83.47 | 48.0 → 54.5–54.6 | **+13.5–13.8%** | 52.1% → 52.3% |

范围取自四轮中位数，解码按后续 15 个 token 计算，正确率来自 384 道 MMLU-Pro 留出题。0.8B 和 2B 使用 MuxRT `5ea78f6a`，4B 复测使用 `73bcd188`。总分有所提高，2B 和 4B 仍有参考模型答对而本方案答错的题。Hyperflare 的分数也存在跨轮波动。

## 参与项目

在其他显卡上跑通了？欢迎分享显卡、驱动、模型和首 token 延迟。提交前可查看[贡献指南](docs/development.md#contributing)。点 **Star** 收藏项目，或通过 **Watch → Custom → Releases** 订阅新版本。

## 许可证

项目采用 Apache-2.0 许可证。
