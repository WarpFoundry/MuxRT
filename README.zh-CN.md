# MuxRT

[English](README.md) · **简体中文**

[![CI](https://github.com/WarpFoundry/MuxRT/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/WarpFoundry/MuxRT/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20CUDA-087f8c)

[文档](docs/README.md) · [基准测试](docs/benchmarks.md) · [参与贡献](docs/development.md#contributing)

MuxRT 是一款轻量级端侧推理引擎，支持在单张 NVIDIA 显卡上运行 BF16 文本生成模型，无需 Python。

- 直接加载本地 SafeTensors 权重，也可使用 [AxonMill](https://github.com/WarpFoundry/AxonMill) 离线准备模型。
- 由 Rust 主程序调度请求、管理 GPU 资源。
- 由原生 CUDA 工作进程执行预填充和解码，维护会话状态。

## 快速开始

使用 Linux x86_64 和兼容的 NVIDIA 驱动。单独下载 Qwen3.5-0.8B 原始模型，将配置、分词器、权重分片和索引放在同一目录。在运行时压缩包和校验文件所在的目录执行以下命令。

```sh
sha256sum -c muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz.sha256
tar -xzf muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz
cd muxrt-0.2.0-linux-x86_64
bin/muxrt chat "$HOME/models/Qwen3.5-0.8B" "法国的首都是哪里？" 16
```

将 `MUXRT_CACHE` 指向私有目录，至少预留一份权重副本的空间。源码构建方法见文档中的开发指南。

### 生成文本

如果已有包含运行时的部署目录，可以直接执行以下命令。

```sh
decoder/bin/muxrt generate decoder "法国的首都是" 12
```

## 支持的模型

| 模型系列 | 已验证直接加载的规格 | AxonMill 导出验证 |
|---|---|---|
| Qwen3.5 | 0.8B、2B、4B | 三种规格均已验证 |
| Qwen3 | 0.6B、4B | 未验证 |
| SmolLM2 Instruct | 135M、1.7B | 未验证 |
| Llama 3.2 Instruct | 1B、3B | 未验证 |

多模态模型仅支持文本部分。

## 本机基准测试

在 RTX 5060 Ti 上，Qwen3.5-0.8B 与 Hyperflare 0.7.8 的 24 项时延对比全部达标。用于筛选执行计划的 384 道题中，要求保留的 109 道题全部答对。2B 和 4B 的分时测试均有时延指标未达标，分别丢失了对照引擎答对的 2 道和 4 道题。

## 许可证

项目采用 Apache-2.0 许可证。
