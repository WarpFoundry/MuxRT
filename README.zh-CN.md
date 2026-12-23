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

**MuxRT 与 Hyperflare 0.7.8** 在同一张 RTX 5060 Ti（16 GiB）上测试。两端使用相同的 Qwen3.5 权重和输入 ID，权重与 KV 缓存均为 BF16，上下文为 1024 token，单并发贪心解码，关闭剪枝、投机解码和前缀复用。

**9 组测试中，MuxRT 的解码吞吐均高于 Hyperflare。** 输入 512 个 token 时，**0.8B 提高约 10%，2B 提高约 26.5%，4B 提高约 13.8%**。同一长度下，4B 第二轮的首 token 比 Hyperflare 慢 0.245 毫秒。时延、正确答案保留和分数复现均有未达标项。

时延单位为**毫秒，越低越好**。首 token 包含预填充和服务开销，解码为后续 15 个 token 的总耗时。每档预热后取 8 次请求的中位数，区间表示多轮中位数的范围。解码吞吐按 15 除以解码耗时中位数（秒）计算，逐轮对比后四舍五入。

| 模型 | 输入 token | MuxRT 首 token | Hyperflare 首 token | MuxRT 解码 | Hyperflare 解码 |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 4.81–5.19 | 9.80–10.10 | 55.34–55.52 | 62.48–62.62 |
| 0.8B | 128 | 6.16–6.55 | 10.09–10.47 | 55.67–55.84 | 62.44–62.71 |
| 0.8B | 512 | 15.92–16.57 | 16.88–17.44 | 56.95–56.98 | 62.68–62.81 |
| 2B | 16 | 10.20–10.49 | 20.19–20.35 | 112.43–112.58 | 143.20–143.27 |
| 2B | 128 | 11.94–12.23 | 20.43–20.82 | 112.64–112.81 | 143.33 |
| 2B | 512 | 36.13–36.74 | 36.61–37.12 | 113.37–113.50 | 143.48–143.54 |
| 4B | 16 | 23.35–23.38 | 44.62–44.84 | 271.94–272.79 | 312.33–312.34 |
| 4B | 128 | 29.72–29.73 | 45.36–45.41 | 272.30–273.23 | 312.39–312.59 |
| 4B | 512 | 84.52–84.72 | 84.47–84.83 | 275.03–275.07 | 312.98–313.08 |

**预填充尾行**。上表的输入长度都能被 16 整除。另在 [128–143 token 逐长度测试](replays/evidence/graph-checkpoint/hyperflare-bf16/partial-prefill/)中，4B 输入 143 个 token 时，尾行分组调度将首 token 时延从上一版 MuxRT 的 254.20–254.21 毫秒降至 104.29–104.39 毫秒。输入 128 个 token 时仍只需约 30 毫秒。

**384 题答对数与显存采样峰值**。该题集参与过执行计划筛选。“丢失正确题”指 Hyperflare 答对而 MuxRT 答错的题数。横线表示缺少可比的显存采样。

| 模型 | MuxRT 答对 | Hyperflare 答对 | 丢失正确题 | MuxRT MiB | Hyperflare MiB |
|---|---:|---:|---:|---:|---:|
| 0.8B | 109 | 106 | 0 | 1,648 | 1,658 |
| 2B | 131 | 130 | 2 | 5,776 | — |
| 4B | 185 | 188 | 3 | 13,490 | — |

- **0.8B** 使用[安装后的 d27ac834 候选包](replays/evidence/graph-checkpoint/hyperflare-bf16/paired-candidate/)。两种 AxonMill 导入方式分别启动独立的 Hyperflare 进程，关闭可选层缓存，交替请求两端。24 项时延比较均达标。Hyperflare 两次选择的答案一致，但有两道题的对数概率不同，未通过严格复现检查。
- **导入一致性**单独验证。三个模型均通过直接加载、Torch Export 和 ONNX 各回放 848 条响应，同一模型的三组输出逐字节一致，也保留了下文所列的错题。
- **2B 和 4B** 直接加载权重，在同一张显卡上分时测试。以[重新构建的 Hyperflare](replays/evidence/graph-checkpoint/hyperflare-bf16/rebuilt-cores/) 为对照，MuxRT 分别通过 12/12 和 11/12 项时延检查。尽管权重文件完全一致，重新构建后对照端在 2B 上有 11 道题改变选择，4B 上有 1 道。合并新旧两次对照的正确答案后，MuxRT 分别漏掉 3 道和 4 道题。显存数据来自此前启用全部层缓存的版本。

[实测记录与测试配置](replays/evidence/graph-checkpoint/hyperflare-bf16/tied-rows/)

## 许可证

项目采用 Apache-2.0 许可证。
