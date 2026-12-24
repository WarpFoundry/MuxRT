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

### Hyperflare 与 MuxRT

**Qwen3.5 · RTX 5060 Ti（16 GiB）· 2026 年 12 月 24 日**。MuxRT 0.2.0 和 Hyperflare 0.7.8 使用相同的权重、分词器和输入 ID。权重与 KV 缓存均为 BF16，上下文为 1,024 个 token，单并发贪心解码，关闭剪枝、投机解码和前缀复用。

每组第一行为 Hyperflare 基线，第二行为 MuxRT 加载 AxonMill 制品的结果。输入 512 个 token，首 token 延迟（TTFT）包含预填充和服务开销，解码速度按后续 15 个 token 计算。范围取自四轮中位数，节省时间和增幅按轮配对计算。正确率来自 384 道 MMLU-Pro 留出题。

| 模型 | 引擎 | TTFT（ms）↓ | 节省（ms） | 解码（tok/s）↑ | 增幅 | 正确率 ↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.8B | Hyperflare | 16.83–17.25 | — | 238.9–239.4 | — | 27.9% |
| 0.8B | MuxRT | 16.19–16.52 | +0.59–0.85 | 261.9–262.5 | +9.5–9.8% | 29.2% |
| 2B | Hyperflare | 36.67–37.11 | — | 104.5 | — | 36.7% |
| 2B | MuxRT | 36.32–36.57 | +0.35–0.64 | 132.3–132.4 | +26.6–26.7% | 37.5% |
| 4B | Hyperflare | 84.74–85.57 | — | 48.0 | — | 52.1% |
| 4B | MuxRT | 82.99–84.99 | -0.19 … +1.97 | 54.4–54.6 | +13.5–13.8% | 52.3% |
| [4B 复测](replays/evidence/graph-checkpoint/hyperflare-bf16/admission-4b-73bcd188/) | Hyperflare | 84.51–85.30 | — | 48.0 | — | 52.1% |
| [4B 复测](replays/evidence/graph-checkpoint/hyperflare-bf16/admission-4b-73bcd188/) | MuxRT | 82.51–83.47 | +1.17–2.52 | 54.5–54.6 | +13.5–13.8% | 52.3% |

前三组使用 MuxRT `5ea78f6a`。4B 复测使用 MuxRT `73bcd188` 和 AxonMill `de6a135`。留出集通过 24/24 项延迟检查。两种导入方式均答对 201/384 题，覆盖 Hyperflare 答对的全部 200 题，但漏掉了原始 BF16 模型答对的第 531 题。 开发集通过 24/24 项延迟检查，漏掉 Hyperflare 答对的 1 题和原始模型答对的 2 题。

**发布验收仍未通过。** 原三组测试共通过 143/144 项延迟检查，但漏掉了 Hyperflare 答对的 2 题。计入原始 BF16 模型和 MuxRT 对照配置后，去重共漏 9 题。

<details>
<summary>MuxRT 73bcd188 安装包 · 设备预填充与工作进程显存</summary>

| 模型 | 16 token（ms） | 128 token（ms） | 512 token（ms） | 采样峰值（MiB） |
|---|---:|---:|---:|---:|
| 0.8B | 4.24 | 5.44 | 15.03 | 1,520 |
| 2B | 9.69 | 11.32 | 35.26 | 5,552 |
| 4B | 23.00–23.01 | 27.73–27.75 | 81.93–82.00 | 13,170 |

[六组实测](replays/evidence/graph-checkpoint/hyperflare-bf16/device-73bcd188/)使用 AxonMill de6a135。设备耗时取 Torch Export 和 ONNX 两个入口的中位数范围，不含服务开销。显存单独测量，每 10 ms 采样一次，可能漏掉短时峰值。

</details>

<details>
<summary>5ea78f6a · 正确答案保留情况和输入 16、128、512 个 token 时的测速数据</summary>

各列按**开发题 / 独立题**排列。两组 MMLU-Pro 子集各 384 题。开发题用于选择策略，独立题排除了历史使用过的 2,944 个题号。漏题指对照至少一次答对、MuxRT 加载 AxonMill 制品后答错的题。最后一列合并 Hyperflare、原始 BF16 模型和 MuxRT 对照配置的结果，同一道题只计一次。

| 模型 | Hyperflare 答对 | MuxRT 答对 | 延迟达标项 | 相对 Hyperflare 漏题 | 相对全部对照漏题 |
|---|---:|---:|---:|---:|---:|
| 0.8B | 106 / 107 | 109 / 112 | 24/24 · 24/24 | 0 / 0 | 0 / 0 |
| 2B | 131–132 / 141 | 136 / 144 | 24/24 · 24/24 | 0 / 1 | 0 / 5 |
| 4B | 189 / 200 | 190 / 201 | 24/24 · 23/24 | 1 / 0 | 3 / 1 |

MuxRT 在 2B 独立题集漏掉第 11074 题，在 4B 开发题集漏掉第 11095 题。2B 开发题中，Hyperflare 对第 4832 题的答案随顺序变化。4B 独立题测试中有一项首 token 延迟比对照慢 0.19 ms。

原始 BF16 模型在开发题上按规模从小到大分别答对 103、133、189 题。AxonMill 两种导入方式在 0.8B 和 2B 上都保留了原始模型答对的全部开发题，4B 漏掉第 2479 和 11059 题。下表为独立题结果，4B 总分与原始模型相同，但漏掉第 531 题，新答对了第 7422 题。

| 模型 | 原始 BF16 | MuxRT 直接加载 | MuxRT 加载 AxonMill 制品 | 导出路径相对原始模型的漏题数 |
|---|---:|---:|---:|---:|
| 0.8B | 111 | 112 | 112 | 0 |
| 2B | 148 | 144 | 144 | 5 |
| 4B | 201 | 200 | 201 | 1 |

| 模型 | 输入 token 数 | Hyperflare TTFT（ms） | MuxRT TTFT（ms） | Hyperflare 后 15 步（ms） | MuxRT 后 15 步（ms） |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 9.76–10.06 | 4.79–5.34 | 62.41–62.53 | 55.37–55.56 |
| 0.8B | 128 | 10.29–10.51 | 6.27–6.66 | 62.46–62.66 | 55.67–55.77 |
| 0.8B | 512 | 16.83–17.25 | 16.19–16.52 | 62.64–62.79 | 57.15–57.26 |
| 2B | 16 | 20.28–20.49 | 10.14–10.44 | 143.14–143.25 | 112.40–112.48 |
| 2B | 128 | 20.62–20.85 | 11.89–12.16 | 143.26–143.34 | 112.56–112.67 |
| 2B | 512 | 36.67–37.11 | 36.32–36.57 | 143.50–143.56 | 113.31–113.41 |
| 4B | 16 | 44.78–44.89 | 23.37–23.91 | 311.98–312.07 | 271.54–272.44 |
| 4B | 128 | 45.49–45.77 | 28.14–28.66 | 312.13–312.17 | 272.07–272.42 |
| 4B | 512 | 84.74–85.57 | 82.99–84.99 | 312.60–312.76 | 274.76–275.57 |

每项检查比较同一导入方式（Torch Export 或 ONNX）、轮次、输入长度和阶段的延迟中位数。每个模型测两轮，共 24 项。每个中位数取自预热两次后的八次请求。增幅按同轮原始数据计算，保留一位小数。

0.8B 交替发送请求，关闭 MuxRT 可选层缓存，Hyperflare 和 MuxRT 的显存采样峰值分别为 1,658 和 1,520 MiB。2B、4B 在同一张卡上轮换进程，开启可选层缓存。两者均采用 AxonMill 计算图舍入，预填充策略分别为 `matrix` 和 `mixer-matrix`。[测量记录与复算方法](replays/evidence/graph-checkpoint/hyperflare-bf16/fresh-panels-5ea78f6a/)

</details>

### vLLM、SGLang 与 MuxRT · 2026 年 12 月 22 日

每对数值按**对照引擎 / MuxRT** 排列。[早期解码版本](replays/evidence/graph-checkpoint/decoder-runtime-suite/) 使用 AxonMill 177379b，上下文为 640 个 token，在同一张 RTX 5060 Ti 上单并发贪心解码。两端均使用 BF16 权重和 KV 缓存，关闭剪枝、投机解码和前缀复用。输入 512 个 token，解码速度按首 token 后的 15 个 token 计算。显存峰值来自采样，漏题指对照引擎答对而 MuxRT 答错的题。

| 模型 | 对照引擎 | 首 token（ms）↓ | 解码（tok/s）↑ | 峰值显存（MiB）↓ | 答对数 / 384 ↑ | 漏题 ↓ |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | vLLM 0.35.0 | 6.45 / 6.86 | 713.1 / 600.8 | 634 / 546 | 43 / 44 | 0 |
| SmolLM2-135M-Instruct | SGLang 1.0.0 | 7.25 / 6.93 | 765.4 / 600.7 | 1218 / 546 | 44 / 44 | 1 |
| Qwen3-0.6B | vLLM 0.35.0 | 16.91 / 18.63 | 275.9 / 251.5 | 1762 / 1474 | 87 / 86 | 2 |
| Qwen3-0.6B | SGLang 1.0.0 | 16.38 / 18.59 | 289.1 / 251.9 | 2358 / 1474 | 87 / 86 | 1 |

四组测试中，MuxRT 峰值显存低 13.9–55.2%，解码速度慢 8.9–21.5%。这个输入长度下，只有 SmolLM2 对比 SGLang 时首 token 更快。两个模型均未通过验收。

<details>
<summary>历史版本、默认配置和策略实验</summary>

**MuxRT 与 Hyperflare 0.7.8** 在同一张 RTX 5060 Ti（16 GiB）上测试。两端使用相同的 Qwen3.5 权重和输入 ID，权重与 KV 缓存均为 BF16，上下文为 1024 token，单并发贪心解码，关闭剪枝、投机解码和前缀复用。

**9 组测试中，MuxRT 的解码吞吐均高于 Hyperflare。** 输入 512 个 token 时，4B 首 token 提前了 1.31–1.71 毫秒。正确答案保留和分数复现仍未达标。

**输入 512 个 token 时的解码吞吐**（token/s，越高越好）。本组 2B 和 4B 开启可选层缓存，0.8B 关闭。

| Qwen3.5 | Hyperflare 0.7.8 | MuxRT | MuxRT 增幅 |
|---|---:|---:|---:|
| 0.8B | 239.0–239.3 | 263.3–263.7 | +10.2% |
| 2B | 104.5–104.6 | 132.2–132.3 | +26.5% |
| 4B | 47.9 | 54.5 | +13.7% |

时延单位为**毫秒，越低越好**。首 token 包含预填充和服务开销，解码为后续 15 个 token 的总耗时。每档预热后取 8 次请求的中位数，区间表示多轮中位数的范围。解码吞吐按 15 除以解码耗时中位数（秒）计算，逐轮对比后四舍五入。

| 模型 | 输入 token | MuxRT 首 token | Hyperflare 首 token | MuxRT 解码 | Hyperflare 解码 |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 4.85–4.88 | 9.54–9.84 | 55.35–55.39 | 62.44–62.46 |
| 0.8B | 128 | 6.05–6.14 | 9.94–10.12 | 55.61–55.69 | 62.52–62.63 |
| 0.8B | 512 | 15.82–15.94 | 16.64–17.02 | 56.88–56.96 | 62.68–62.75 |
| 2B | 16 | 10.36–10.55 | 20.08–20.63 | 112.36–112.56 | 143.16–143.29 |
| 2B | 128 | 12.02–12.19 | 20.67–20.83 | 112.59–112.78 | 143.32–143.37 |
| 2B | 512 | 36.15–36.41 | 36.86–37.01 | 113.41–113.48 | 143.43–143.58 |
| 4B | 16 | 23.43–23.44 | 44.62–44.84 | 271.90–272.94 | 312.33–312.34 |
| 4B | 128 | 28.25–28.27 | 45.36–45.41 | 272.28–272.33 | 312.39–312.59 |
| 4B | 512 | 83.12–83.16 | 84.47–84.83 | 275.08–275.35 | 312.98–313.08 |

**其他输入长度**。上表的输入长度都能被 16 整除。另在 [128–143 token 逐长度测试](replays/evidence/graph-checkpoint/hyperflare-bf16/warp-tiles/)中，与上一版 MuxRT 相比，预填充尾行共享权重读取后，输入 143 个 token 时 0.8B、2B、4B 的首 token 时延分别降低了 24.1%、29.5%、30.3%。其中 4B 从 102.53–102.68 毫秒降至 71.54–71.56 毫秒。输入 128 个 token 时，4B 的时延则略有增加。

另测 4B 的[可选矩阵尾行方案](replays/evidence/graph-checkpoint/hyperflare-bf16/whole-prefill/)，输入 143 个 token 时，首 token 延迟从 MuxRT 默认方案的 **71.40–72.01 毫秒降至 38.97–39.13 毫秒**。输入 128 个 token 时，平均慢了 1.5%。两种方案在 160 个输入中有 2 个首 token 不同。上表与 Hyperflare 对比时，4B 使用默认方案。

**384 题答对数与显存采样峰值**。该题集参与过执行计划筛选。“丢失正确题”指 Hyperflare 答对而 MuxRT 答错的题数。横线表示缺少可比的显存采样。

| 模型 | MuxRT 答对 | Hyperflare 答对 | 丢失正确题 | MuxRT MiB | Hyperflare MiB |
|---|---:|---:|---:|---:|---:|
| 0.8B | 109 | 106 | 0 | 1,648 | 1,658 |
| 2B | 131 | 130 | 2 | 5,776 | 3,814 |
| 4B | 185 | 188 | 3 | 13,490 | — |

[0.8B 安装包复测](replays/evidence/graph-checkpoint/hyperflare-bf16/installed-5ea78f6a/)关闭可选层缓存后，MuxRT 与 Hyperflare 显存采样峰值分别为 **1,520 和 1,658 MiB**。MuxRT 保留全部 109 道必保题，24 项时延检查通过。Hyperflare 有 1 题的对数概率发生变化。

在[另一组 0.8B 开发版测试](replays/evidence/graph-checkpoint/hyperflare-bf16/process-alternation/)中，MuxRT 启用可选层缓存。逐请求交替、输入 512 个 token 时，后续 15 步耗时为 **50.13–50.30 ms**，Hyperflare 为 **62.74–62.79 ms**。显存采样峰值分别为 **2,256 和 1,658 MiB**。关闭调度成本缓存后，Hyperflare 仍有两道题的分数波动。

**2B 新方案答对 136/384 题，保留了两次 Hyperflare 测试和默认 MuxRT 答对的全部题目。** 4B 答对 190/384 题，仍漏掉 1 道 Hyperflare 答对的题。Hyperflare 重复运行时部分题目的对数概率发生变化，发布验收仍未通过。

<details>
<summary>12 月 24 日复核 · Qwen3.5 的预填充方案与 Hyperflare 对比</summary>

[2026 年 12 月 24 日的记录](replays/evidence/graph-checkpoint/hyperflare-bf16/block-policies/)使用同一张 RTX 5060 Ti、相同权重和输入、BF16 权重及 KV 缓存、单会话贪心解码。AxonMill 为每个检查点固定一种方案，MuxRT 使用同一执行程序。Hyperflare 0.7.8 沿用同卡分时测试存档，本轮未重跑。

| 模型 | 引擎与方案 | 首 token (ms) | 后续 15 token (ms) | 答对 / 384 | 漏题（本次对照 / 历次并集） | 时延达标 |
|---|---|---:|---:|---:|---:|---:|
| 2B | Hyperflare | 36.61–37.12 | 143.48–143.54 | 130 | — | — |
| 2B | MuxRT · scalar | 36.88–36.89 | 113.47–113.52 | 131 | 2 / 3 | 11/12 |
| 2B | MuxRT · matrix | 36.07–36.78 | 113.31–113.32 | 130 | 2 / 4 | 11/12 |
| 2B | MuxRT · delta-matrix | 36.33–36.60 | 113.29–113.46 | 132 | 2 / 3 | 12/12 |
| 2B | MuxRT · gqa-matrix | 36.21–36.23 | 113.28–113.31 | 133 | 1 / 2 | 12/12 |
| 2B | MuxRT · ffn-matrix | 36.07–36.19 | 113.29–113.38 | 136 | 0 / 1 | 24/24 |
| 2B | MuxRT · matrix + graph | 36.10–36.88 | 113.28–113.37 | 136 | 0 / 0 | 24/24 |
| 4B | Hyperflare | 84.47–84.83 | 312.98–313.08 | 188 | — | — |
| 4B | MuxRT · scalar | 83.53–84.06 | 275.46–275.49 | 185 | 3 / 4 | 12/12 |
| 4B | MuxRT · matrix | 83.22–84.00 | 274.82–275.14 | 189 | 1 / 2 | 12/12 |
| 4B | MuxRT · delta-matrix | 83.02–83.91 | 274.75–275.47 | 188 | 2 / 3 | 12/12 |
| 4B | MuxRT · gqa-matrix | 83.05–83.27 | 274.80–276.58 | 188 | 2 / 3 | 12/12 |
| 4B | MuxRT · mixer-matrix | 83.16–83.96 | 274.75–275.05 | 189 | 1 / 1 | 24/24 |
| 4B | MuxRT · mixer-matrix + graph | 83.03–83.85 | 274.78–275.92 | 190 | 1 / 1 | 24/24 |

[分阶段复测](replays/evidence/graph-checkpoint/hyperflare-bf16/stage-tails/)在 2B 上仅对前馈网络使用矩阵尾行，在 4B 上仅对注意力和递归部分使用矩阵尾行。分阶段方案每行合并 Torch Export 和 ONNX 的 24 项时延检查，使用上表相同的 Hyperflare 存档。

2B 仅在前馈层使用矩阵计算时，按图舍入使答对数从 136 降至 130。改为[所有阶段都使用矩阵计算并按图舍入](replays/evidence/graph-checkpoint/hyperflare-bf16/rounding-pairs/)后，答对数回到 136。Torch Export 和 ONNX 的输出一致，两个入口各通过 12 项时延对照。

时延列为输入 512 个 token 时的两轮中位数范围，每轮预热 2 次后测 8 次。时延达标数按 16、128、512 三种输入长度、两个阶段和两轮逐项比较，用时不超过基线即达标。delta-matrix 合并 Torch Export 和 ONNX 的范围，两条路径各通过 12 项。漏题列依次统计 MuxRT 漏掉的重建版基线正确题数、合并新旧两版基线后漏掉的不同题数。384 题用于开发选型。

</details>

**MuxRT 显存优化。** 关闭可选层缓存后，[单独对比新旧版本](replays/evidence/graph-checkpoint/hyperflare-bf16/tied-allocation/)，按词表无损编码后的实际大小分配显存，0.8B 的采样峰值从 **1,648 降至 1,520 MiB**，2B 从 **3,792 降至 3,568 MiB**，4B 从 **8,338 降至 8,018 MiB**。90 条响应逐字节一致。本次未重跑 Hyperflare。

<details>
<summary>输入 512 个 token 时的低显存预算测试</summary>

[单独复测 MuxRT](replays/evidence/graph-checkpoint/hyperflare-bf16/view-credit/) 时，各模型均选用第一档可选层缓存。Hyperflare 列沿用上表的存档数据。此预算下，4B 解码 15 个 token 比 Hyperflare 多用约 17 毫秒。360 条计时响应的 token ID 和对数概率均与前版 MuxRT 一致。

| Qwen3.5 | MuxRT 峰值（MiB） | MuxRT 首 token（ms） | MuxRT 解码（ms） | Hyperflare 解码（ms） |
|---|---:|---:|---:|---:|
| 0.8B | 1,616 | 15.78–16.53 | 56.10–56.20 | 62.68–62.75 |
| 2B | 3,728 | 36.01–36.61 | 132.63–132.76 | 143.43–143.58 |
| 4B | 8,210 | 83.17–83.34 | 330.02–330.17 | 312.98–313.08 |

</details>

- **0.8B** 使用[安装后的 0efcfcf2 候选包](replays/evidence/graph-checkpoint/hyperflare-bf16/installed-0efcfcf2/)。两种 AxonMill 导入方式分别启动独立的 Hyperflare 进程，关闭可选层缓存，交替请求两端。24 项时延比较均达标。Hyperflare 两次选择的答案一致，但有一道题的对数概率不同，未通过严格复现检查。 [后续七轮测试](replays/evidence/graph-checkpoint/hyperflare-bf16/scheduler-policies/)在三种调度策略下均复现了对照分数波动，MuxRT 每轮都保留了对照答对的全部题目。
- **0.8B 复现性。** [另做的四轮双引擎测试](replays/evidence/graph-checkpoint/hyperflare-bf16/checkpoint-budget/)中，MuxRT 答对 109/384 题，Hyperflare 答对 106/384 题，MuxRT 通过全部 48 项时延检查。关闭调度器可选检查点的额外计算后，Hyperflare 仍有两轮分数变化。
- **导入一致性**单独验证。三个模型均通过直接加载、Torch Export 和 ONNX 各回放 848 条响应，同一模型的三组输出逐字节一致，也保留了下文所列的错题。
- **2B** 的 Torch Export 和 ONNX 均采用[双引擎交替请求](replays/evidence/graph-checkpoint/hyperflare-bf16/paired-2b/)。表中为默认配置。关闭可选层缓存后，采样显存从 5,776 降至 **3,792 MiB**，Hyperflare 为 3,814 MiB。输入 512 个 token 时，解码吞吐增幅降至 **6.8%**。两种配置各通过 24 项时延检查，漏掉相同的两道对照正确题。关闭可选缓存的测试中，Hyperflare 有一道题的分数发生波动。
- **4B** 的两份 BF16 权重超过可用显存，因此在[同一张显卡上分时测试](replays/evidence/graph-checkpoint/hyperflare-bf16/staged-residual/)。直接加载与已存档的 Hyperflare 记录对比，12 项时延检查均达标。MuxRT 显存采样来自早期版本。合并本次与历史对照的正确答案后，MuxRT 在 2B 上漏掉 3 题，在 4B 上漏掉 4 题。

[实测记录与测试配置](docs/benchmarks.md)

</details>

## 许可证

项目采用 Apache-2.0 许可证。
