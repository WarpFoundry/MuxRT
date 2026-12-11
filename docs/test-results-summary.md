# MuxRT 测试结果汇总

本文汇总开发期间已归档的测试结果，作为清理中间产物后的索引。所有数字都来自仓库内已提交的文档和证据，逐项给出出处；原始逐请求数据在 `replays/evidence/`。

不在本文范围：未归档进仓库的实验中间产物（构建日志、候选运行的逐次输出、临时包）已被清理，不再可追溯。结论以本文引用的已归档证据为准。

## 测试环境

- 记录日期 2026-11-26，Intel Core Ultra 7 265K，主存约 31 GiB，RTX 5060 Ti 16 GB（本机实测 16311 MiB）。
- Python 3.12.13，PyTorch 2.8.0+cu128，CUDA 12.8，Transformers 5.5.4 仅用于 tokenizer。
- 后续阶段另有 Intel Arrow Lake NPU 的验收，见 `docs/acceptance.md`「首版 GPU 与 NPU 验收矩阵」。

出处：`docs/results.md:3`。

## 证据目录

| 目录 | 已提交文件数 | 内容 |
|---|---:|---|
| `replays/evidence/stage-composition/` | 3702 | 阶段组合、插件边界、请求归属的逐项验收 |
| `replays/evidence/small-gpu/` | 143 | 小显存 GPU 下的截止时间分级与准入 |
| `replays/evidence/dspark-qwen3-8b-fp8/` | 84 | Qwen3-8B-FP8 DSpark 解码 |
| `replays/evidence/dspark-qwen3-4b/` | 69 | Qwen3-4B DSpark 解码与历史提议 |
| `replays/evidence/speculative-decode/` | 64 | 推测解码对照（8B 短/长面板等） |
| `replays/evidence/intel-npu/` | 50 | Intel NPU 分类与去噪 |
| `replays/evidence/dflash-decode/` | 39 | DFlash 解码 |
| `replays/evidence/4b/` | 29 | Qwen3.5-4B 的保真度、生成与任务指标 |
| `replays/evidence/mtp-decode/` | 13 | Qwen3.5 原生 MTP |
| `replays/evidence/qualification/` | 6 | 资格面板 |
| `replays/evidence/edge-speculation/` | 1 | 边缘推测 |

另有验收叙述 `docs/acceptance.md`（175 个小节，逐项记录每次改动的验收），以及三份汇总：`docs/results.md`、`docs/speculative-decoding-results.md`、`docs/multi-model-execution.md`。

## 一、六个本机模型

每个模型独立进程重新加载；生成任务要求只回答 6 × 7，分类任务询问包裹收件人（候选 Marie、David）。单个请求只验证执行路径。

| 模型 | 执行结果 | setup | 执行 | 进程峰值 RSS | 张量显存峰值 |
|---|---|---:|---:|---:|---:|
| Qwen3.5-0.8B | 42 | 2.97 s | 1.47 s | 2,135 MiB | 1,500 MiB |
| Qwen3.5-4B | 42 | 2.10 s | 6.02 s | 2,635 MiB | 8,234 MiB |
| Qwen3.8-27B | 42 | 2.62 s | 95.72 s | 3,826 MiB | 11,208 MiB |
| Kev-0.8B | Marie，0.98582 | 2.81 s | 1.37 s | 1,814 MiB | 1,034 MiB |
| Kev-4B | Marie，0.99527 | 1.89 s | 4.95 s | 1,901 MiB | 7,041 MiB |
| Kev-27B | Marie，0.99853 | 2.90 s | 35.59 s | 1,917 MiB | 11,068 MiB |

注意：Qwen3.8-27B 每次生成需重新流入未驻留层，首次冒烟测得 135.80 s，再测 95.72 s，主机文件缓存和竞争会影响结果。出处：`docs/results.md`「六个本机模型」。

## 二、全局调度与插件

出处均为 `docs/results.md`「全局调度与插件」。

- **前后台并发。** Qwen-0.8B 的 GPU 长生成、同模型前台短生成与 Kev-0.8B 的 CPU 分类同时提交；前台在块边界插入，后台恢复后每个 token 与单独运行一致。CPU 与 GPU 工作项在途区间重叠 191.945 ms（含宿主派发到应答的时间）。取消请求收到释放确认。证据：`replays/evidence/scheduler.json`。
- **可合批 decode。** 三条不同长度的生成请求（各 24 token）用两行或三行批次推进，均与逐个执行一致。证据：`replays/evidence/decode-batch.json`。
- **两种策略对比。** 20 个前台 + 4 个后台任务，两策略均全部完成。交互优先：前台首次派发 P95 725.4 ms、响应 P95 3031.7 ms；轮转：591.0 ms、2897.4 ms。本轮轮转两项更低；每策略仅一次混合负载，不据此确定通用最优。证据：`replays/evidence/policies.json`。
- **驻留与驱逐。** 30 MiB 限额下强制两个各预留 24 MiB 的 CPU 示例进程交替驻留，验证归还额度、卸载和重载。证据：`replays/evidence/eviction.json`。
- **CPU+GPU 混合。** 单层 CPU + 其余层 GPU 与纯 GPU 生成相同的 32 个 token，主激活传输 450,560 字节；会话迁移快照 19,640,682 字节，导出 20.45 ms、导入 5.67 ms，恢复后答案 42。证据：`replays/evidence/extensions.json`。
- **n-gram 草稿 + CUDA 图。** 与普通贪心一致，提议 22、接受 22，投影图重放 11 次；另有强制部分拒绝的缓存回滚回归测试。
- **NPU。** 初次无授权探测时 `/dev/accel/accel0` 返回 `EACCES`；后续在临时设备授权下运行了 Intel NPU 分类和去噪，并恢复了权限。本机未发现可用 TPU。

## 三、Qwen3.5-4B 剪枝与量化（评测面板）

出处：`docs/results.md`「普通生成」「任务指标」。

- 普通生成（固定提示、贪心最多 12 token、三次热态中位数）：原始、全宽融合、剪枝+INT8 的首条请求依次 5.84、6.46、4.33 s；热态 prefill 41.7、48.7、46.3 ms；热态 decode 278.8、274.6、262.2 ms。
- 任务指标：原始与融合各 3/3、2/2；**剪枝+INT8 为 0/3、0/2**。样例只用于检查真实调用链，领域级成功率需要更大面板。
- 保真度分：融合 100.00，剪枝+INT8 39.39；单独 INT8 快筛 99.94；单独保留 87.5% 通道 38.89。

## 四、推测解码

出处：`docs/speculative-decoding-results.md`、`docs/multi-model-execution.md`。以下 tok/s 均为 decode 吞吐。

### 4.1 Qwen3-8B-FP8 + DSpark（常驻图）

| 面板 | 最快上游 DSpark | MuxRT（安装版，batch 1） | 比值（配对 95% 区间） | 与最快上游输出完全一致 |
|---|---:|---:|---:|---:|
| 14 条 × 3，上限 64 | 107.40 | 174.18 | 1.62×（1.58–1.67） | 42/42 |
| 32 条混合 × 2，上限 256 | 60.33 | 100.00 | 1.66×（1.64–1.67） | 64/64 |

- 8B 短面板：官方全跨度 DSpark 与 MuxRT 线性验证均为每轮 5.44 个 token，42/42 输出一致；单轮耗时 50.69 ms → 29.57 ms。安装树每轮 5.96 个 token、30.02 ms。长面板上更宽的树 104.11 tok/s，小树 106.30 tok/s，即最短面板的最优宽度不适合当通用默认。（`docs/multi-model-execution.md:200`）
- 上游对照使用原始 BF16 draft，全块配置在两个面板上都更快；上游全块配置在长面板上只与阈值版上游参考一致 46/64。

### 4.2 与上游的可复现对比

| 目标 | 方法与参照 | 负载 | 上游 | MuxRT | 输出一致 |
|---|---|---|---:|---:|---:|
| Qwen3-4B BF16 | DSpark vs DeepSpec | 14×5，64 | 150.30 | 155.99 | 70/70 |
| Qwen3-8B-FP8 | DSpark vs DeepSpec | 14×5，64 | 82.38 | 94.06 | 70/70 |
| Qwen3-8B-FP8 | DSpark vs DeepSpec | 32×2，256 | 54.80 | 59.62 | 64/64 |
| Qwen3-4B BF16 | 一代 DFlash vs z-lab Transformers | 14×5，64 | 134.85 | 135.08 | 70/70 |
| Qwen3-4B BF16 | 一代 DFlash vs z-lab Transformers | 16 混合×5，64 | 80.20 | 80.39 | 80/80 |
| Qwen3-4B BF16 | 提示查找 vs Transformers 5.15.0 | 32×2，256 | 55.61 | 58.56 | 64/64 |
| SmolLM2-1.7B | 提示查找 vs Transformers 5.15.0 | 32×2，256 | 112.31 | 120.50 | 64/64 |
| SmolLM2-135M | 提示查找 vs Transformers 5.15.0 | 16 混合×3，64 | 201.35 | 202.76 | 48/48 |
| Qwen3.5-0.8B | 原生 MTP（INT8 词表）vs SGLang 0.5.10 | 8 GSM8K×16，64 | 266.52 | 290.12 | 128/128 |
| SmolLM2-1.7B + 135M 草稿 | 独立辅助 vs Transformers 5.24.1 | 16 混合×3，64 | 79.38 | 106.34 | 48/48 |
| SmolLM2-1.7B + 135M 草稿 | 独立辅助 vs Transformers 5.5.4 | 同上，独立环境 | 82.15 | 105.48 | 48/48 |

### 4.3 Qwen3.5-0.8B 原生 MTP（8 条 GSM8K + 其余各 2 条，每条生成 64 token × 3）

| 配置 | decode tok/s | 与最快上游 MTP 输出一致 |
|---|---:|---:|
| SGLang 0.5.23 MTP，宽度 2 | 316.80 | 48/48 |
| SGLang 0.5.23 MTP，宽度 4 | 292.54 | 36/48 |
| SGLang 0.5.23 普通 | 246.92 | 30/48 |
| MuxRT 宽度 2，BF16 提议 | 277.18 | 30/48 |
| MuxRT 宽度 2，INT8 提议词表 | 308.83 | 30/48 |
| MuxRT 宽度 4，INT8 提议词表 | 312.67 | 33/48 |
| MuxRT 宽度 2，INT4 提议词表 | 329.67 | 36/48 |

### 4.4 未达到或存在保留的结果

- **Qwen3-8B-FP8 + 公开 block-16 DFlash 草稿**（16 条混合、3 重复）：SGLang 0.5.23 为 92.66 tok/s，作者 Transformers 循环 78.34。MuxRT 常驻目标图 79.54（与作者序列一致 48/48，与 SGLang 一致 24/48），W4A16 草稿 84.55，融合残差目标图 + W4A16 草稿 85.65（与作者序列一致 21/48，与 SGLang 一致 15/48）。**MuxRT 低于 SGLang 服务，最好的一档约为其 0.92 倍；融合残差配置速度更快但输出一致性明显下降。**
- **Qwen3-4B DFlash 服务**：MuxRT 最快变体 85.54 vs SGLang 91.56 tok/s，完整输出一致 11/16。
- **Qwen3.5-4B 原生 MTP**：SGLang 70.68，MuxRT 70.87（BF16）/ 76.26（INT8 提议词表）；与 SGLang MTP 完整输出一致 9/16。SGLang MTP 自身与其普通目标一致也只有 9/16。
- **Qwen3-4B EAGLE3（3 个提议）**：MuxRT 57.73（BF16）/ 60.69（W8A8 草稿），SGLang 0.5.10 重复测得 59.45；两个 MuxRT 配置输出一致，但与 SGLang 在 10/16 个不同混合提示上一致。
- **历史优先策略（Qwen3-4B 留出面板）**：先查请求本地后缀再用学习草稿，图吞吐 99.96 → 96.89 tok/s；配对 95% 区间 0.953–0.982，即变慢。该策略保持可选。
- **限制说明**：重复请求共享提示；输出完全相等与基准任务准确率是两回事；单次实测受桌面负载波动影响。

## 五、验收叙述的覆盖范围

`docs/acceptance.md` 以每次改动一节的方式记录验收，主题包括（节选）：插件绑定与解码器内存生命周期、占用算力队列上的准入、每次 pass 调度成本与会话私有草稿状态、独立放置与仅目标验证、阶段本地内存提供者、全机硬截止唤醒、跨模型阶段共享的轮次提供者、阶段放置与请求私有预填交接、实例启动期阶段校验、ASR 特征交接、跨设备队列的测量式调度、一个发布的多配置部署、固定容量副本的轮次预算、安装的阶段提供者、协作轮次、流式输入、语音解码器与共享嵌入输入提供者、混合设备资格、执行层与物理内存域。逐节原文与证据链接见该文件。

## 六、已知缺口

- 现在可以一次跑完：`cargo test --workspace --locked` 加 `python3 -m tests`（后者需先 `cargo build --workspace --all-targets --locked`）。但仓库内仍没有归档的 CI 运行日志，"测试通过"的依据仍是各验收节与证据 JSON。
- 若干吞吐指标低于历史最好值，见 4.4；单次测量未做长期稳定性复测。
- 剪枝+INT8 的 4B 模型任务成功率 0/3、0/2，量化/剪枝的质量问题属于独立项目，不在 MuxRT 引擎范围内。
