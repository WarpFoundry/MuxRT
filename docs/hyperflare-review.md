# 从 NVIDIA Hyperflare 看 MuxRT 和 AxonMill 的边界

这份调研记录保留当时的取舍。当前实施进度见[逐项对照](hyperflare-adoption.md)，发布条件以[Hyperflare 基线验收](requirements.md#hyperflare-基线验收)为准。

本文记录架构调研时的设计取舍。当前 BF16 文本模型的实测对照见[实测索引](../replays/README.md)。

调研日期 2026-12-22。原 NVIDIA/flare-local-inference 链接已跳转到 NVIDIA/hyperflare-inference。本文固定[引擎 b55f58a3（12 月 21 日）](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/README.md)和[配方 00a856af（12 月 22 日）](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/README.md)，分别检查文档、实现和测试入口。两个快照独立取样，未验证它们可以组合构建。本地对照为 MuxRT 5273e964、AxonMill fc966a6。本文没有运行 Hyperflare，没有把它的吞吐量当成 MuxRT 的预测值。

## 结论与取舍

建议继续双项目路线，把离线和在线之间最重要的交付物定义为**一组带容量、状态和资源约束的可执行步骤**。逻辑图用于分析依赖，物理执行计划用于说明这台机器能跑什么，运行时决定当前请求怎样使用它们。只保留一份静态优化后的模型文件，表达不了队列变化、缓存复用、取消和资源竞争。让在线调度器理解每个模型的前向语义，又会把模型适配工作推回引擎。

Hyperflare 官方将自己定位为面向本地长会话、编程代理和工具调用的研究原型，当前 README 列出 SM103、SM120、SM121。与本机 RTX 5060 Ti 的 SM120 有交集。它选择了有限硬件和有配方的模型，不能据此推导出任意 ONNX 图都可自动优化、任意 Blackwell 显卡都能装下同一个包，或性能普遍超过通用引擎。[官方定位](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/README.md)

## 一次前向如何跨过构建与运行边界

| 环节 | 源码核查 | 对两个项目的意义 |
|---|---|---|
| 声明模型 | [Recipe](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/ignition/declaration.py#L237) 描述检查点、可用配置和资源成本。[独立模型仓库](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/recipes/qwen38_dense/recipe.py#L309) 负责具体准备流程，另有权重、状态布局与前端代码。 | 把少数无法从图推导的语义交给可选适配器。通用图继续直接导入。 |
| 准备和择优 | [Ignition 组合实测](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/ignition/preparation/composition_tuning.py#L161) 先准备候选和预热，再比较已编译的完整组合，记录几何、数值约束、负载、候选身份和常驻开销。[临时空间](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/ignition/preparation/scratch.py#L57) 显式处理并行计划的资源。 | AxonMill 保留多策略接口。候选能否同时驻留、切换是否改变缓存布局，应和性能一起评估。 |
| 交付执行程序 | [PreparedGraphBundle](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/ignition/preparation/graphs.py#L43) 关联图、缓冲区和资源所有者。[Python 导出边界](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/ignition/preparation/runtime_core.py#L461) 将声明交给 Heliopause。[Rust 导出器](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/heliopause/src/export/capture.rs#L1160) 检查 CUDA 节点、参数和边。 | MuxRT 的 CUDA 后端可以提供独立的离线物理构建器。通用优化器不必解析驱动私有数据，也不应写死模型名。 |
| 启动 | [装载选择](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/runtime_core/deployment_select.rs#L2371) 结合硬件和内存约束选择部署。[模型契约](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/model-contract.md#ownership-and-bootstrap) 要求验证容量、输入输出、缓存与步骤覆盖。允许启动阶段在预编译候选间定值。 | 安装时生成本机可用的执行目录。缺能力在装载时诊断，超容量在请求准入时处理。 |
| 服务 | [候选选择](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/scheduler/policy.rs#L4043) 根据队列、成本和可行性挑选工作。[原生启动](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/cuda.rs#L1020) 使用 CUDA Driver API 发射图。 | 运行时独占会话、资源、调度与提交。策略回调、编译器、模型源代码留在离线端。 |

这里有三种不同的图。Torch Export 和 ONNX 表示逻辑计算，AxonMill 的增量计划描述哪些状态能复用、哪些输出可以缩小，CUDA Graph 记录设备具体执行依赖。Hyperflare 从配方编译并捕获物理执行程序。本次检查的主路径没有通用 ONNX 转换器。它对双入口路线的支持在于证明可以把准备和服务分开，通用图语义仍需自行解决。

## 值得优先借鉴的四点

### 1. 预先声明可执行步骤，在线按请求选用

[调度设计](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/docs/scheduling-runtime-design.md) 区分普通预填充、最后一段预填充、解码、混合执行，以及初始化、恢复和快照等工作。调度器能在有限集合上做动态选择。以普通生成请求为例，尚有后续提示词时可以省略最终采样，最后一段才需要产出首 token。很多请求共享同一种计算步骤，每次绑定不同位置、长度和页表。

MuxRT 已有[前缀计划](../extensions/graph-cuda/prefix.cuh)、[多请求行绑定](../extensions/graph-cuda/token_batch.cuh)与[路由制品](graph-runtime.md)。但[当前解码图](../extensions/graph-cuda/decode_graph.cuh#L97)在活跃路径中启动捕获、结束捕获、更新已有 executable，更新失败时重新实例化。[启用条件](../extensions/graph-cuda/worker.cu#L742)还要求单会话、连续历史等。把这些条件直接放宽会冒用错误地址或错误状态的风险。

建议保留解释执行作为正确性参照，在现有版本化计划上增加可选步骤目录。每项声明阶段、输入约束、容量、读写状态、临时空间峰值、所需设备能力和失效条件。创建资源时由后端绑定稳定缓冲区，令位置、有效长度和请求页表成为输入。先验证同一覆盖范围内稳态无需重新捕获，再测延迟。此前[本机重叠测量](../replays/evidence/graph-checkpoint/step-overlap/)显示 CPU 准备大多已被 GPU 掩盖，不能预先把减少捕获折算为解码收益。

### 2. 把动态批处理拆成三项容量约束

[打包预填充](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/docs/packed-prefill-design.md#31-graph-descriptor-geometry)分别限制并发请求数 B、单个请求贡献的最大行数 W、所有请求合计的行数 P。[输入打包](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/model/packing.rs)和[批次选择](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/scheduler/policy.rs#L3060)在不同层复核可行性。

例如 B=4、W=256、P=512。四条请求各 200 行都满足单请求限制，合计 800 行却不可行。256、128、96、32 刚好可装入。若另有一条请求只剩 32 行就能出首 token，调度器还需要权衡首 token 延迟与正在解码的请求等待时间。这个例子只演示容量，没有声称得到最优批次。

MuxRT 应让离线端提供合法集合与成本样本，在线端先验证状态布局、页数和预算，再比较可交付工作量、预计占用时间与等待。参考[成本采样](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/scheduler/cost.rs#L21)区分设备执行、前置依赖等待和端到端时间。不要把整套效用函数移植过来。先用相同到达序列回放长短混合流量，报告吞吐、P95 首 token 和逐 token 延迟、最长等待、显存峰值以及被拒请求数。单请求性能继续单列。

### 3. 把恢复点定义在已消费的 token 上

[GPU 前缀缓存](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/docs/gpu-prefix-cache.md)把已经进入所有模型状态的 token、已采样待消费的 token 与用户可见输出分开。完整前缀命中时，恢复最后的隐藏向量并执行恢复采样步骤。新请求使用自己的采样配置。分叉时父检查点保持不可变，后缀使用私有页。[缓存所有权](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/cache.rs#L757)管理引用，[快照规划](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/scheduler/checkpoints.rs#L1654)管理何时捕获。

例如输入 A、B 后采样出 C，此时 KV 可能只包含 A、B。把 C 计入已消费长度会漏算，恢复时既重放 B 又使用完整快照会重复计算。如果服务因停止串隐藏一部分输出，可见字符串长度更不能充当缓存位置。

MuxRT 已有[续写语义](../extensions/graph-cuda/generation.cuh#L63)与[分页提交](../src/platform/native/include/muxrt/tensor_pages.hpp)。应从这里定义统一恢复契约，包括权重与状态布局身份、已消费位置、待消费输出、状态槽和完成事件。优先覆盖完整命中、页内分叉、取消后重试、旧完成事件迟到。只有完整状态可恢复的计划才宣称支持分叉。不能从现有续写功能直接推断已支持跨请求检查点。

### 4. 让精度回退可以分层定位

官方[诊断路径](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/docs/direct-execution.md)可切换原生服务、Python 驱动已捕获图、直接调用准备好的前向，以及关闭编译。其[配方验证脚本](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/qualify/compiled_replay.py)有对比编译回放与原始计算的实例。[验证方法](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/docs/verification.md)另把顺序不变量与跨参与者时序分开验证。

建议复用一份固定 token 序列逐层比较原始前向、两个归一化入口、无优化增量执行、已选计划和原生服务。每步固定输入，记录首个分叉的位置、候选 token 排名和分差、状态长度、计划及权重身份。首次分叉后继续用相同前缀做对照，避免把生成历史变化误判成后面几层的误差。最后再用自由生成评估实际答案。能直接定位归一化错误、状态错误、数值误差和输出处理差异，避免为了几题差异长期改某个算子。

## 哪些设计不宜照搬

- **不强制提交模型配方。** 官方配方仓库 README 按其口径列出 26 个配方，包含变体。它们负责状态声明、权重映射和模型组合。对 MuxRT，能由图推导的部分继续自动完成。自定义算子没有已知内部语义时，可先依据声明的形状、读写副作用和布局优化周围区域。缺少这些声明就保守设为边界。不要让配方接管在线内存分配、排队或取消。
- **不直接把 GPU 地址当跨设备交付协议。** [运行时核心限制](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/docs/runtime-core-design.md#8-limitations)指出，部分不透明资源必须在记录地址装载，特定 SM120 TMA 路径还可能带来约 3.6 GiB 的每上下文设备开销。这只适用于文档说明的条件。MuxRT 可以先持久化逻辑图和绑定规则，本机启动时建立设备图，分别记录冷启动成本与稳态收益。若未来分发设备二进制，需要独立的来源校验和兼容性检查。
- **不因 Rust 改写现有执行器。** 有价值的是资源所有权、异步完成与回收顺序，以及运行期不依赖模型开发环境。已有原生实现可以满足这些约束。将来 AMD 或昇腾可按能力实现各自的执行计划，首版继续只验证单 NVIDIA GPU。
- **不照搬性能结论。** [打包预填充的动机实验](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/docs/packed-prefill-design.md#1-problem)测的是特定 GB10 上的 MoE 层分片，无法推算本机 BF16 整机吞吐。[官方性能方法](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/docs/performance-work.md)要求把图级诊断和正式服务测量分开。没有核实可直接匹配本机两套 BF16 检查点、vLLM 与 SGLang 配置的三方公开数据。

## 双项目交付顺序

| 顺序 | AxonMill | MuxRT | 判断是否完成 |
|---|---|---|---|
| 已验证的基础 | 从 bf16-graph-v1 的两份数据文件生成增量计划 | 离线适配器写逻辑图，物理构建器复核计划并生成部署 | [双入口复验](acceptance.md)覆盖两套已有检查点。前端代码仍位于 MuxRT 构建工具，文本打包和自动选优还保留原路径。 |
| 第一优先 | 给每种候选声明输入范围、状态读写、临时空间和身份 | 按现有执行计划注册步骤、校验缺失变体、在启动期完成可复用绑定 | 冻结执行器、前端和算子注册表，用未适配且语义已覆盖的自回归拓扑跑两个入口。验证整段与分块、增量与全量、取消与续写，记录进入稳态后的捕获次数。 |
| 第二优先 | 产出随容量变化的完整步骤实测成本，保留外部候选接口 | 基于实际请求组批、选择步骤、执行状态提交与资源回收 | 同卡运行两个部署，长短请求交叉到达，验证资源上限、无串扰、恢复正确、无饥饿。与静态选择比较，分开记录单请求和多请求结果。 |
| 发布 | 固定计划与策略版本，给出每项误差首次出现的阶段 | 用安装产物复跑服务和外部引擎，按失败维度阻止发布 | 同模型、权重、精度、剪枝、采样、投机、缓存、并发与工作量。首 token、后续解码、显存及冻结逐题准确率均按原规则验收。 |

**发布判断仍为预览。** [上一次全量外部对照](../replays/evidence/graph-checkpoint/text-suite/)首 token 通过 8/12，后续 15 步通过 2/12，峰值显存通过 4/4，仍有对照答对而本机答错的题。它早于当前重构。本次资料调研和逻辑图实验不能替代新的发布结果。扩散、多卡和 FP4 不加入本轮工作。

## 复用决策与首版边界

2026-12-22 更新。仅借鉴设计和验证方法。MuxRT 独立实现调度、执行、缓存和请求管理。Hyperflare 只作为独立进程做本机对照，不链接 Helios，不读取对方的 Runtime Core，不通过其 API 代执行。首版范围为单卡 BF16 自回归文本生成。下表是设计建议，不能当成已实现的功能清单。

| 优先级 | 可借鉴的设计 | 本项目已有入口 | 最小可验证结果 |
|---|---|---|---|
| P0 | 逻辑图和目标能力分别交付 | AxonMill 的逻辑图、前缀检查与计划选择 | 纯图可离线规划，目标报告独立绑定图、权重和执行器。替换任一项后拒绝陈旧报告。 |
| P0 | 离线提供有限步骤集合，在线做可行性选择 | 复用 AxonMill 的 Proposer 接口和 MuxRT 的执行计划，扩展 AxonMill 交付的双计划长度路由 | 第一轮限制为普通预填充、末段预填充和逐步解码。在两张不同拓扑上验证容量边界、状态布局与显存超限，无法证明状态兼容时禁止中途切换。 |
| P0 | 准确率逐层定位 | 对照中间张量与 KV 回放记录 | 用相同前缀对照原始前向、两种导入、全量重算、增量执行和服务输出，输出首次分叉的阶段与位置。最终质量仍用冻结题集。 |
| P1 | 已消费位置、待消费输出和展示进度分离 | `generation.cuh`、`tensor_pages.hpp` 和 `session_slot.hpp` | 整段、分段、取消重试的生成序列一致，释放后不得读取上个请求的状态。先验证单会话恢复，再评估跨请求共享。 |
| P1 | 请求数、单请求行数、总行数三重约束 | `token_batch.cuh`、`tensor_batch.hpp` 和调度器 | 长短请求混合到达，超出任意限制的工作均不提交。报告首 token、逐 token 延迟和最大等待。 |

暂不移植固定虚拟地址捕获、完整 CUDA 图序列化、复杂效用函数、独立模型配方体系。先保持设备运行时和优化策略可独立替换。新增能力必须能在两个以上拓扑上验证，避免为某一模型向引擎写入特殊判断。

**外部实测的准入。** [官方配方目录](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/docs/model-preparation.md)列出 Qwen3.5-0.8B。它可作为本机单独评测的候选，不能替代 Qwen3-0.6B。只有同检查点、同数值配置、同请求和缓存条件、同计时边界的数据才能与 MuxRT 并列。单独记录不支持或未验证的条件，不修改原有 vLLM 与 SGLang 发布门槛。
