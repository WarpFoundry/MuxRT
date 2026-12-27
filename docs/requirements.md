# MuxRT · 模块化端侧推理引擎需求与总架构

**常用入口**　[当前交付边界](#当前交付边界) · [验收规则](#hyperflare-基线验收) · [总架构图](#二总架构图) · [模块职责](#三推理引擎的-10-个模块及其可替换边界)

**仓库与发布**　[MuxRT](https://github.com/WarpFoundry/MuxRT) 和 [AxonMill](https://github.com/WarpFoundry/AxonMill) 在 WarpFoundry 下独立维护，后续提交推送到对应组织仓库。源码同步、安装包验收和创建正式发行版分别记录。

初稿日期为 2026-11-26，产品需求基线于 2026-11-27 确认。本文是本项目产品范围、架构职责和验收口径的权威记录。新增、缩小或移除产品要求，以用户明确变更和对应 Git 提交为准。实现进度、实验结果与候选优化分别记入验收记录、实测记录和方案讨论。

## 当前交付边界

**当前研发顺序（2026-12-22）**　优先让 MuxRT 独立读取标准模型目录中的配置、分词器和 SafeTensors 权重，完成原生自回归推理。构建、测试、基准和运行全程无 Python 依赖。模型适配层负责架构描述和权重映射，复用原生调度、会话与设备执行。AxonMill 独立提供 Torch Export、ONNX 及可选优化制品。先取得同条件整模型数据再决定性能优化优先级。缺少数据时标记待测。

**独立引擎边界（2026-12-22）**　MuxRT 自主实现执行计划校验、计算图执行、请求调度、内存与会话状态管理。Hyperflare 等完整推理引擎仅供架构调研和独立基准对照，产品路径不得将它们作为后端、委托服务或失败时的回退实现。设备插件对接底层设备能力与算子实现。AxonMill 通过公开制品协议交付候选计划，运行时的选择、提交和回滚由 MuxRT 负责。

首版只发布单张 NVIDIA GPU 上的 BF16 自回归文本推理。扩散、ASR、决策与嵌入的历史实现和实验可保留，不要求随包提供或通过首版验收。用户拿到已构建的目录后，
可以直接运行原生文本生成，部署端无需离线构建环境。
从本地权重构建图制品属于独立项目 AxonMill 的离线流程。AxonMill 调用自己的图导入器，MuxRT 不启动外部前端。两种图源均通过同一原生制品接口进入引擎。
原生插件直接加载标准权重是另一条接入路径，按插件声明的支持范围单独验证。

- **AxonMill** 捕获原始前向图，支持 Torch Export 和 ONNX。可替换的策略提出整图计划，
  在目标设备上调用 MuxRT 实测并选择。固定计划和外部策略共用相同的制品协议。
- **MuxRT** 独立校验和执行计划，管理请求、设备内存、KV 状态、调度与取消。
  在线路径无需加载优化器或根据模型名称分支。导入失败时返回错误，不加载框架工作进程。
- **交付验收** 以同条件下的原生执行结果达到 Hyperflare 为首版目标。vLLM 和 SGLang 保留作回归参考。
  设备插件为 AMD 和昇腾保留扩展边界，当前只验收单张 NVIDIA CUDA 显卡。
- **应用接口** 当前提供原生 CLI、Rust SDK 和 Unix 套接字服务。下文 HTTP 接入属于后续设计，旧脚本网关已移除。

## 编译器驱动的硬件感知运行时

**2026-12-22 当前优先级。** 当前迭代聚焦自回归推理。暂停扩散模型的新增接入、优化和发布验收，保留已有实现与证据。先在 NVIDIA CUDA 上跑通 BF16，从 Torch 导出图和 ONNX 两条路径验证预填充、逐步解码、KV 状态、续写和多会话调度。以 Hyperflare 为主基线，在同权重、精度、剪枝、采样、推测解码及缓存复用条件下，准确率不得下降，首 token 和后续解码性能分别达到基线。Qwen4 FP4 专项与 BF16 验收并行推进。优化面向引擎与离线规划器的通用机制，具体模型仅用作验收样例。

**可借鉴机制移植（2026-12-26）**　逐项审查 Hyperflare 的离线编译、运行成本反馈、计划选择、打包预填充、缓存、状态恢复、资源管理和解码机制。对适用于本项目的机制独立实现并在目标硬件上验证，记录收益、退化及未采用原因。AxonMill 负责离线计划与校验，MuxRT 负责原生在线执行。保留单卡 BF16 自回归首版范围、精度约束和独立引擎边界。

### 持续研发目标与 Qwen4 验收（2026-12-27）

详见[本轮开发阶段与完成条件](development-plan.md#当前研发目标2026-12-27)和[输入指纹及验收记录](../replays/evidence/graph-checkpoint/qwen4-fp4-local/)。

总目标是把 Hyperflare 中适用的机制独立实现到 MuxRT 和 AxonMill。逐项在[移植清单](hyperflare-adoption.md)记录来源、适用条件、实现与测试证据，未采用项写明理由。AxonMill 离线生成并验证可替换的执行计划，MuxRT 用无 Python 的原生运行时按硬件、负载和实测成本调度。不得把 Flare 作为后端。阶段提交不能关闭总目标。完成还要求机制协同、多模型对照、逐题精度、发布包、文档和复现检查全部通过。

立即并行推进 Qwen4 FP4 专项，无需等待 BF16 发布验收。保留 BF16 原有门槛。选用本机 NVIDIA Qwen4-35B-A3B-FP4-Local 的原始九分片、索引、配置及分词器，保留 NVFP4、MXFP8 及其余张量的原始类型和缩放参数。禁止改写、重新量化、剪枝、转换精度或换用名称相近的 NVFP4 版本。Flare 如需专用部署制品，记录签名来源、修订和原权重一致性证据。无法证明一致时只记录诊断，不判定达标。

1. 在同一张 RTX 5060 Ti 上，Flare 和 MuxRT 分别独立完成真实文本生成。留存两端版本、启动命令、输入输出 ID、原始权重运行前后摘要和内存占用。
2. 沿用下节相同服务边界、输入档位与精度规则。单并发、贪心、相同上下文、关闭投机和前缀复用，预热后交替测量。每档分别核验预填充、首 Token 和后续解码，MuxRT 耗时中位数均不得超过 Flare，吞吐不得更低。逐题核对答案，不能丢失 Flare 答对的题。
3. 缺少任一引擎实测、模型身份不一致、精度回退或任一档性能落后均保持未通过。不得使用模拟输出、单算子速度或其他模型的数据补齐。

### Hyperflare 基线验收

首版要求 MuxRT 原生引擎达到或超过同机 Hyperflare。下文涉及其他引擎的旧发布条件仅供回归参考。Hyperflare 独立运行，不参与 MuxRT 的构建或推理。

1. 先核对 GPU、模型修订、权重与分词器摘要、激活、KV 和递归状态精度、剪枝、投机、采样、缓存命中、并发、输入 ID 与输出长度。首轮单请求、无剪枝、无投机、无缓存复用。纯 BF16 与混合精度分开记录。缺少可比配置时保留未验收状态。
2. 从 Torch Export 和 ONNX 分别构建，使用同一客户端和等价服务边界，预热后交替测量。沿用本机 16、128、512 token 三档输入，每次生成 16 个 ID。每档首 ID 到达延迟和后续 15 步耗时的中位数均须不高于 Hyperflare。单列设备预填充耗时和峰值显存，不能用设备时间代替服务延迟。
3. 同一带答案测试集逐题核验，准确率不得下降，不丢失对照答对的题。随机输入只测时延。保留多模型隔离、取消和续写验收。不得靠模型名特判或单个算子跑分判定达标。

[现有本机测量](../replays/evidence/graph-checkpoint/hyperflare-baseline/)使用 Qwen3.5-0.8B，权重为 BF16，全注意力 KV 为 FP8。它是混合精度参考，不能代替同条件复测。

**2026-12-20 重构目标（Torch 与 ONNX 双入口）。** 以导出的算子计算图为通用模型入口，让 MuxRT 根据硬件、输入形状和实时资源执行增量推理。对可导出、算子语义和设备实现均已覆盖的新拓扑，开发者只提供原始前向定义和标准权重。验收时冻结引擎和算子注册表，再引入从未适配的拓扑，自动生成制品，用同一原生二进制经 SDK 与共享服务运行。整个过程无需新增模型专属前向、Prefill、Decode 或缓存管理代码。只增加完整模型插件、将整次前向包装为单个节点或手填阶段计划均不满足此项。

**交付边界。** 独立构建工具必须同时接收 PyTorch 的 `torch.export` 计算图和 ONNX 模型。两个前端分别校验算子语义、形状和权重，归一到同一套与来源无关的算子图，复用增量分析、执行计划、原生算子与动态调度。ONNX 可单独导入，无需先转换为 Torch。原生部署不依赖 ONNX Runtime。制品携带有版本的算子图、权重引用、状态与恢复语义、执行计划、可用算子及硬件约束。图描述计算及依赖，执行计划描述阶段、增量更新及安全点。MuxRT 复用现有模型包、`execution_plan` 和 `state_spec` 契约，在装载时完成校验和绑定，在运行时按实际负载选择实现。标准模型仍可直接使用现有原生包。已导出的制品离线运行无需训练框架或外部优化服务。

**适用范围。** 对无法证明增量等价的区域，按可用的原生实现选择完整重算或显式插件，并报告原因和实际执行路径。缺少安全实现时明确拒绝装载。回退结果单独统计。多阶段、迭代和非因果任务保留各自的状态与执行语义。自动接入、数值等价、硬件收益和多模型发布资格分别验收，均沿用下文的产品边界和性能要求。

**两个独立项目，分别验收。** AxonMill 负责 Torch 导出图和 ONNX 的基础导入。MuxRT 负责完整前向和原生制品接口。两种来源的受支持图在制品生成后均可独立运行。引擎验证外部计划及其适用条件，按实时硬件和资源约束选择实现，负责分页、状态提交与回滚、调度和执行观测。对不可信的计划应拒绝或使用已验证的回退，不能无条件采用优化器的声明。

独立离线优化项目研究论文中的跨步依赖分析、前缀稳定性证明、图改写与增量计划生成，以及融合、量化、剪枝、专用算子生成与策略搜索。优化器可以调用公开的导入和推理接口。双方通过有版本的制品和公开接口协作，禁止运行时导入优化项目源码、依赖优化服务或按生成器名称选择路径。冻结引擎后，应能替换制品生产者并重复验证正确性、显存和端到端性能。优化器的分析覆盖率与引擎的执行收益分别统计。

离线优化器允许分别替换候选生成、基于观测的搜索和选择策略。联合验收使用调用方显式指定的可信程序，按制品身份、输入输出和资源约束检查不同方法。仅在内置算法自己的回归测试中要求其特定的候选名称、数量和排序。运行时不接收离线策略程序，图和权重不得指定待执行的外部优化器。

执行计划应显式描述阶段内的数据依赖、阶段之间的合法转换、状态读写及恢复条件。状态的逻辑语义与设备上的物理布局分开。同一前缀可恢复到哪些位置取决于所有必需状态的共同约束。没有证明的历史不能截断复用。非因果计算可以声明迭代阶段，不能默认套用自回归缓存规则。执行计划与原生算子需要分别验收，在不同输入长度、批次和资源压力下对照参考输出，并保持既有精度与性能目标。

**旧实现清理。** 参考 [InferGen](https://arxiv.org/abs/2612.18018) 从前向图推导计算依赖与跨步状态。删除与当前架构冲突的旧代码，包括绕开统一图执行的重复路径、公共核心中的模型特判、重复状态所有者及失去入口的适配层。仍在使用的功能先迁移并验证等价性，再删除原实现、注册和构建引用。保留有独立用途的算子、兼容接口及历史证据。每次迁移记录替代路径、删除范围与回归结果。

## Task execution and shared scheduling

A model package may provide a complete runner or compose compatible task modules. Model type supplies a default. The package declares the executable stages, session state and supported yield points. The global scheduler chooses a compatible instance, execution profile and grant using device time, urgency and physical memory. Model-specific computation stays inside the isolated worker. The four layers and ten ownership boundaries are refined in the [multi-model execution and scheduling plan](multi-model-execution.md).

A release may keep its full implementation fused or expose selected stage capabilities. The load path resolves each selected provider against the stage contract, device and representation before inference. The package owns stage order and performs bound calls inside its worker. The deployment selects a release, the plan identifies its executable combination and profiling envelope, and the instance acknowledges its active bindings and resource grant. A retired instance cannot commit work or release a replacement's grant. Qualification must compare existing optimal profiles on their original workloads, with outputs and end-to-end costs recorded.

## 一、产品定位与自研边界

面向 PC 等端侧设备，提供两个可以独立使用的核心：**全局调度器**统管多个应用、Agent、模型和运行时实例对整机资源的竞争；**自研推理执行器**负责把特定模型在特定硬件上算对、算快。调度器应能拉起多个独立的自研运行时，转发请求，并根据设备状态统筹执行。

**当前迭代优先交付通用执行引擎。** 首版采用单张 NVIDIA CUDA 显卡，AMD 和昇腾只保留设备接口。原生运行时应能直接使用标准权重，无需训练框架。外部优化项目负责架构改造、剪枝、量化、融合搜索、专用算子与模型执行计划生成。引擎验证并装载制品，在运行时按硬件和实际负载选择可用实现。模型仅作为验证载体，新增架构应能通过公开接口接入，无需修改平台核心。

| 优先级 | 通用能力与验收 |
|---|---|
| P0 | 统一执行接口，分离模型与设备逻辑，动态处理形状、批次和执行计划，加载外部制品。验证新增架构不需要在核心引入模型名称或专用维度。 |
| P1 | 统一硬件描述，按形状、类型、硬件和资源分派并缓存算子方案。设备后端支持 cuBLASLt、CUTLASS、FlashInfer 和自定义实现。验证同一模型在不同硬件或负载下的自动选择。 |
| P2 | 共享连续合批、显存池、工作区、图捕获与复用、抢占恢复及多模型配额机制。分页 KV 与分块预填充由适用的任务模块接入。验证持续争用时的前台时限、后台完成量、物理内存域准入与资源归还。 |
| P3 | 首版自回归对比 Hyperflare，Omni 对比 SGLang-Omni，扩散对比 SGLang Diffusion，ASR 对比 Faster-Whisper。使用各架构适用的吞吐、延迟与质量指标。 |
| P4 | BF16 通用路径和 Qwen4 原生 FP4 专项并行验证，其他低精度执行另行验收。 |

发布以两个项目的完整使用流程为准。验证 AxonMill 从 Torch 导出图与 ONNX 分别生成计划，MuxRT 能导入、独立装载、执行并返回有效结果。各发布任务在同条件下达到对应通用推理引擎水平即可，持平通过。生成任务的 Prefill 和 Decode 分别不低于对照，准确率不下降，显存峰值不高于对照。逐项固定硬件、模型与权重、计算与缓存精度、剪枝、推测解码及请求负载，分别报告阶段与服务指标。单一模型专有优化无法证明通用引擎收益。

A later decoding milestone adds optional, independently installable speculative decoding to custom model packages. The same target must support ordinary generation with the decoder disabled. The target owns verification and cache commits, and each enabled plan must budget the draft alongside the target. Qualification compares output tokens and measured throughput against an official implementation under a matched workload. The engineering objective is lower end-to-end inference latency and higher delivered throughput from the MuxRT service. Measure from request submission through the final output on the same hardware, with matched prompts, precision, output budget and concurrency. Record official-token parity and ordinary-target parity independently. Require repeated service measurements to support a default performance change.

Speculative decoding qualification spans multiple target checkpoints and multiple decoding algorithms. Keep a result per compatible target, draft revision, precision and algorithm. Use each checkpoint's chat template on shared, frozen messages. Compare the MuxRT service against the independently executed upstream implementation on the same device. Report paired timing uncertainty, the number of distinct prompts, generated-token agreement with upstream speculation and agreement with ordinary target decoding. A missing reference, unsupported draft or hardware constraint leaves that combination open. A successful combination qualifies only the measured profile and workload.

The stretch target for that later speculative decoding milestone is five times the independently measured official decode throughput on the frozen evaluation set without pruning. Measure tokens following the first generated token over their elapsed decode time. Preserve end-to-end and fidelity measurements as separate results. Record official ordinary and speculative rates independently wherever both are available; a gain over ordinary decoding alone does not establish the same gain over official speculation.

**首版收敛原则。** 当前只在单张 NVIDIA CUDA 显卡上完成小模型验收。下文涉及 Intel NPU 和跨设备执行的内容用于说明既有实验及接口边界，不作为首版发布条件。新增架构通过仓库外模型包和对应设备计划接入。模型名、示范 worker 的路径及测试任务名称只用于适配器、部署清单与回归用例。公共调度、装载、资源评估和执行协议使用能力声明和实测回执。首版开发优先修复阻碍既定验收的缺口；继续扩充模型样例、设备类型或可选算法列在后续版本。

**硬件适配与生成性能目标。** 对自回归生成，在相同硬件、模型、权重、精度、输入、输出长度、并发和缓存条件下，Prefill 和 Decode 两个阶段的发布底线分别是实测不低于通用推理引擎，同时任务准确率不得下降。分别记录首个输出 token 前的耗时、输入吞吐和后续 token 的解码吞吐。两阶段均优于基准是持续优化目标，持平满足发布底线。保留端到端和混合负载验收。模型和设备插件针对目标硬件的运算能力、显存带宽与容量、缓存和片上资源选择实现，并以实机数据验证选择。公共调度器只读取能力和用量回执。

**研发主线。** 交付对象是整机调度器、自研执行器及其通用模块。Whisper、BGE、Kev、Qwen 是验证工作项、状态生命周期和资源竞争的回归模型。核心按任务能力、设备约束、执行阶段和内存域工作，模型专用前向及输入处理归插件。研发进度按引擎能力及其可复现的行为记录。

**模型包定义执行流程。** 每种架构可选择自己的输入表示、工作单位、执行顺序、状态结构、输出头和可暂停位置。调度器按能力、就绪信号和资源需求派发。同一个任务名也可能有多种架构和执行图。公共协议允许一次完成、分步计算、等待追加输入和产生可修订结果。tokenizer、prefill/decode、KV 页、递归状态、音频分窗和特定模型的阶段名称均按插件需要使用。新增架构可在仓库外提供清单适配器和执行插件。验收时除四个回归模型外，还要验证外部架构能通过原有服务及 SDK 运行。

**模型代码与权重是通用交付边界。** 模型提供方交付可运行的前向代码、对应权重和代码依赖，通过约定入口给出可调用的任务、可执行的设备和资源需求。入口可以在模型代码中声明，也可以在独立部署清单中指向已有包的装载函数。部署清单应能引用多文件模型实现、权重分片与配置，模型类型名称不作为装载条件。引擎应直接从模型目录生成计划，加载确定版本的代码和权重；接入一个新的架构、量化方案、物理剪枝结构或组合时，公共目录生成器、调度器和执行协议均无需新增格式分支。具体张量布局、反量化、自定义算子、层连接关系、输入输出转换及迭代状态属于模型侧。普通单次前向可以一次完成；模型也可暴露增量输入或多步安全点，使调度器能在步间让路。扩散模型可自行持有 latent、随机数状态与噪声时间表，执行一次或多次去噪。调度器只消费可执行计划与步进结果。多步模型可直接使用包内选择的状态类型，框架负责会话的归属和释放，需要显式回收设备资源的包可提供清理钩子。兼容性取决于代码、权重、依赖与实际设备支持，模型包验收需包含核心源码未知的压缩方案和一种非自回归迭代图。

**架构无关性的验收条件。** 在精简安装中移除全部内置模型描述器，交付一个引擎从未见过的模型包。包可以只暴露一次前向，也可以暴露自定义工作单位和步间安全点。经同一 SDK 和服务运行，对照包外参考计算验收输出。模型类型是开放集合。未声明架构名的模型包可以直接接受和返回数值数组，也可以定义自己的输入输出结构。调度器依据兼容设备计划、资源需求和执行进度派发。新增扩散模型、剪枝变体或其他模型均沿用此条件。具体到扩散推理，同一套代码和权重可以把完整采样循环封装为一次前向，也可以逐个去噪步交回执行权。两种接法须得到相同结果。前者只要求调用级资源预算，调度器在该调用返回时获得安全点；后者可在时间步之间重新派发。设备覆盖按实际可执行的制品逐项验证。同版本在不同设备上的可用任务和初始输入条件可以不同。共享服务在分配资源前筛选兼容计划，指定设备时应给出不支持的任务或输入条件。

| 新模型包希望获得的能力 | 模型包提供的最小契约 | 引擎的职责 |
|---|---|---|
| 加载并完成一次推理 | 可调用的装载与前向入口、代码和权重、依赖、至少一个可执行设备目标及资源预算 | 校验制品，按设备预算装载，将输入交给模型，回传输出 |
| 在一次推理中途让其他请求运行 | 包声明工作单位，并在安全点交还控制权 | 根据队列和资源重新派发会话 |
| 在兼容实例恢复流式会话 | 有界的状态导出与导入、兼容组及输入边界校验；包负责保存影响后续输出的状态，例如随机数生成器的位置 | 管理额度、快照和输入序号，匹配目标并在允许时重放 |

模型类型对接入保持开放。GPU、NPU 的覆盖以该包具体入口、算子和依赖能执行的设备目标为准。只交付单次前向的包也满足基本推理契约。

跨模型竞争时，调度器使用物理内存域、额度、已分配字节数和安全点做决策。模型包声明维持正确执行所必需的扩容，也可给出提高未来复用率的可选扩容。后者仅在同时满足当前步工作区与域余量时发放。语言模型可以出借前缀索引的空闲额度，扩散模型可以在同一设备上用这部分额度运行；是否保留快照、如何推进去噪以及状态的实际布局均归各自插件。在可迁移的安全点，模型包可以报告当前会话序列化后的字节上界。自动迁移和换出应逐会话预算主存，兼容省略上界的模型。归档与恢复以实际导出大小核对额度。

同一模型版本可以针对设备或执行计划提供不同的代码入口，并为各入口选择实际需要的代码与权重文件。实现差异可以来自硬件算子、压缩表示或安全点粒度。代码入口属于计划，模型包拥有执行语义，公共调度器依据兼容性和资源做选择。验收时用同一份权重核对多个入口经 SDK 和服务所得的结果。

**权重驻留可由包按需委托。** 模型包可以把按名称可重建的权重交给设备插件管理。模型代码提供执行时大小、重建方法和同时需要的临时权重上界，部署计划覆盖对应的工作区。设备插件管理存储、搬运和安全点上的释放回执。全局调度器按物理域划拨额度。包内自行管理权重和一次性前向也是有效的接入方式。

**应用入口沿用同一条模型包边界。** 离线 SDK 和共享服务的原生 API 接受包声明的任务名、输入和输出。部署者接入新架构时应能直接使用这两个入口。包可以暴露一次完整调用，也可在迭代中交回执行权、请求追加输入或在可迁移的安全点导出状态。兼容聊天、语音等协议由独立接入插件解释。验收覆盖从原生 HTTP 提交未知任务、在设备间续算，以及从离线 SDK 在同一设备得到相同结果。

**同版本可提供多份执行计划。** 同一模型版本可在同一物理设备上注册多份具名计划。包作者声明每份计划支持的任务、初始输入约束、设备能力、所需制品与内存预算。调度器在启动实例前按声明准入，调用方可在加载前查询这些约束。包可以为不同输入规模提供固定图，也可以提供通用前向。不同量化实现、剪枝拓扑或图之间如需续算，由模型或设备插件显式保证状态语义兼容。公共核心不解析中间张量的模型含义。

**模块化是第一条验收标准。** 每个模块必须有明确的职责、所拥有的状态、输入输出协议和可替换边界。新增模型、设备或算子时，通过模块和清单注册；替换调度策略时，沿用已有的请求队列、资源账本和执行器接口。

**轻量与适配。** 默认原生推理路径使用自研轻量计算运行时，无需 LibTorch、GGML 或 ONNX Runtime。开发、转换和对照工具的依赖与部署依赖分开。优先适配 Safetensors 与已验证架构，GGUF 按架构和量化类型逐项验证。ONNX 预留为构建器的可选图输入。格式可解析、模型可执行和性能已验证分别记录。外部优化制品通过公开接口接入，具体计算库的内部类型不进入公共协议。

**高内聚与低耦合。** 每份可变状态由一个模块负责创建、修改与回收。整机控制持有实例额度，实例运行时管理实际分配，任务执行器维护逻辑状态和提交位置。跨模块传递预算、句柄和回执，调用方不直接修改其他模块的私有结构。产品入口负责选装和组合，平台通过公开契约调用实现。只有需要独立替换或交付的能力才引入插件。模块内部可以直接调用、静态链接或融合计算。详见[重构验收](development-plan.md#轻量运行时与模块边界验收)。

- **首版交付范围。** 只支持单张 NVIDIA CUDA GPU 上的模型推理与同卡多实例调度。同卡多实例使用自回归模型验收。0.8B 用于日常生成回放，4B 用于需要的制品对照，27B 留待后续。CPU 可承担宿主工作及运行协议样例。多卡、跨设备调度和模型分层不在首版范围内。
- **CUDA 实例按峰值预留显存，启动不足即失败。** 每个实例在其声明的并发、输入形状及会话状态上限内独占显存额度，直到卸载。用包与设备插件核算并验证加载、图捕获和推理各阶段实际共存资源的峰值，计入权重、状态、图池及工作区。显式启动时须同时满足整机剩余可授额度和实时物理余量；初始化与所需内存池准备成功后才报告就绪。若容量不足，报告所需量、可用量和缺口，释放本次启动的临时分配，已有实例的独占额度保持有效。并发启动不能重复授予同一份容量。历史动态借用路径的实测记录独立保留。
  - 验收时分别制造启动峰值可容纳但执行峰值差 1 MiB，以及恰好可容纳的情况。前者须拒绝新实例，后者须在已有实例和新实例同时达到各自声明的负载时通过。另核对两次同时启动仅够一份时的结果、已有会话连续性，以及后端对独占额度的实际保障。
  - **预启动串行，热实例按授权执行。** 同一用户的共享服务和 SDK 串行执行设备标定、加载和预热。每个启动阶段在锁内重读容量，直到就绪并登记额度或失败并回收才释放。热实例的正常执行不获取启动锁。
  - **实例就绪条件。** 模型包声明有界的输入、并发和各阶段可同时存活的状态，后端说明哪些分配受实例池约束，并计入池外上下文、工作区及系统余量。启动标定覆盖延迟初始化和已启用的图档位。权重、算子、驱动或执行计划改变后重新核对。单次样本的高水位不能单独作为峰值上界；无法兑现声明规格的计划应在启动时报出原因。
  - **两种入口遵守同一承诺。** 同一 GPU 上，共享服务和独立 SDK 启动的实例都要保有各自的独占额度。核算当前余量时避免把已物理占用的预约重复扣减。并发启动、初始化回滚、进程异常退出都要核对额度；确认资源可复用后才能授予下一实例。
  - **请求接纳和过载。** 即使请求本身合法，也要为已接纳会话承诺的后续增长留够空间。生成任务计入输入和允许的最大输出，流式任务由包声明状态上界。单请求超规格应立即拒绝；实例暂满时允许有界排队，队列满或到期应返回明确原因。规格内发生 OOM 时记录请求形状、执行阶段、额度和实测峰值，暂停向故障实例派发，按现有故障隔离路径处理。
  - **重复负载验收。** 除同时满载外，在同一组常驻实例上循环交错大小输入、取消、重建会话和图档位切换，核对输出、分配失败及预热后显存高水位能否在承诺上界内稳定。释放请求或重启单个实例后，已有健康实例须继续完成规格内请求。
  - 实现参考固定版本的启动检查。vLLM 检查目标额度及至少一个最大长度请求的 KV 容量；SGLang 会按可用容量下调 token 池。此处显式声明的服务规格必须满足才可就绪。
- **端侧轻量。** 应用可嵌入一个原生 SDK，设备按需安装当前模型和硬件需要的制品，安装后可离线推理。单应用可以直接调用执行器；多个应用或 Agent 竞争同一设备时，可以共享本机调度服务。
- **执行面针对模型和硬件优化。** 端侧根据输入制品声明的剪枝结构、量化精度、权重布局、融合算子和放置方案选择兼容执行路径。公共协议须能承载文本生成、ASR 语音识别、决策（分类或指针评分）和 embedding 等任务。Qwen 4B 是验证对象之一。
- **实现边界。** 可以复用张量算子、通用编译工具，以及分词、模板渲染、权重文件读取等基础能力。模型前向组织、执行计划、设备放置与搬运、会话缓存、解码控制、实例生命周期和全局调度由项目自行实现。成熟引擎用于架构研究及独立性能对照。产品执行路径禁止转交给现成推理引擎，禁止直接复制粘贴其实现。
- **工程组织。** MuxRT 全仓库采用 Rust、C/C++、CUDA 和系统 Shell。源码、测试、基准、构建、持续集成和发行包均禁止引入 Python 代码、解释器、绑定或依赖。离线图前端归 AxonMill，通过版本化制品接入。可采用多个仓库，也可以在一个仓库内组织多个独立项目。模块可在同一进程内调用，也可通过本机服务协议连接。第一版优先完成主协议和真实执行路径，避免不安全代码和过度防御式编程。 设计时检查各任务、设备和失败对共享状态的影响，实现时从当前可验收的最小路径开始。后续开发沿用[初版研发流程](development-plan.md#初版每项改动的开发流程)。

## 二、总架构图

### 当前实现与进程边界

下图对应实现版本 `b6024b0`。共享服务管理请求队列，离线 SDK 可以直接驱动执行器。两条路径使用同一套冷启动准入和固定额度租约。执行器按实例创建独立 worker 子进程。模型与设备插件运行在相应 worker 内。

```mermaid
flowchart TB
    API["本机 HTTP · OpenAI / Anthropic / 原生协议<br/>CLI · SDK 服务客户端"]
    SDK["离线 SDK"]
    PKG["部署配置与模型包<br/>代码、权重、设备目标、资源声明"]
    subgraph CONTROL["整机控制 · 共享服务"]
        S["全局调度核心<br/>能力路由、优先级与时限、连续批处理"]
        P["可替换调度策略"] -.-> S
        L["设备探测、制品解析与实例管理"]
        S -->|实例启停| L
    end
    API --> S
    PKG -->|兼容执行计划| L
    PKG -->|指定执行计划| SDK
    A["共享启动准入 · 服务与离线 SDK 复用<br/>串行标定与预启动、实时余量、按物理域固定额度"]
    L --> A
    SDK --> A
    E["自研推理执行器 · 每个实例绑定一个版本与计划<br/>会话管理 · 运行时缓存管理 · 内存放置与传输"]
    A -->|准入后创建 worker 并预热| E
    S -->|派发请求或批次| E
    SDK -->|直接驱动执行步| E
    E -->|进度、安全点、资源回执| S
    subgraph G["模型实例 A · 独立 GPU worker 进程"]
        GM["模型与任务插件 · 可选解码插件"]
        GD["CUDA 后端与算子<br/>本实例的私有分配池、可选 CUDA Graph"]
        GM --> GD
    end
    subgraph N["模型实例 B · 独立 NPU worker 进程"]
        NM["模型与任务插件或原生图入口"]
        ND["Intel NPU 后端<br/>本实例的编译图、端口缓冲区与命令队列"]
        NM --> ND
    end
    E -->|实例 A 的命令与回执| GM
    E -->|实例 B 的命令与回执| NM
    V["独显显存域 · 按 GPU 分账"]
    H["物理主存域 · GPU 宿主与集成 NPU 共同使用"]
    GD -->|预分配私有池| V
    GM -->|宿主内存| H
    ND -->|预分配图与端口缓冲区| H
```

固定额度从实例启动覆盖到卸载或退出。调度器在对应物理域扣除预算，GPU worker 在就绪前实际分配私有池；Intel NPU worker 提前加载并预热编译图，全额主存预约由引擎实施。已就绪的 GPU、NPU 实例可以并行推理。日志与观测跨层收集请求、调度、额度、worker 生命周期及设备回执。[固定额度真机验收](acceptance.md#固定额度与串行预启动)

### 功能模块与可替换接口

下图使用 Mermaid。实线表示请求派发、资源反馈、生命周期操作和制品交付；虚线表示可替换策略、可选插件或单应用直连入口。

```mermaid
flowchart TB
    PLUG["本机插件注册表<br/>插件 ID、ABI、版本、设备能力和可用制品"]
    PACKAGE["外部模型包<br/>模型代码、权重、设备与资源声明"]
    PACKAGE --> STORE
    REG["外部制品来源<br/>权重、算子、插件、执行计划及可选评测记录"]

    APP["桌面应用 / 多个 Agent"] --> SDK["端侧 SDK<br/>提交任务、指定模型或能力、取消、接收结果"]

    APP --> HTTP["本机 HTTP 接入<br/>按协议插件翻译消息、任务与响应"]

    subgraph CONTROL["核心一 · 本机全局调度器"]
        QUEUE["请求队列<br/>优先级、时限、取消、会话归属"]
        ROUTE["跨模型与跨实例路由<br/>过滤设备约束、模型能力与制品；在兼容 GPU / NPU 计划间选择"]
        ADMIT["整机资源准入与驻留<br/>GPU / NPU 独立计算队列；共享主存和独显显存分别准入"]
        DISPATCH["实例内请求编排与派发<br/>选择会话、批次、工作量和让路点"]
        POLICY["可替换的调度策略"]
        QUEUE --> ROUTE --> ADMIT --> DISPATCH
        POLICY -.-> ROUTE
        POLICY -.-> ADMIT
        POLICY -.-> DISPATCH
    end

    subgraph INSTALL["端侧安装与实例管理"]
        PROBE["设备探测<br/>设备身份、访问权限、驱动 ABI、可执行能力及实时余量"]
        STORE["制品解析与本地缓存<br/>按需拉取、校验、版本选择"]
        LIFE["实例生命周期<br/>装载、启动、复用、卸载"]
        PROBE --> STORE --> LIFE
    end

    subgraph EXECUTION["核心二 · 自研推理执行器，可同时运行多个实例"]
        EXEC["执行实例<br/>绑定模型版本、设备和执行计划"]
        MODEL["模型与任务插件<br/>模型结构、音频或文本输入、任务输出头"]
        STATE["会话管理<br/>提交位置、状态句柄与安全点"]
        PLACE["内存放置与传输<br/>权重与状态驻留、副本、预取、迁移与同步"]
        CACHE["运行时缓存管理<br/>状态池、页表、前缀索引、引用与回收"]
        STEP["执行步<br/>音频块、prefill、decode、决策或 embedding"]
        DEVICE["设备后端与算子插件<br/>按计划选择设备插件、提交命令并等待完成"]
        SPEC["可选投机解码插件<br/>提议、验证协议、动态草稿预算"]
        EXEC --> STEP
        MODEL --> STEP
        STEP <--> STATE
        STATE <--> CACHE
        STEP -->|下一步依赖与权重句柄| PLACE
        CACHE <-->|状态句柄、固定引用与驻留视图| PLACE
        PLACE <-->|分配、复制与完成事件| DEVICE
        CACHE -->|逻辑页表| DEVICE
        SPEC -.-> STEP
        STEP --> DEVICE
    end

    GPU["纯 GPU 计划<br/>CUDA 队列、设备缓冲区与可选 CUDA Graph"]
    NPU["纯 NPU 计划<br/>兼容编译图、张量绑定、命令队列与完成事件"]
    HOST["物理主存域<br/>宿主、集成 NPU 分配和传输暂存共享额度"]
    VRAM["独显物理显存域"]
    DEVICE --> GPU
    DEVICE --> NPU
    ADMIT --> HOST
    ADMIT --> VRAM
    STORE --> PLUG
    PROBE --> PLUG
    PLUG --> ROUTE
    PLUG --> EXEC
    HTTP -->|共享服务请求| QUEUE
    SDK --> QUEUE
    REG -->|首次使用或版本更新| STORE
    STORE -->|兼容计划与本地命中情况| ROUTE
    PROBE -->|物理设备资源| ADMIT
    ADMIT -->|分域额度与回收目标| PLACE
    PLACE -->|物理分配、传输成本与释放确认| ADMIT
    ADMIT -->|实例驻留决策| LIFE
    LIFE -->|绑定制品与设备| EXEC
    DISPATCH -->|会话 ID、工作项、资源额度| EXEC
    EXEC -->|进度、实际占用、耗时、下一让路点| DISPATCH
    DISPATCH -->|完成与资源释放反馈| ADMIT
    DISPATCH -->|结果、完成或取消确认| SDK
    DISPATCH -->|服务响应| HTTP
    SDK -.->|单应用可直接调用| EXEC
```

例如，一个 Agent 在 GPU 上生成文本，另一个应用用 NPU 上已适配的嵌入模型处理短文本。两侧计算可分别派发。若 NPU 模型冷加载需要的主存与 GPU 模型换出暂存之和超过可用量，调度器先让其中一项等待。若应用固定 NPU 而当前形状不受支持，服务返回不兼容原因。

## 三、推理引擎的 10 个模块及其可替换边界

**整个引擎按层组织，每层再按职责分块。** 下列层次描述调用和状态所有权，表内十个模块是功能归属。一个层可以包含多个模块，同一进程可以承载多层。

| 层次 | 负责的工作 | 跨层协作 |
|---|---|---|
| 接入 | HTTP 协议适配、SDK、CLI 和本机服务传输处理输入与输出 | 共享服务把请求交给控制面；直连 SDK 按计划调用执行器 |
| 整机控制 | 全局调度核心和策略决定哪个实例在何时获得哪份资源；实例管理按决定启动、监控和回收 worker | 按计划派发，接收完成、故障和实际释放的回执 |
| 实例执行 | 执行器推进工作项，会话管理保存提交位置，缓存管理持有逻辑状态，放置与传输管理物理副本 | 在已授额度内运行，通过安全点和资源回执向控制面反馈 |
| 模型与设备实现 | 模型与任务插件解释代码、权重和算法，设备插件管理图、缓冲区、派发与同步，可选解码插件提出候选 | 执行器通过能力与执行接口调用各插件 |

实现评审检查状态由谁修改、谁通过何种契约使用它，以及从正常入口如何验收。以模型启动为例，服务接入解析启动请求，调度器根据资源采样和在途承诺决定准入，实例管理装载工作进程，设备后端完成实际初始化。新增后端应能复用这条调用路径。日志与观测跨层采集各所有者发出的事件。

| 模块 | 职责与持有的状态 | 替换条件 |
|---|---|---|
| 全局调度核心 | 持有请求队列、会话与实例的绑定、在途额度、整机资源账本；执行路由、准入、派发和释放决策 | 增加一种模型时，通过能力声明识别它，调度核心无需按模型名增加分支 |
| 调度策略 | 根据任务时效、前后台属性、等待时间、资源余量、驻留状态及加载成本作决策 | 可以替换优先级、公平性或驻留策略，复用原有调度核心 |
| 自研推理执行器 | 绑定模型版本、设备及计划，组织前向、执行步和结果提交，报告可暂停边界 | 可通过 SDK 独立运行，也可受全局调度器管理 |
| 模型与任务插件 | 包内代码解释权重和压缩布局，构造有效拓扑、执行前向、维护算法状态并交付输出。生成模型可产出 token，扩散模型可推进去噪时间步 | 新模型或压缩变体按通用模型包契约提供代码与对应权重。沿用同一目录生成器、执行器和调度器 |
| 会话管理 | 持有会话的已提交位置、状态句柄与安全点，协调分支、提交和恢复 | 更换缓存布局后仍按已提交位置恢复 |
| 内存放置与传输 | 在执行器内统一管理权重、状态和中转缓冲区的物理驻留、有效副本、在途复制和完成事件；在计划与分域预算内执行预取、换入、换出和释放，并向整机账本确认 | SDK 直连与共享服务复用同一模块；替换设备搬运实现时沿用逻辑句柄和完成语义 |
| 运行时缓存管理 | 在执行器内独立管理各设备和布局的状态池、页表、前缀索引、引用与回收；提供可回收页、共享引用与重算条件，由放置模块汇总实际物理占用 | 替换前缀索引或淘汰策略时，沿用相同的状态句柄与设备预算协议 |
| 设备后端与算子 | 声明支持的设备、精度、算子及形状。后端提交计算，算子模块提供通用或模型专用实现 | 可以只替换某个算子或新增一种设备后端，由兼容执行计划选择 |
| 可选解码与模型扩展 | 投机解码单独插件化，支持不同草稿方案及动态预算；模型与设备按需启用 Engram、CUDA Graph 等能力 | 卸载草稿插件后，调度、普通生成、分类和 embedding 仍可独立运行 |
| 设备探测、制品解析与实例管理 | 持有设备能力、制品清单、本地缓存和已加载版本；负责兼容性校验、按需安装、拉起与卸载 | 权重、算子、运行时和执行计划可以分别更新和复用 |

**投机解码的归属。** 第 9 项“可选解码与模型扩展”管理可独立加载的草稿插件、候选提议及其反馈。执行器中的目标模型负责验证，会话管理只推进已确认的位置。全局调度器授予本步额度，放置与缓存模块负责草稿权重及临时状态的占用和回收。插件根据额度、接受率和草稿／验证用时调整提议长度，必要时回到普通解码。

启用自带推测解码的模型包，应向实例管理注册并声明该执行路径的启动探针。插件在正式 worker 中使用当前分配器，调用与业务请求相同的生成路径，核验提议、目标验证和适用的图重放。实例管理收到成功回执后才允许就绪，失败沿用实例启动失败及额度释放流程。插件算法和厂商图逻辑归各自实现。

### 插件注册与替换契约

应用可通过本机 HTTP 接口或离线 SDK 进入引擎。HTTP 协议适配器持有连接与请求翻译状态，调度器持有共享队列和设备额度。模型插件负责使用本模型的模板处理角色消息与工具历史。离线 SDK 仍可由应用直接驱动执行器。

同一个模型可以注册多个后端计划，同一个后端也可以服务多种架构。设备插件独立发布和替换。调度器通过清单获取计算队列、可访问的物理内存域、就绪状态、支持的图或算子及成本。厂商 SDK、编译器和驱动调用由对应设备插件持有。

仓库外的设备插件以独立可执行文件发布，部署者在 `MUXRT_DEVICE_PLUGINS` 中列出路径（与 `PATH` 相同的分隔方式）。产品启动时先注册内置设备，再逐个连接这些插件并检查 ABI；任一插件连接失败即启动失败，错误写明插件路径。ID 或设备族与已注册插件重复同样拒绝。

| 扩展点 | 持有的职责 | 接入或替换方式 |
|---|---|---|
| 模型与任务插件 | 图语义、输入模板、状态、任务头、提交边界 | 产出架构描述。新设备可在既有模型上追加兼容计划。 |
| 设备探测与执行后端插件 | 枚举设备、报告可用性、装载兼容制品、绑定 I/O、提交命令、同步、释放，报告真实设备与开销 | 按插件 ID 和 ABI 注册。GPU、NPU 可以分别安装、禁用和升级。启动时选择版本，运行中的实例固定已加载版本。 |
| 算子、缓存与可选解码 | 特定硬件算子、可替换状态布局、前缀索引、草稿提议与验证 | 计划声明依赖与适用条件。投机解码独立加载，普通模型和未声明该能力的设备可独立运行。 |
| 调度策略、接入与观测 | 路由和优先级策略、API 请求翻译、SDK 直连、事件消费 | 策略读取通用资源视图；API 与 SDK 沿用工作项协议；观测订阅事件。资源所有权仍由调度器和执行器维护。 |

注册表对重名、ABI 不兼容及探测失败给出原因。禁用一个后端后重新生成计划，其他可用后端继续接收请求。已有会话的迁移需要独立的状态兼容声明。首版插件化验收可用同卡不同计划和最小协议样例覆盖仓库外接入、固定设备执行、单插件停用与故障隔离。

### 设备扩展参考（含历史 NPU 实验）

“纯 GPU”或“纯 NPU”指该次请求的模型前向和任务头都由指定设备计算。CPU 可以执行分词、音频解码、图准备、I/O、命令提交及结果封装。实际模型层若需要交给另一处理器，应声明为另一种计划。API 和离线 SDK 使用同一定义。

| 相关模块 | 双设备设计约束 |
|---|---|
| 全局调度核心、调度策略 | 先匹配请求固定的设备、模型版本、精度及质量，再比较可执行候选的排队、加载、形状准备、搬运和计算成本。自动模式可在开会话前选择另一兼容计划，结果报告实际设备和选择原因。已有会话依照已提交状态恢复。 |
| 执行器、模型与任务插件 | 模型插件声明图的输入、输出、精度、可用形状和状态接口。每个计划独立绑定 GPU 或 NPU，包括任务头。新架构提供自己的实现，调度器无需根据模型名或“模型小”推定兼容。 |
| 会话、内存放置与缓存 | 状态格式绑定模型制品、布局、精度和后端。NPU 可使用固定形状的状态张量或设备图中的状态，GPU 可选择分页 KV。只有存在已验证的导出、转换及恢复路径才允许跨后端迁移。跨进程或跨设备发生复制时按真实分配计费。 |
| 设备后端与算子、可选解码与扩展 | GPU 与 NPU 分别实现能力查询、装载、缓冲区绑定、派发、同步和释放。NPU 区分可执行图、权重、I/O、工作区与在途事件。PagedAttention、CUDA Graph、Engram、投机验证等均按后端和模型能力启用。 |
| 探测、制品与实例管理 | 区分已发现硬件、当前进程可访问、驱动与图接口就绪、具体制品通过运行验证。分别拉起 GPU 和 NPU 工作进程；预热、退避、取消、卸载及日志均携带计划和实际设备身份。 |

### 模块间的四项主协议

1. **制品清单。** 声明逻辑模型、任务能力、硬件与 ABI 条件、权重和算子版本、候选执行计划，以及对应的质量与性能证据。每个计划列出计算设备、物理内存域、目标架构、驱动或图 ABI、算子覆盖、形状与精度范围，以及权重和编译图的身份。
2. **执行实例接口。** 提供能力查询、加载、创建会话、执行工作项、取消、释放和状态反馈。工作项由任务能力声明，例如一次音频块处理、一块 prefill、一步 decode、一次决策或一批 embedding。
3. **调度策略接口。** 输入请求、会话归属、物理资源账本、实例状态和实测成本；输出路由、准入、驻留、并发额度和派发决策。
4. **模型与设备执行接口。** 模型描述计算和状态；计划指定设备放置、算子版本、传输边界与同步依赖；设备后端完成提交并返回执行结果、实际设备、提交与完成边界。NPU 图须校验输入输出签名、目标硬件和编译版本。

## 四、调度与推理的具体要求

### 多任务调度与运行时契约

- **任务能力与输入输出。** 模型插件声明支持的输入、输出、执行方式及安全点。ASR 插件可接收整段音频或按其能力接收带时序的音频块，维护声学或解码状态，输出转写；流式插件可区分中间结果与最终结果。决策插件可直接返回类别、候选指针或分数；embedding 返回向量。文本生成由相应插件使用 tokenizer 和 chat template。
- **调度的工作单位。** 工作项携带会话、任务阶段、工作量及单位、优先级、时限和资源估计。音频时长或帧数、文本 token 数和决策样本数分别记录。整机调度使用各计划实测的时间、内存和设备占用比较不同任务，并维护会话内顺序、公平性和取消语义。
- **运行时的职责。** 计划绑定模型版本、输入处理、输出头、设备、算子与状态布局。执行器推进工作项，报告已完成的工作量、下一安全点、实际成本和释放确认。一次性决策可以整项完成，流式任务可分步提交结果。可独立使用的 SDK 和共享调度服务沿用同一执行协议。

### 全局调度

- **跨模型路由。** 接受指定模型和按能力请求两类调用。指定模型时保持调用方约束；按能力路由时，候选须满足任务、质量、版本和设备要求。
- **同模型多请求。** 管理前后台优先级、请求合批、会话隔离、取消与过期；控制每次派发的工作量和每个实例的在途额度。长请求只在执行器声明的安全点让路，恢复后保持上下文一致。
- **跨模型及跨运行时。** 决定哪些实例可并行、是否复用或拉起新实例、何时换出，以及何时值得付出重新加载和恢复的代价。持续有前台流量时，后台任务也要能取得进展。
- **整机资源记账。** 区分常驻内存、下一步执行峰值、会话缓存和可回收资源。使用同一 GPU 或 NPU 的实例分别竞争各自队列。独显显存单独设限；集成 NPU 的宿主共享缓冲与 GPU 宿主数据共用主存总额。同一分配映射到多个地址只计一次，后端自身并发或分配上限另作约束。收到取消请求可以停止后续派发，已占用的额度要等后端确认释放后再归还。
- **实测反馈。** 记录排队时间、前台获得设备的等待时间、执行时长、峰值占用和确认释放量，持续校正成本估计。

### 服务启动、模型启动与故障边界

- 共享服务默认先读取清单、建立调度器。首个请求经准入后单独拉起需要的模型实例；直连 SDK 可以按计划显式加载。可选预热名单中的实例逐个准入并分别报告就绪状态，某个预热失败时健康实例继续服务。权重装载、预热激活与图捕获的峰值一并计入启动预算。
- 以运行实例的子进程为故障边界。加载失败、推理进程退出或超时后，停止向该实例派发，通知受影响请求，保护其他健康实例、会话和队列。完成进程回收并确认资源归还后再重新准入。重启策略应限次退避；恢复流式会话需核对已提交位置与输出，防止重复交付。无法恢复时向调用方返回明确错误。
- 共享清单损坏属于服务配置故障。驱动重置、整卡失效或系统级内存耗尽可能影响同一资源域的多个实例，需按受影响设备重新探测、隔离和恢复。

### 按工作项动态分配整机资源

启动计划给出可运行的设备、质量约束和初始估计。整机调度器在请求到达、阶段切换、额度归还或外部资源变化时重新准入。按任务时限保障流式和交互工作的下一步，剩余额度供兼容任务借用。执行器报告本次工作的增量峰值、持有期、可让路点及撤回成本；在设备确认释放前保留在途承诺。

每个物理内存域分别核算权重与运行时常驻、KV／递归／音频流状态、激活与临时工作区、CUDA Graph 静态缓冲及图池、预取与迁移中转。以底层实际分配去重。区分图首次捕获峰值与重放驻留，图区地址或布局变化时重新验证。额外跟踪 CPU 执行线程、GPU/NPU 各自的执行时间、图初始化开销和共享搬运带宽竞争。调度策略在额度内选择块长、并发、图捕获或普通执行、放置和回收；后台通过等待时间与窗口内完成量获得进展。

模型包可提供有代表性的合成请求。引擎用真实工作进程测量 GPU 装载、常驻和执行峰值，根据设备和模型版本保留结果，按可配置余量计算各模型的预算。服务启动后临时拉起模型、普通请求冷启动和独立 SDK 装载都须核对当时的剩余显存。共享服务统一结算各模型尚未兑现的承诺。验收覆盖首次校准、复用结果、两个模型的不同授额，以及已有模型占用显存时第二个模型的启动决策。

### 多模型并发下的运行时缓存管理

- **整机与实例分工。** 全局调度器按物理设备统一核算权重、运行时缓存和临时峰值，划定可调整的实例缓存额度。执行器内的缓存管理模块按需扩容，在获批额度内为兼容布局分配页或其他状态。直连 SDK 由宿主提供额度。不同进程、设备或模型变体可各自持有池；跨实例让出容量需确认底层内存已归还。
- **同一份 KV 的两种引用。** 同一兼容实例内，Radix 树节点保存已提交前缀所对应的页句柄；命中并固定页后，会话页表引用这些页，PagedAttention 算子按表读取。页的数据按物理分配记账一次。分支独占新增页；若需写入已共享的尾页，先写时复制。树元数据、页表以及递归或 ASR 状态分别计入预算。可复用前缀以所有层都能恢复的边界为准。
- **压力与回收。** 同时约束设备总额与实例额度，限制空闲前缀和快照的留存。接近预算时先淘汰低价值且可回收的条目；仍不足时缩小派发量、延后准入，或在安全点换出。移除索引、结束会话、取消请求和设备算子完成分别解除相应引用。页仅在没有持有者且设备访问已结束后重新分配。池内空闲字节可供本池复用，返还给设备分配器的字节才可供其他进程申请。
- **多实例共同归还容量。** 单个实例能够归还的容量可能小于请求缺额。调度器需检查同域多个安全点上的持有者，结合可借量与可比的重建成本选择出借方，按实际归还逐笔结算。在所有必需域都满足预算和有效设备采样后派发。
- **状态隔离。** 缓存内容按模型变体、状态格式、输入语义和允许共享的调用方范围隔离。已回收的物理空间可重新分配给其他模型或会话，新的持有者只能读到自身的有效状态。

### GPU、NPU 及后续混合执行的缓存放置

- **按状态的使用位置放置。** 执行计划为每组层或任务阶段声明计算设备、所需状态及格式、首选驻留内存域和可选换出位置。CPU 推理的活跃状态默认驻主存；独显计算的活跃状态默认驻该卡显存。CPU＋GPU 分层时，两侧各自保留本组状态，分区边界传递下一阶段需要的激活。若 CPU 仅暂存权重、前向实际在 GPU 执行，按 GPU 算子的状态需求放置缓存。流式 ASR 的编码器、解码器和一次性决策工作区使用同一协议。
- **逻辑句柄与物理驻留。** 前缀索引持有逻辑状态句柄，执行器记录内存域、版本、布局和完成事件，再为各后端生成可访问的页表或状态视图。报告命中时同时返回可恢复边界、各域驻留字节和搬运或重算成本。只有本步依赖的状态就绪后才提交算子；分页 KV、递归状态和前缀快照保持同一提交位置。
- **按物理内存域准入。** 对独显系统，主存与各 GPU 显存分别设上限；纯 CPU、纯 GPU 和混合实例在同一内存域竞争同一份额度。预留一次工作项的各域增量峰值，含中转缓冲区，任一域不足即重新调度，申请需全部成功或撤销。对共享物理内存的集成设备，同一底层分配按实际字节记一次，另行校验后端可用额度和访问约束。
- **换出和恢复。** 调度器比较传输、重算和等待成本，优先保留下一步会反复访问的热状态。换出到主存前先预留目标空间，在安全点固定源状态；复制期间两份分配同时记账，复制完成并校验兼容性后才发布目标位置。待最后一个读者和设备事件结束才回收源页。复制失败或取消时保留最近已提交的有效状态，确认临时资源释放后归还预算。

### 推理执行与硬件异构

- **首版同卡多模型。** 全局调度器协调共享同一张 CUDA 显卡的多个实例，分别核算主存和显存。跨设备调度与单模型异构分层留待后续。
- **预留昇腾与 AMD 显卡接口。** 复用 [DeviceProvider](../src/platform/crates/device-api/src/lib.rs) 声明计算队列、物理内存域、内存观测和算子能力，通过 [DeviceFingerprint、ProgramBuilder 和 ProgramExecutor](../src/platform/crates/device-api/src/program.rs) 接入设备指纹、图构建与执行。厂商运行库、缓冲区和同步机制由后端管理。首版不开发这两类后端，构建和验收无需其 SDK 或硬件。
- **投机解码**必须独立加载和替换。现有草稿插件根据可用内存、负载、实际接受率和草稿／验证耗时调整或关闭。目标模型负责验证，只有已确认的结果可以提交给会话。
- **Engram**面向具备该结构的模型，支持表与索引的独立分发、驻留位置、预取、缓存和同步。**CUDA Graph**由设备模块管理形状分桶、捕获、实例化和重放，图实例绑定本机上下文及缓冲区。

## 五、外部制品与本机加载

模型量化、剪枝和算子融合的自进化由后续独立项目开发。端侧推理引擎接收该项目提供的模型变体、算子和评测记录，负责已有制品在端侧的执行。设备先按硬件兼容性和任务质量筛选，再结合本地缓存、当前资源及加载成本作选择。

| 可按需从云端拉取 | 留在端侧决定或创建 |
|---|---|
| 模型结构、原始或压缩权重、分片、tokenizer、chat template | 本机所需变体、映射方式、实例绑定 |
| 自研运行时插件、预编译融合算子或子图、兼容性与版本清单 | 驱动与 ABI 检查、设备上下文、缓冲区和实际装载 |
| 纯 GPU / 纯 NPU 计划、适配目标设备的 NPU 编译图、候选放置方案与真机成本记录 | 当前放置、数据搬运、图捕获与重放、运行时反馈 |
| 可选草稿权重／预测头、验证算子；模型需要的 Engram 表与索引 | 草稿预算、临时验证状态、表缓存和预取策略 |

量化是跨任务的模型变体属性。一个逻辑模型可交付多个变体，各自绑定代码、权重和可执行设备。**通用装载条件是有约定的调用入口、配套制品、可用依赖和能满足资源需求的目标设备。** 模型包解释私有权重格式、构造实际拓扑并选择兼容算子。使用自定义码本或不规则剪枝的包可以在内部解决这些问题。若需要调用共享量化算子，包在该算子的接口上给出布局、分组和精度。调度器依任务、版本、设备和可选质量约束选择计划，依据内存与耗时协调实例。对外声明设备支持时逐项验证所交付的执行路径。

### 需要共享缓存的模型如何生成状态与缓存计划

下列结构信息用于接入相应的缓存、放置和算子插件。普通前向可以自行维护全部中间状态。扩散采样器可以只声明一次调用的资源预算，也可以在采样步之间交回执行权。两种方式都使用同一通用装载入口。

1. **模型插件解释有效结构。** 使用分页注意力的变体由模型插件读取实际保留的层、Q 头与 KV 头的映射、头维度等信息，与权重形状核对后生成层组和缓存需求。含递归状态的模型按各层实际状态形状处理。ASR 流状态和其他工作区按各自插件的约定描述。
2. **执行计划区分精度与布局。** 分别描述权重、激活与累加、KV、递归状态的实际精度。对于量化张量，记录打包布局、量化分组、scale 及适用的零点。只量化权重时按实际 KV 格式计算页容量；量化 KV 时还计入量化元数据、对齐和读写算子需要的临时空间。递归状态的精度单独验证。
3. **设备后端匹配实际算子。** 根据有效形状、稀疏模式、KV 格式与设备支持选择页大小、注意力或递归算子。只裁 MLP 中间通道通常保留原 KV 形状；物理裁掉 KV 头、修改头维度或删除注意力层会改变缓存负担。仅将权重置零时仍按实际分配和执行路径计费。兼容的回退路径需记录解包、反量化或布局转换的成本。
4. **会话状态绑定变体。** 前缀索引、KV 页和递归快照绑定产生状态的模型变体、输入前缀以及状态计算与编码方式。即使页形状相同，MLP 剪枝或权重量化也可能改变后续层的历史状态。不同变体默认隔离；同一变体跨布局恢复须有兼容性验证或显式转换。各组状态恢复到同一已提交位置后才能续算。
5. **整机调度使用实测资源。** 执行器按设备上报权重驻留、会话状态随上下文的增长、临时峰值、转换与传输成本；调度器在质量与版本约束内选择计划。质量约束由制品附带的外部评测记录匹配，端侧根据实际执行耗时与内存峰值更新本机调度估算。

每个运行中的实例绑定确定的制品版本。制品升级要允许校验、复用和回退；模型权重、运行时代码与计划按各自版本管理。

## 六、外部评测记录的使用边界

离线优化与 RSI 评测归独立项目。引擎接收普通模型或已优化变体，校验制品并按任务、版本和设备约束加载。请求指定最低质量时，按清单中的评测套件和分数匹配；普通本地模型可直接走已支持的推理路径。端侧采集执行耗时、内存峰值和传输量，服务于实时调度。外部评测工具可通过公开推理接口调用引擎。

## 七、验收与现状

| 验收维度 | 要证明的结果 |
|---|---|
| 模块独立性 | 单独使用执行器可以运行模型；替换调度策略可以改变多模型派发和驻留行为；新增模型、设备或算子，只需增加对应模块和注册清单 |
| 调度有效性 | 用多 Agent、多模型混合负载比较前台 P95 等待／响应时延、后台有效完成量、整机峰值占用及换入换出成本。观察真实执行顺序，并核对暂停再恢复的输出 |
| 模型与后端 | 首版以自回归文本模型验证单张 NVIDIA CUDA GPU 上的同卡多模型执行。Torch Export 与 ONNX 均须通过，按同条件核对推理性能与准确率 |
| CUDA 设备归属 | 通过离线 SDK 和共享服务在同一张 NVIDIA GPU 上运行，核对参考输出与事先声明的误差，记录设备 ID、模型制品、执行计划和实际执行证据。模型前向与任务头不得静默回退到 CPU。 |
| 同卡并发与失败隔离 | 重放同卡多实例竞争，核对执行时间线、队列等待、主存和显存峰值。覆盖不兼容形状、显存不足、工作进程退出和取消，核对失败原因、额度归还及健康会话连续性。 |
| 跨任务整机调度 | 在同机交错提交前台 ASR、短决策和后台文本生成或 embedding，记录各会话时间线、决策响应 P95、后台完成量、峰值占用与取消后的资源归还。对流式 ASR 同时核对音频块顺序、首段与最终转写时延及实时率（处理耗时／音频时长） |
| 多种量化模型 | 对同一逻辑模型的兼容变体验证质量约束、版本绑定、选择及实际装载路径。按任务记录质量（例如 ASR 字错率或词错率、决策正确率、生成保真度）、冷热延迟、吞吐与峰值内存，并保留设备和算子版本 |
| 生成推理验证顺序 | 原始 BF16 模型和 Qwen4 FP4 模型各自完成同条件性能和准确率验收。FP4 阶段两端使用同一份外部量化制品、相同的格式和缩放参数，独立报告结果。 |
| 跨引擎性能与准确率对照 | 同卡同模型，逐项核对模型结构、权重及分词器文件、权重和激活精度、累加与 KV 精度、剪枝和量化状态、推测解码开关与配置。两端使用相同输入、生成策略、上下文和并发预算、前缀缓存策略。分别报告 Prefill、Decode 和准确率。配置不同或未核实的结果只作诊断，不能据此宣称引擎领先。不同模型制品的收益单独评估。 |
| 4B 对照 | 原始 BF16、全宽融合 BF16、剪枝量化三方采用一致条件，记录时间、内存及数值变化，由外部评测工具记录保真度、PPL 和评分开销，引擎验证三种制品的实际执行路径 |
| 后续容量与硬件覆盖 | 两套 27B 的既有装载方式、内存／显存、输出和耗时作为历史对照，27B 留待后续。CPU、GPU、NPU、TPU、异构模式分别标注真机结果、协议仿真或待验证 |
| 主流引擎性能 | 开箱可用之外，必须在多个模型上分别以明确的端侧工作负载相对主流推理引擎实测提升。固定硬件、原版权重、输入、输出长度与并发，分开记录冷启动、常驻首 token、解码与端到端吞吐，核对输出质量。同时验证跨插件同卡运行，分模型标明未胜出的指标，禁止将单项优势推广为整体领先。 |
| 证据归属 | 自研执行器结果、外部引擎基线、已有后端结果和仿真结果分别归档。旧版 `v0.1.0` 的插件通信与历史测量可供对照；其外部后端执行结果不能作为自研推理路径的验收证据 |

本文定义交付口径。各后端的实测覆盖和当前缺口以[验收记录](acceptance.md)为准。

### 按需准备执行档位

模型包可以按任务、批量和输入形状声明执行档位。整机调度器根据各物理内存域的可用量、现有预约和档位成本选择能执行的批量。正式实例首先准备基础执行路径，扩展档位在出现匹配请求并获准后准备。执行记录应能解释选中档位、实际占用以及因资源不足缩小批量的原因。核心协议中的形状维度由包指定。首个验收覆盖单次前向的按需测量、共卡负载的结果与驻留，以及不同可用预算下的批量选择。

## Native multi-model release qualification

Retain the five tested checkpoints. Ship SD 1.5 text-to-image at 512×512,
Omni Thinker with common image and audio files (including paired inputs),
and Whisper transcription. Exercise the installed archive offline after
checkpoint acquisition, including a shared-device replay. The
[comparison protocol](native-comparison.md) fixes the four quality checks
and resident performance gates before measurement. All four must pass
quality and match or beat the corresponding resident baseline. A faster
workload cannot compensate for a regression in another workload.

Use SGLang-Omni for multimodal understanding and SGLang Diffusion for
image synthesis. Use Hyperflare for text generation and faster-whisper for
transcription. Historical Transformers and Diffusers measurements remain
reference data and cannot qualify either SGLang comparison.

## Single-GPU mixed workload

Keep the existing checkpoints and prioritize shared execution on one
16 GiB GPU. Exercise Qwen3-4B generation, Whisper-tiny transcription,
SD 1.5 background generation and SmolLM2-135M-Instruct decisions together.
Track interactive tail latency, validated work completed per second and
peak device memory. Compare equal priorities, prioritized execution and
independent deployments on identical inputs. Preserve isolated outputs.
Keep workload-specific state and safe yield boundaries in model plugins.

### Optional idle retirement

A shared deployment may opt into unloading idle fixed-memory workers
when a pending request cannot otherwise fit. Keep the default lifetime
reservation. Preserve every active session and charge the entire grant
until the worker has exited. Recheck physical headroom before starting
the replacement. A later request must reload the original model and
produce the same output. Exercise this with a working set larger than
one CUDA device.

## 早期交付设想存档

以下内容保留原始需求背景。当前发布范围和责任分工见[当前交付边界](#当前交付边界)。
云端分发、在线调优和其他任务不作为本轮验收项。Transformers 回退方案已退出产品路径。

For the first open-source distribution, a standard unmodified checkpoint must work without an optimization project, a training framework. The product may bundle independently removable native model plugins and pinned download recipes. Plugin descriptors select compatible checkpoints and provide the execution entry point. Neither the host nor the command line may dispatch on model family.
Later model coverage includes multimodal Thinker inputs and iterative image diffusion. Installed plugins own input contracts, operators, checkpoint matching and task names. Validate real outputs separately from text-only decoding and from source-only framework replays.


Production model implementations, model-specific operators and checkpoint adapters are independently packaged. They can live in external repositories or standalone extension directories. The engine repository owns the package ABI, device and runtime plugins, minimal protocol examples and regression evidence.

MuxRT primarily executes hardware-specific releases produced by an independent optimization framework. Each release binds the model architecture implementation, matching weights and operators as one versioned unit. Given a logical model, a configured release source and device constraints, the edge loader selects a compatible optimized release, reuses verified local artifacts and fetches missing ones from the cloud. The default native deployment must support inference without external training frameworks.

Executable compute graphs are generated and tuned on the target device itself. A release carries a device-neutral graph description with its weights; a builder on the device produces the program for that exact accelerator, driver, runtime and builder version, and MuxRT caches it under a device fingerprint. A program built elsewhere is used only when its fingerprint matches the device. Until a tuned program is ready, the generic operator path serves requests. Hardware is not hard-coded: device fingerprints, builders and program executors are registered through device-plugin interfaces, so NVIDIA, AMD, Ascend, Hygon DCU, Intel GPU and other GPU or NPU backends can be added without changing the core. The first version implements a single consumer NVIDIA GPU, and multi-device execution is out of scope for now.

Only native execution packages can be deployed. Third-party engines serve as external benchmarks.
