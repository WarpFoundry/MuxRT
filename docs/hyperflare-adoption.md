# Hyperflare 源码对照与自回归引擎实施策略

## 实现状态（2026-12-26）

初次对照使用 Hyperflare b55f58a3 与配方 00a856af，成本缓存补充审阅 22853e75。MuxRT 不链接 Hyperflare，也不加载它的 Runtime Core。表中列出本项目独立实现和实测的范围。

| 设计方向 | 目前验证到哪里 | 仍有的边界 |
|---|---|---|
| 离线准备，在线执行 | [AxonMill 双入口核验](https://github.com/WarpFoundry/AxonMill/blob/main/docs/hybrid.md)后输出权重和计划，MuxRT 负责调度和状态 | 已实测的双入口覆盖三个 Qwen3.5 规格 |
| CUDA 图复用 | [本机捕获与回放](../src/plugins/devices/cuda/native/include/muxrt/cuda_graph.cuh)及[按请求形状管理缓存](../replays/evidence/graph-checkpoint/hyperflare-bf16/replay-admission/) | 暂不交付固定虚拟地址和完整设备图序列化 |
| 开批与资源约束 | [早期回放](../replays/evidence/graph-checkpoint/hyperflare-design/)后新增[受限预填充分组](../replays/evidence/graph-checkpoint/packed-openings/)，仅在预计减少批次时允许补位 | 第二条等待上升，默认关闭。另有[混合调度对照](../replays/evidence/graph-checkpoint/mixed-turns/)，仅验证两条并发请求 |
| 调度耗时反馈 | [预填充长度分组与中位数](../replays/evidence/graph-checkpoint/opening-costs/)和[跨进程恢复](../replays/evidence/graph-checkpoint/timing-priors/)已在三个规格上验证 | 仅缓存匹配组合的近期耗时，多并发收益待测 |
| 共享 KV 前缀 | [整页复用和压力回收](../replays/evidence/graph-checkpoint/kv-prefix/)支持作用域匹配、只读命中和并发读者 | 仅限显式开启的固定显存全窗口 BF16 路径，不含跨进程恢复、部分页写时复制或混合递归状态 |
| 前缀淘汰策略 | [LRU 与按每页重算成本淘汰](../replays/evidence/graph-checkpoint/kv-policy/)在两个模型上完成相同请求对照 | 成本策略仅显式开启，热点切换后命中下降。未计入主机恢复成本 |
| 前缀分级存储 | [主机快照和压力恢复](../replays/evidence/graph-checkpoint/kv-host/)在两个模型上通过输出对照，支持恢复后重新发布 | 仅限纯文本整页，需足够空闲显存页。传输等待计入请求耗时，默认关闭 |
| 会话恢复与回收 | [安装包联验](../replays/evidence/graph-checkpoint/hyperflare-bf16/installed-73bcd188/)覆盖 35 组续写和 300 轮双模型取消、隔离、续写 | 测试覆盖指定组合，未覆盖任意设备迁移 |
| 计划选择 | 已有精确长度筛选和[原始答案保留检查](https://github.com/WarpFoundry/AxonMill/tree/main/evidence/precision-interactions/source-selection) | [按完整耗时选计划](../replays/evidence/graph-checkpoint/service-routing/)需显式声明并校准，未验证并发切换 |
| 精度与性能 | [4B 安装包复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/admission-4b-73bcd188/)通过 48 项延迟检查 | 两个题集共漏 4 题，逐题验收未通过 |

下文按最初评审日期保留设计提案和实验顺序。正式验收依据[需求基线](requirements.md#hyperflare-基线验收)。

2026-12-22。本文补充[架构调研](hyperflare-review.md)。参考引擎为 [NVIDIA/hyperflare-inference b55f58a3](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/README.md)，参考配方为 [local-inference-lab/hyperflare-recipes 00a856af](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/README.md)。被评审的 MuxRT 版本为 da9d17f1，AxonMill 为 5509744。以下标为“提案”的内容尚未实现。两个参考仓库只供读源码、离线测试和独立基准使用。

当前优先级见[第七节](#7阶段组合与提交边界)。

**初始工程判断**　第一项改动应让 AxonMill 把已经测过、能共存且有不同适用范围的计划交给 MuxRT。第二项让 MuxRT 在已验证的安全边界选择计划。两者均不要求先做 CUDA 图持久化。只在候选有互补收益时启用多计划。单一计划仍是合法且常见的输出。

## 1　沿代码追踪一次请求

| 边界 | Hyperflare 的实际行为 | MuxRT 或 AxonMill 现状与决定 |
|---|---|---|
| 结构语义 | [配方 contract.py](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/recipes/qwen38_dense/contract.py#L33) 分开声明 continuation、pending 和分页区域。[graph_contracts](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/ignition/preparation/contract.py#L302) 组合签名、绑定与读写权限。恢复操作与普通前向对 pending 的访问不同。 | AxonMill 的 `prefix.analyze` 推导历史与可增量范围。能证明的状态直接生成，缺语义时由可选适配器声明。自定义节点可声明输入输出、副作用与布局。缺少可信声明时禁止跨边界重排，保留现有重算或拒绝路径。 |
| 候选准备 | [race_compositions](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/ignition/preparation/composition_tuning.py#L161) 只在已准备和预热的组合上比较，确保不把编译成本混进执行测量。[捕获资源](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/ignition/preparation/graphs.py#L43) 有独立所有者。 | 复用 AxonMill 的 `strategies.Proposer/Search/Selector`、`compete_plans.explore`、`select_regions.select`。现有单选和外部策略继续可用。提案只增加多候选交付，禁止在线运行搜索程序。 |
| 交付与装载 | [NativeModel::load](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/runtime_core/model.rs#L477) 装载原生资源。[模型目录校验](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/model/catalog.rs#L220) 在启动期核对配置与准备容量，[选择函数](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/model/catalog.rs#L429) 根据所需几何筛选。 | AxonMill 的现有路由 组合两个已检验计划。[RoutedDecoder](../extensions/graph-cuda/worker.cu#L1232) 依据长度集合及批处理规则分支。扩展时沿用同一份权重和执行器。避免让运行时逐个解析上游模型。 |
| 组批与输入 | [候选筛选](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/scheduler/policy.rs#L3060) 先排除连最小同伴也放不下的行，再按两种顺序装填。[输入打包路径](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/model/packing.rs#L607) 再处理实际缓冲区。 | [Turn::proposals](../src/platform/crates/instance-batch/src/lib.rs#L60) 与 [Budget](../src/platform/crates/instance-batch/src/offer.rs#L62) 已支持行数、总量和填充矩形预算。[dispatch](../src/platform/crates/dispatch/src/queue/batching/candidates.rs#L59) 还维护优先级、已绑定实例和开批票序。保留这些约束。 |
| 计划提交 | [select_plan](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/scheduler/policy.rs#L4043) 限制未完成提交，筛掉不合适的填充候选。[commit](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/scheduler.rs#L4360) 校验计划归属和递增完成标识。[complete_inner](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/scheduler.rs#L4593) 核对完成记录覆盖和最早未完成提交。 | [执行器 commit](../src/platform/native/include/muxrt/execution_plan.hpp#L247) 在回调和转换验证后交换状态、推进位置。[命令完成检查](../extensions/graph-cuda/command_fence.cuh) 保护异步执行。保留现有顺序，把新增的变体选择纳入同一次提交。不要照搬“最多两次在途”这一具体参数。 |
| 观察和学习 | [成本模块](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/scheduler/cost.rs#L21) 区分观测时长、设备时间和准备等待。 | [timing.rs](../src/platform/crates/dispatch/src/timing.rs#L103) 已按阶段、宽度和工作负载记录近期样本，采用 0.8/0.2 平滑，最多留 256 项。提案增加物理计划身份隔离，禁止不同计划共用同一个时长估计。 |

### 一个会改变方案的实验

在官方 Python 模拟器上运行 5 个测试模块，613 项通过。又用 [12,288 组独立枚举](../replays/evidence/graph-checkpoint/hyperflare-design/) 验证两种贪心顺序的局限。四条输入为 128、128、160、256，单请求上限 256，合计上限 512。模拟器取前三条，处理 416 行并完成三条提示词，分数 608。取第 1、2、4 条能处理 512 行，同样完成三条，分数 704。这个替代组合跳过了第三条。

**决定**　保留 MuxRT 开批时的票序约束。回放器已分别计算“强制连续前缀”“必须包含已授予的队首”“不限制队首”三个可行集合的上界。预算 512 时，保留队首、允许跳过同伴的方案在 4096 组中有 1492 组优于最佳连续前缀。放开队首限制还有 569 组能进一步提高分数。前一组机会足以支持先验证保留队首的方案。不可拿不受约束的上界评判生产策略。只在恢复批次、同优先级且同一实例已就绪的同伴间评估新排序。实验没有测量真实延迟，也不证明 Rust 调度器存在错误。

## 2　第一阶段提案：把已测执行能力交付给运行时

**现有基础**　`--export-ir` 只输出逻辑图与权重，`--prepare-ir` 增加绑定执行器、图和权重的 target.json。目标报告描述支持什么，不能代替实际执行计划，也不能证明候选更快。

**边界**　AxonMill 生成、选择和记录候选。MuxRT 的离线构建工具复核设备约束并打包。运行时只装载已审计制品。下表是字段语义建议，不承诺现有加载器已接受新字段。

| 数据 | 生产者 | 运行时检查 |
|---|---|---|
| 逻辑图、权重、执行器、数值配置、目标设备身份 | 构建器复核后绑定 | 任何身份不匹配都禁止套用测量记录。二进制不兼容拒绝装载。 |
| 默认计划及可选计划 ID | AxonMill 从通过正确性检查的候选产生 | ID 唯一、有默认项、步骤依赖可达，默认项能覆盖承诺的输入。禁止任意脚本和外部命令。 |
| 阶段和输入范围 | 计划推导与设备后端确认 | 初版区分中间预填充、末段预填充、单步解码。缺少合法末段或解码路径时拒绝声明可生成。 |
| 最大请求数 B、单请求行数 W、合计行数 P、计费方式 | 设备执行能力与内存测量 | 验证每行、总量与批宽。矩形布局按最长行乘批宽，不能套用紧凑布局之和。 |
| 状态兼容标识 | MuxRT 由状态槽、生产者、读写集合、精度、页布局、位置和恢复规则重算 | 首轮只允许在开请求时选计划，整个请求绑定同一个计划。不同布局不能切换。 |
| 常驻、共享、会话、工作区和捕获时峰值 | MuxRT 的实际装载检查 | 权重共享必须能证明物理同一性。可同时活跃的私有区相加，只有互斥复用的临时区可取最大值。 |
| 离线测量 | AxonMill，保留负载、重复次数、顺序和候选身份 | 没有可比较样本时按已验证默认项运行。缺失样本不当作零耗时。 |

**实施顺序**

1. 在 `axonmill/compilers/select_regions.py` 的现有重复测量一致性检查后，额外输出按阶段和输入范围组织的候选证据。优先复用已有测量，先验证候选是否互补。始终保留正确性通过的默认计划。淘汰在延迟和资源占用上均被其他候选覆盖的项。
2. 在 `compete_plans.py` 与 `decoder_pair.py` 之间保留实际计划和证据的绑定。新的目录不包含试验工作树、重复权重或可执行策略。没有合格替代项时继续生成原单计划包。双入口独立验证，拒绝混用不匹配的图或权重。
3. 先由 AxonMill 的路由打包器 复用现有双计划载入能力。第一版最多交付默认项和一个替代项，避免在需求未经证明时扩展格式。原有精确长度路由仅用于已测长度，不能从 128 和 512 两点推定中间范围。后续有证据再支持区间。
4. 先运行影子选择。记录实际执行项、建议项和拒绝理由，不加载第二套权重，不执行第二次前向。用离线配对实测验证建议。只有两种执行顺序都显示稳定收益，且没有质量、显存和延迟回退，才在相应范围启用。若无法获得互补方案，停止扩充候选，保留单计划。

**验收样例**　同一模型不同计划权重不一致、同名计划重复、输入刚好等于上限和超过上限一行、缺少解码步骤、固定位宽不合、显存只能容纳默认项、设备变更后测量失效、外部策略退出。每项都检查未产生半成品部署或错误复用。选中的计划必须能从请求回执定位。

### 已落地的精确长度筛选

AxonMill 68d091b 的 `select_decoder --route-lengths` 按提示词集合、执行顺序和阶段独立复核，输出 `decoder-screen-v1`。MuxRT 的 `--route` 对照部署中的计划、节点数、设备和批宽，逐长度复算通过条件。配合 `--fallback-control`，无合格长度或共存预算不足时可以直接使用对照计划。该版本的预算仅覆盖会话预留。当前跨项目校验见下文。另有[双入口首次分歧回放](../replays/evidence/graph-checkpoint/first-divergence/)，两组检查点仍有合计 4 次对照答对而 MuxRT 答错，按引擎分别计数。[五组历史回放](../replays/evidence/graph-checkpoint/order-screen/results.json)没有产生新路由。该行为仅覆盖双计划精确长度选择。

### 当前判断：只保留交付接口，暂不开启自动切换

复核 AxonMill 的 `decoder_suite.plan_coverage` 和[现有 44 个计划的实测摘要](../replays/evidence/graph-checkpoint/text-suite/coverage.json)。该计算逐组比较候选与当前计划的中位耗时，取每个候选跨组最小加速比，再在合格候选中取最大值。默认计划也在候选内，因此 1.000 表示没有其他方案在所有组都更快。下表是旧数据上的估算，不是新版本验收结果。

| 场景 | 达到最严格对照所需加速比 | 已有候选最佳跨组下限 |
|---|---:|---:|
| SmolLM2，512 输入首 token | 1.112 | 1.003 |
| SmolLM2，512 输入后续 15 步 | 1.081 | 1.000 |
| Qwen3，512 输入首 token | 1.157 | 1.000 |
| Qwen3，512 输入后续 15 步 | 1.120 | 1.000 |

两套模型在 16、128、512 上共六个解码场景均为 1.000。即使允许每个长度独立选择也没有稳定的解码提升证据。**第一轮只做制品兼容、正确性诊断与成本记录。** 真正运行多个计划需有新执行能力或多请求负载的对照结果。同理，[先前的时间线](../replays/evidence/graph-checkpoint/step-overlap/)显示主机准备时间大多与 GPU 工作重叠。禁止直接把减少录图耗时当成端到端收益。

## 3　第二阶段提案：运行时资源和会话安全

### 装载前核对资源归属

Hyperflare 的 [validate_inner](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/helios/src/model/catalog.rs#L220-L257) 对请求槽要求相等，对活跃数和序列长度检查上界，对序列长度另查页对齐。MuxRT 借鉴这种按资源分别核对的做法。相等、上界和复用条件由实际执行器决定。

| 对象 | 当前实现及验收 |
|---|---|
| 常驻权重 | [布局规划](../extensions/graph-cuda/projection_plan.hpp)按私有副本求和、同一布局内串行共享区取最大值。[实际分配](../extensions/graph-cuda/projection_storage.cuh)以布局为单位。[双模型装载](../extensions/graph-cuda/worker.cu#L1398)独立创建两个模型，两者的共享区也要相加。整个进程保留一次原有的 448 MiB 固定预算，合并权重字节后向上取整。 |
| 会话 | AxonMill 的组合器用目标的两个槽复核每个模型，防止只支持单槽的计划通过。任一任务能占用两个槽，每槽预留两个模型工作区的较大值。执行器返回的空间、状态或执行计划不一致时停止打包。 |
| 执行临时空间 | 双模型串行调度保留一次 16 MiB 工作预算。并行执行前需重新核查同时存活的缓冲区。上述数值均为当前声明的预留量，实测峰值需另外记录。 |

2026-12-22 在 RTX 5060 Ti 上用当前构建器和 2b25b545 预览包执行器验证。两个合成解码器各有 4 MiB BF16 权重、2 MiB 额外预填充空间，一个使用私有副本，一个使用布局内共享区。打包得到 460 MiB 设备常驻预算。两个任务各生成 35 个 token，均逐项得到 1 至 35。AxonMill 的单测另覆盖同一模型多份共享矩阵、执行器漏报和失败后不留下部署目录。

**已落地的双计划预算**　同一模型按长度路由与以上双模型常驻分开核算。AxonMill 的测量入口核实两份部署的权重、常驻和工作预算。当前要求两者的常驻和工作声明相同，分别保留会话开销。AxonMill 的 `select_decoder --route-lengths` 和 AxonMill 打包器 独立计算以下上界。

- 共享执行器只装载一份权重。总预算等于常驻量加批宽乘以每路工作量和较大会话量之和。仍需执行器通过联合检查，独立布局不兼容时无法共享。
- 两个独立执行器各计一次常驻和工作预算，会话量相加。即使共用同一磁盘文件，也不能扣除第二份设备权重。
- 在两端都可指定 `--max-device-mib`。未指定时，AxonMill 把计算量作为策略上限。MuxRT 复核策略并同时遵守本地上限。两边仍保留独立的 `--max-session-mib`。工作量按每路预留，串行执行时可能偏保守。
- AxonMill 使用 `--fallback-control` 时若仅组合超限则退回对照，连对照也放不下则失败。旧报告可离线回放，正式打包需要重新测量资源字段。预算验证不替代峰值实测。

2026-12-22 在 RTX 5060 Ti 上用当前两仓库源码及 2b25b545 预览执行器做跨项目检查。用 `check_stream_window.package` 生成预填充上限为 128 和 16 行的两份合成 BF16 部署。使用 AxonMill 测试夹具提供模拟时序，将真实宿主、设备、执行器、图摘要与预算代入两份独立输入面板。共享与独立模式分别在 466 和 932 MiB 通过，少 1 MiB 均拒绝且没有生成部署目录。用 `muxrt run` 各运行长度 1、4、8，覆盖对照和候选，六次各 35 个 token 均符合预期。该检查仅验证预算、路由和生成流程，不能据此声称提速。

### 3.1　调度器只看到可行条目

保留整机调度器与实例执行器的边界。执行器在加载时返回容量、状态约束和内存报价。整机调度器负责实例、优先级及可授预算，实例批处理器负责同类请求的可行组合，CUDA 后端最后核查具体指针与投影布局。避免将模型名称、注意力类型和 CUDA 地址写入全局队列。

[开批预览](../src/platform/crates/dispatch/src/queue/batching.rs)已可在首次调度动作预留后、正式合批前只读调用。只有声明了 `open_batch_work` 的任务可预览。调用者只得到候选请求 ID，不获得显存授权或可执行动作。当前未在在线路径调用。它沿用准入检查，正式合批时重新评估时间和资源。[24,576 组回放](../replays/evidence/graph-checkpoint/hyperflare-design/README.md)显示预算紧张时可以恢复部分批次。填充工作量有增加风险，暂不改变线上票序。

每次选批按下列顺序处理。

1. 按 `dispatch/src/queue/batching/candidates.rs` 排除取消、等待输入、缓存未就绪、实例绑定不符及不同优先级的请求。保留原队首授权和截止时间检查。
2. 对每个候选，明确实际执行行数与剩余提示词的区别。允许分块时取本次可消费行数；不可分块时超出 W 即不适用。要求请求数不超过 B，每行不超过 W，紧凑布局的行数之和或矩形布局的最长行乘批宽不超过 P。再核对会话槽、页增长与显存。试算失败必须丢弃整个临时预算。
3. 在 `dispatch/src/queue/batching.rs::admit_batch` 预留时间和资源后再提交。比较同一批合法方案的首 token 等待、解码间隔和吞吐，保留现有保守路径。不能因有一个高分候选而长期跳过老请求。
4. 记录每次实际选择的计划、阶段、批宽、有效行数、填充行数、预算拒绝原因、队列等待、设备事件时间和端到端时长。离线样本只做冷启动参考。若拆分计时后样本稀疏，保留原估计作为保守回退，避免每个精确长度都建一个统计桶。

**必要测试**　使用 1、2、4 个请求，覆盖 15/16/17、127/128/129、511/512/513 的分块和页界附近输入。超过实际上下文容量的案例应被拒绝。双模型交错请求，插入取消、显存不足和队首无法组批。记录可服务请求数、拒绝数、每实例最长等待、P50/P95 首 token 和解码间隔、吞吐、峰值显存。一次运行同时比较固定计划、仅影子记录和启用候选。若排队改善来自丢弃慢请求，该结果无效。

### 3.2　定义一次提交何时可见

[Hyperflare 完整命中](https://github.com/NVIDIA/hyperflare-inference/blob/b55f58a3a2f5ee031d70876a5376d1da3d74133e/docs/gpu-prefix-cache.md#full-prompt-hits)依赖恢复步骤和最终隐藏状态。MuxRT 的 [SessionSlot](../src/platform/native/include/muxrt/session_slot.hpp) 只复用物理空间，不能把它视为可跨请求复用的语义快照。

- **请求游标**保存已消费 token 数、待消费 token、可见输出进度和会话代次。用户看到的字符数不得参与 KV 定位。停止串截断和流式分段只影响展示。
- **状态所有者**保留当前已提交页表与状态槽。规划时创建候选更新，GPU 完成且执行器验证通过后沿用 `execution_plan.hpp` 的 pending/bank 交换发布。旧代次、重复或乱序完成均不能推进新会话。若已原地写入且无法回滚，隔离该会话直至完成确认，按原有恢复协议重放或报错。
- **计划切换**先限定在新请求。后续只有状态布局、已消费位置、待消费语义、可访问页范围完全一致，并且此前没有未完成写入，才可在提交边界切换。没有兼容性证明时保持原计划。禁止通过临时复制整个 KV 隐藏转换成本。
- **跨请求共享**另行验收。完整命中需能从精确端点得到下一次采样所需的输入。部分页必须私有写入，父快照在所有使用者退出前保持不可变。首版不以共享缓存为前置条件，对照时保持各引擎相同的缓存开关。

### 3.3　用统一回放定位最早出错的层

复用中间值、KV 回放和恢复记录。依次比较原始 BF16 前向、Torch Export、ONNX、原生全量重算、增量、候选计划和最终服务。只比较同语义输出点，不能以节点序号对齐融合前后的图。

| 最早出现差异的位置 | 优先核查 | 阻止的操作 |
|---|---|---|
| 两个前端导入之后 | 常量、形状、掩码和权重布局 | 发布双入口等价声明 |
| 全量和增量之间 | KV 写入、位置、页边界和恢复 | 开启相应增量能力 |
| 增量和候选计划之间 | 融合位置、数值精度和状态读写 | 提升该候选为默认项 |
| 原生与服务之间 | 采样、停止条件、流式拼接及取消 | 发布服务包 |

首次分叉时固定相同历史再计算，输出请求 ID、位置、阶段、计划 ID、前两名 token 与分差、状态游标及冻结输入摘要。只在诊断重放时采集中间张量，结束就删；正式测速关闭采集。外部引擎彼此不同时，记录分歧，不擅自降低逐题准确率门槛。

## 4　提交与停止条件

| 交付次序 | 具体改动 | 合入或停止标准 |
|---|---|---|
| A，已有基础 | MuxRT 6e64267f 与 AxonMill 5509744 分开交付逻辑数据和设备能力。 | 已做一条 ONNX 固定计划与一条 Torch Export 实测计划的原生部署。[记录](acceptance.md)仅证明这两条路径。 |
| B，优先执行 | AxonMill 输出候选有效范围、共存开销与失败原因。MuxRT 补充计划身份与首个分歧回放。 | 两张图分别对照单计划。结果可重放，无额外模型分支。无互补收益时保留单计划。 |
| C，独立验收 | 冻结引擎、前端和算子注册表，选一张从未适配且算子已覆盖的新自回归拓扑。 | 无手填执行步骤，双入口产出等价增量语义，经 SDK 和共享服务完成生成、续写、取消。如需新增模型专属前向，记录真实缺口。 |
| D，按证据启用 | 有互补候选后试开请求选择和多请求影子调度。 | 每种输入范围分别验收。质量、资源、安全或等待回退则禁用新路径。暂不实现在线 JIT、完整图序列化和中途迁移。 |
| E，独立发布对照 | 以 Hyperflare 为主基线，vLLM、SGLang 用于回归。使用独立客户端，单独记录安装包、配方、模型修订和实际精度。 | 同权重、精度、剪枝、投机、采样、缓存、并发、输出工作量和计时边界。不能混用离线 graph bench 和在线响应时间。只有全部发布项具备可比证据才允许声称达标。 |

已按 Hyperflare 配方核对本机 Qwen3.5-0.8B 修订并增加[独立服务测试](../replays/evidence/graph-checkpoint/hyperflare-baseline/)。不得拿它替换 Qwen3-0.6B 或 SmolLM2-135M 的既有成绩。调度模拟器、离线策略试验与 GPU 服务基线分别归档。以独立测试记录为准。

### 开批策略实机结论

[CUDA 生成回放](../replays/evidence/graph-checkpoint/hyperflare-design/README.md#cuda-整段生成对照)已覆盖默认宽度、总量受限的连续票序和同预算补位。受限时混合四请求有部分整批收益，同时第二条请求等待 P95 上升。相对默认策略，两组混合输入分别只在 6/24 和 2/24 对中更快。首版保留默认调度，不为启用补位而给图部署增加输入总量限制。实验仅供显式构建的回放宿主使用。后续优先验证新自回归拓扑的双入口兼容性与通用执行路径。

## 5　源码复核后的实施顺序

2026-12-22 再次拉取 [Hyperflare a832317](https://github.com/NVIDIA/hyperflare-inference/commit/a83231727019aa589676f71d5a4d31ac6dbf4e55)。相对本文最初的 b55f58a，只有 `heliopause/src/export/cubin.rs` 变化。配方仍固定在 00a856af。以下按 MuxRT 4d47a6ba、AxonMill 116bc41 重新排优先级，覆盖上文较早的实施顺序。外部服务实测版本仍为 flare 0.7.8。本轮没有用新源码重新构建服务。

**提交与结果交付已完成首轮验证。** [本机分项测量](../replays/evidence/graph-checkpoint/submit-cost/)显示两套负载的连续提交空档很小。第 5.2 节第二项按停止条件收束，暂缓固定地址和异步回读原型。下一项优先评估图内执行。

[最近的正式对照](../replays/evidence/graph-checkpoint/text-suite/)中，首 token 过 8/12，后续 15 步过 2/12，显存过 4/4。512 输入下两个负载估算分别还需 1.081 和 1.120 倍解码加速，即耗时约需减少 7.5% 和 10.7%。这给出了优化量级，不能把不同时期的收益相加。两项任务的逐题退步也需要独立追踪。

### 5.1　跟踪真正服务路径

| 核对位置 | 源码行为与适用条件 | 本项目的决定 |
|---|---|---|
| [离线竞选](https://github.com/NVIDIA/hyperflare-inference/blob/a83231727019aa589676f71d5a4d31ac6dbf4e55/ignition/preparation/composition_tuning.py#L161-L204) | 查询含几何、数值、工作量及候选身份。只计已准备好的调用，返回命中、拒绝和覆盖信息。 | AxonMill 在现有策略接口下比较完整执行计划，准备时间另报。候选身份保留图、权重、设备、执行器和数值语义。不同来源能证明等价时共用计划。禁止按模型名分派。 |
| [目录选形](https://github.com/NVIDIA/hyperflare-inference/blob/a83231727019aa589676f71d5a4d31ac6dbf4e55/helios/src/model/catalog.rs#L429-L495) | 先检查是否为已声明的请求形状，形状还受阶段、采样方式等约束。 | MuxRT 装载期核查能力，执行前确认实际请求满足约束。仅在已有安全计划内回退。跨精度、跨状态布局或未知算术语义拒绝复用。 |
| [在线提交](https://github.com/NVIDIA/hyperflare-inference/blob/a83231727019aa589676f71d5a4d31ac6dbf4e55/helios/src/execution/transport.rs#L2267-L2310) | 上传输入后记录 started，启动已绑定图，记录 produced。拷贝流等待 produced，按帧索引读完成记录，传输完成才复用缓冲区。相同文件中 1596 行是调优路径。 | 先测 [DecodeGraph::submit](../extensions/graph-cuda/decode_graph.cuh#L110-L132) 和 [CommandFence](../extensions/graph-cuda/command_fence.cuh#L53-L91)。把图更新开销、GPU 计算和停止检查分开。只在对应开销显著时试固定地址或异步回读。 |
| [快照预算](https://github.com/NVIDIA/hyperflare-inference/blob/a83231727019aa589676f71d5a4d31ac6dbf4e55/helios/src/scheduler/cache_memory.rs#L899-L962) | 已知新鲜的预估可以直接应用，其余路径重新计算。驱逐后按完成进度回收，保留可写页下限。 | MuxRT 调度器的只读预览不拥有页。实例在提交时重验可写页与槽位，仍在 GPU 使用的页不计入可用量。首版先验证现有会话复用，推迟跨请求前缀共享。 |
| [上游二进制裁剪修复](https://github.com/NVIDIA/hyperflare-inference/commit/a83231727019aa589676f71d5a4d31ac6dbf4e55) | Mercury 节头引用配对代码节。重新编号后要修正引用并验证，布局未知时放弃深度裁剪。 | 暂不引入 cubin 重写器。借鉴变换后独立校验，图变换改变身份后必须重新生成计划。未知自定义节点只阻止涉及该节点的无证明变换。 |

### 5.2　按独立改动实施

1. **冻结对照与计时。** MuxRT 在 [worker](../extensions/graph-cuda/worker.cu#L740-L753) 记录实际命中路径和原因。当前录图要求单批单会话、连续历史等，开启现有步骤追踪还会关掉 step_fence。新增独立计数需保证开关前后发射次数和执行分支一致。记录 capture、update、instantiate、launch 次数，主机时间、GPU 事件、停止检查等待、首末 ID 到达时间分别报告。重叠区间禁止直接相加。正式测速关闭插桩。实际计划没走录图时先分析普通路径。
2. **一次只改一个边界。** 若更新占主要空档，CUDA 执行器仅在单会话保留区试固定地址，位置与页表内容作为数据更新。缓存键包含设备上下文、计划、阶段、形状、缓冲区地址与分配代次。任一变化先使旧绑定失效。若同步回读更突出，单独试固定大小的完成记录和事件，保持原有逐步停止语义。两项都小则终止这两项试验，回到整步 GPU 与发射时间分布。首轮不增加常驻 GPU 工作线程。
3. **验证所有权。** 提交时记录会话代次、步号和槽位，计算结束只允许拷贝，回读成功且代次匹配才发布。取消后屏蔽输出，完成之前禁止复用写入区。覆盖首步 EOS、末步 EOS、非有限值、取消后立即复用、旧回执重放、页边界和分段续写。对照 [执行事务](../src/platform/native/include/muxrt/execution_plan.hpp#L247-L277) 的 bank 交换检查逻辑状态，单独检查物理缓冲区生命周期。失败时禁止从未确认进度继续。
4. **离线择优。** AxonMill 对现有直接执行、更新录图和通过上述验证的候选做相同输入的正反序配对。优化策略允许替换，输出适用范围、常驻与峰值开销、失败原因和回退项。MuxRT 仅装载支持的制品。若单个方案覆盖全域或不同区间没有重复出现的互补收益，继续交付单计划。
5. **独立发布检查。** 固定同卡、权重修订、BF16、剪枝、投机、采样、缓存命中、并发及输出长度。先对 Torch Export 和 ONNX 的两种拓扑逐步核对，再跑真实检查点的两种顺序、16/128/512 输入、首 ID 与后续 15 步、显存、逐题正确率和同卡多模型回放。首 ID 包含服务开销，单列 GPU prefill 计时。缺少同条件 Hyperflare 实测时，发布验收保持未通过。

### 5.3　本轮证据与停止条件

- 本机复算[既有逐步录图实验](../replays/evidence/graph-checkpoint/decode-step/)，192 条序列一致，预热后 1440 次更新无重建。三个长度相对直接执行节省 7.12% 至 7.90% 和 2.76% 至 2.93%。这组数据支持保留已有路径，无法证明跳过更新还能节省相同比例。停止以降低重建次数为主要目标。
- [双入口复测](../replays/evidence/graph-checkpoint/shared-history/)验证同一组历史依赖可有不同计算语义。保留逐节点诊断，找到边界后回到跨拓扑验收。分支图回归通过不会消除历史真实模型的逐题差异。
- [开批实测](../replays/evidence/graph-checkpoint/hyperflare-design/)不支持默认开启受限补位。已有两项独立 HTTP 客户端测试本轮复跑通过。保留[独立基线](../replays/evidence/graph-checkpoint/hyperflare-baseline/)，不把随机 token 的 HTTP 耗时用于证明模型质量。

在 MuxRT 根目录复核历史记录与客户端，无需下载模型。

> Historical example retired. See revision 795d1c3a for the original procedure.

## 6　按本机证据调整实施顺序

复核 NVIDIA 主仓库 HEAD，仍为 `a83231727019aa589676f71d5a4d31ac6dbf4e55`。以下决定更新第五节实验后的优先级。范围限于单卡 BF16 自回归。AxonMill 离线产出可重建的选择，MuxRT 在请求到达时决定能否执行。两者通过制品交换信息，均不依赖 Hyperflare。

### 6.1　先把离线结论变成可重放的运行条件

1. **重建参数。** [reproduction_arguments](https://github.com/NVIDIA/hyperflare-inference/blob/a83231727019aa589676f71d5a4d31ac6dbf4e55/ignition/preparation/rebuild_manifest.py#L434-L467) 从实际计划还原导出选项，剥离本机路径，并补全推导出的并行度。AxonMill 的同类缺口是选了 SDPA 的检查点会按默认 eager 重新导出。实测计划随 `sources.json` 保存有效的 `capture_attention`。恢复方沿用该值，继续比对两份导出摘要、计划、权重、worker 和清单。无字段的旧记录按 eager 处理。外部图沿用原图语义。禁止从回执执行任意命令。
2. **身份与适用范围。** [forward_source_identity](https://github.com/NVIDIA/hyperflare-inference/blob/a83231727019aa589676f71d5a4d31ac6dbf4e55/ignition/preparation/source_identity.py#L66-L96) 把本地执行代码和扩展源码纳入编译缓存身份。[组合测量](https://github.com/NVIDIA/hyperflare-inference/blob/a83231727019aa589676f71d5a4d31ac6dbf4e55/ignition/preparation/composition_tuning.py#L171-L204) 另把几何、数值、负载和候选集纳入查询。两种检查用途不同。MuxRT 装载时验证制品能执行。AxonMill 重用排名时还需核对设备、执行环境、测量协议和候选集。若仅后者有变，保留可执行的默认项，撤销沿用旧排名的资格。待补负例包括保持图不变、单独替换策略程序或改变并发分布。
3. **选择范围。** [select_shape_with_drafts](https://github.com/NVIDIA/hyperflare-inference/blob/a83231727019aa589676f71d5a4d31ac6dbf4e55/helios/src/model/catalog.rs#L462-L494) 先按阶段检查批宽、行数和打包容量。64 行粒度来自该实现。MuxRT 从设备能力报告取边界，用实际形状检查。仅当两组反序留出测试都出现互补赢家，才从 AxonMill 试交付第二条路径。先在开请求时选择，禁止运行中改写历史布局。

### 6.2　把资源和完成条件当作独立验收项

| 参考行为 | MuxRT 责任方与故障注入 | 通过标准 |
|---|---|---|
| [无解的联合预算保留已有缓存](https://github.com/NVIDIA/hyperflare-inference/blob/a83231727019aa589676f71d5a4d31ac6dbf4e55/helios/src/scheduler/cache_memory.rs#L1494-L1525) | 调度器先预估，实例提交前重验。让两个请求分别可放入、合计越界，再在预估与提交之间占用余量。 | 后一请求等待，原会话可继续。无效预估不驱逐、不释放、不重复记账。先验会话与工作区，跨请求共享页留到后续。 |
| [poll 按最早未完成的 fence 检查传输，拷出期间仍持有槽位](https://github.com/NVIDIA/hyperflare-inference/blob/a83231727019aa589676f71d5a4d31ac6dbf4e55/helios/src/execution/transport.rs#L2390-L2440) | 执行器在首步后取消一个会话，立即请求复用槽位。另测迟到的旧回执和回读失败。 | 完成前保持占用，取消后无新输出，幸存请求与隔离运行逐 ID 一致，旧回执不能推进新会话。仅对共享同一资源的操作约束顺序。 |

已复跑 MuxRT b30b8cb6 的 [dispatch 准入测试](../src/platform/crates/dispatch/tests/admission.rs)，204 项通过。覆盖取消保留预算、释放确认、跨阶段余量重验和排队后重新检查容量。该结果不覆盖 GPU 异步传输错误或未来的共享页实现。

### 6.3　按收益停止与继续

- [提交测量](../replays/evidence/graph-checkpoint/submit-cost/)中，15 步无停止检查时图间空档合计 0.008 至 0.011 ms，有检查时为 0.124 至 0.140 ms。相对 20 至 58 ms 的阶段耗时，优先级低。保留逐步停止。并发服务出现新的阻塞证据再试异步回读。
- [关闭现有分支调度的对照](../replays/evidence/graph-checkpoint/branch-activity/)显示保留它可节省 2.48% 至 12.19%。这是已有能力。两种新拓扑的[末行需求传播](../replays/evidence/graph-checkpoint/query-dag/)通过双入口正确性检查，均未稳定加速，保留原计划。
- 下一轮只对整图候选比较未经插桩的首 ID 和后续 15 步。出现逐题退步先按相同输入前缀复核导出、增量及服务三层。只有通过逐题、显存和反序性能检查后才更改默认值。具体引擎、长度、结果与原始证据见[外部对照](../replays/evidence/graph-checkpoint/text-suite/)。Hyperflare 当前用不同检查点，始终单列。

[双入口同卡验证](../replays/evidence/graph-checkpoint/sdpa-resident/)已完成重建、槽位冲突、首步后取消与幸存输出核对。完整预算下共用进程仅少 2 MiB。扣除一份上下文预算后少 194 MiB。继续保持按资源所有者计费，未验证共享条件时不扣除预算。下一步优先复核服务层竞争和释放确认。

## 7　阶段组合与提交边界

2026-12-22 拉取 NVIDIA 主仓库至 [22853e7](https://github.com/NVIDIA/hyperflare-inference/commit/22853e7540442a10958619f8ce3394e18d464ea2)，配方仍为 00a856af。核对 MuxRT 82914a4c 与 AxonMill c512672。以下为研发决策，未启用跨计划热切换。Hyperflare 只参与独立对照，本轮未重编其服务。

### 7.1　先解决阶段交接

Hyperflare 的 [catalog](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/model/catalog.rs#L429-L500) 将普通预填充、末段预填充、混合批等作为不同请求形状处理。单请求预填充要求 64 的倍数，多请求另验打包容量。这些数字依赖配方。MuxRT 应复用显式声明适用范围的做法，保留自己的长度范围。

MuxRT 已有[非末段跳过纯计算尾部](../extensions/graph-cuda/worker.cu#L799-L818)和[阶段绑定](../extensions/graph-cuda/worker.cu#L1229-L1238)。[回放校验](../extensions/graph-cuda/worker.cu#L743-L750)要求连续历史、单批、单会话等。AxonMill 的 compete_plans.decode_graph 同时改变连续历史与回放开关。直接用原计划预填充后换成回放计划，无法保证后一阶段能读到同一份历史。相同权重摘要也不能证明物理打包、临时空间和地址兼容。

历史复算工具先复核双入口的历史选型，再逐字段比较每个检查点五份计划的 20 个有向异名组合。两个检查点各有 8 对改变连续历史要求，4 对只改变工作区预留，另 8 对涉及结构差异，需要重新生成完整执行计划。分类按上述顺序取首个原因。没有一对能据此直接新增可部署组合。运行时将 AxonMill 仓库根目录加入 PYTHONPATH。

> Historical example retired. See revision 795d1c3a for the original procedure.

- SmolLM2 的首 ID 最优为原计划，后续 15 步最优为预留工作区的 combined。后者相对原计划两列最低速度比分别为 0.967、1.200。两阶段的领先者恰好跨历史布局。保留原计划。
- Qwen3 的两列最高下限均来自预留 combined，无需拼接。已有选型仍为动态 combined，最低速度比为 1.038、1.082。单列极值只用于排查，完整选型仍按原策略复核。
- 上述数据来自[已保存的内部对照](../replays/evidence/graph-checkpoint/replay-storage/)，首 ID 包含预填充以外的工作。两个阶段的下限可能出现在不同输入上，不能相加推算端到端性能。

### 7.2　按依赖推进的实验

| 顺序与负责人 | 应交付的变化 | 验收和停止条件 |
|---|---|---|
| 1　AxonMill 离线策略 | 在同一图、权重、设备与执行器下比较三项。保留原计划，构造只开连续历史的直接执行对照，再加同布局回放。先排查已有候选，去重后只补缺项。沿用策略扩展入口，按能力生成，禁止按模型名分支。 | 分别量化历史布局和回放的影响。两个来源逐 ID、分数、显存和反序实测都符合要求才保留。找不到稳定互补收益就结束组合实验。 |
| 2　MuxRT 执行器 | 仅在第一步证明有收益时，尝试在一次装载内绑定不同阶段的实现。执行器拥有权重视图、KV 与工作区。构建器复验图依赖、地址生命周期和阶段读写范围。自定义节点缺少副作用说明时停止跨节点改写。 | 用单行、分块边界前后、末段、续写及取消重入验证。故意替换布局或权重必须被拒绝。完整组合重新计时，禁止拼接两个历史分数。 |
| 3　MuxRT 调度与设备 | 仅在服务追踪出现提交等待时，分别表达提交前是否要求队列为空、提交后是否阻止后继。先用现有回执离线推演，不改变实际提交顺序。 | 非末段接末段允许有条件排队。前项未提交、等待反馈、取消未完成或槽位仍被占用时禁止越过。旧回执不得推进新槽位。无排队收益就不引入第二个在途任务。 |
| 4　发布验收 | 同卡同权重同精度、同剪枝和投机配置，固定采样、缓存状态及并发，分别测 Torch Export 与 ONNX。 | 逐题无新增损失，显存、首 ID 和后续解码分别达标。缺相同检查点时不能判定达到 Hyperflare 基线。 |

第三步来自 [protocol.rs](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/execution/threaded/protocol.rs#L24-L105) 和[协调器测试](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/execution/threaded/coordinator_tests.rs#L1474-L1534)。上游最多两个在途帧，检查前帧是否已提交、是否阻塞后继及图能否流水执行。末段预填充可以跟在合格的普通预填充后，自己仍可阻止后继。批量输出回读另有清空队列要求。直接把队列深度改成二无法提供这些保证。

### 7.3　最新上游修复的适用范围

[主机内存分段注册](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/runtime_core/mod.rs#L11513-L11555)以 512 MiB 为常规边界。切点落在一个映射分配内部时，向后扩到分配末端并按页对齐，重复检查，下一段重新靠齐。原因是相邻注册区域即使虚拟地址连续，跨区的图拷贝也可能失败。[上游回归](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/runtime_core/mod.rs#L12362-L12482)故意构造跨界分配。

MuxRT 的 [CapturedGraph](../src/plugins/devices/cuda/native/include/muxrt/cuda_graph.cuh#L70-L108)使用单次分配的中转区。暂不移植分段注册器。将来若引入大块映射权重或持久图，须在创建拷贝节点前证明其范围位于单次注册内，补齐恰好落界、跨界、连续延伸和失败释放测试。该约束归 CUDA 插件，AxonMill 不依赖主机页大小。

本机 RTX 5060 Ti 上重新编译并运行 [graph_transfer](../src/plugins/devices/cuda/native/tests/graph_transfer.cu) 与 [weight_upload](../src/plugins/devices/cuda/native/tests/weight_upload.cu)，锁页成功和模拟分配失败路径均通过。独立基线客户端两项测试通过。历史回放工具 复核 Torch Export 与 ONNX 的既有服务记录，匹配 96 个 token、两次槽位复用。以上未执行上游跨注册区复现，也未产生新吞吐测量。
