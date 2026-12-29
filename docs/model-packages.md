# 模型包与插件

**常用入口**　[原生接入](#原生接入) · [接收外部制品](#接收外部制品) · [增量执行计划](execution-plan.md) · [部署配额](deployment.md)

模型包可以通过[增量执行计划 v1](execution-plan.md)声明阶段、节点依赖、状态布局与恢复约束，使用内置原生游标执行。

## Optional native resident layouts

A native worker can offer equivalent layouts in the target's
`worker_options.muxrt_resident_layouts` array. Each entry contains
a nonempty unique string `id`, an unsigned `extra_mib` and a list of
queue features in `requires`. Declare increasing positive costs relative
to the base resident budget, in preference order from smaller to larger.
Costs include the difference in allocator rounding. The base layout
must work when the selected ID is absent. Layouts preserve weights,
task semantics and all input, session and workspace limits.

A local package with multiple profiles may set
`worker_options.muxrt_smaller_profile` on the base target to the name
of an equivalent target with a lower resident charge. Both must bind
to the same worker, release, queue and execution contract. Each target
may offer layouts with its own incremental costs. When placement
selects the smaller target directly, the allocator considers only its
offers after reserving all base peaks. Cross-profile calibration measures
each profile's base and eligible layouts against the original base.
The allocator compares absolute resident costs across both profiles. An already selected
layout on the comparison target is invalid. The package guarantees that
the storage options preserve the model and computation. The host checks
eligibility before calibration and never constructs a plan from cached
measurements. When the alternative beats the original base under the
[workload rules](first-chat.md#optional-layout-calibration), its lower
charge becomes the starting point for joint allocation. Returning to
a faster cached layout then costs the full difference from this lower
charge. Explicit profile selection takes precedence.

For profile comparisons, both targets normally publish identical
opening rules. A smaller target can extend the maximum array length
for a task by adding an unpadded `open_batch_work` cap when the base
has no work caps. The selector and positive minimum length must agree.
The cap must cover the base maximum length times its full step width.
The host checks this before linking the plans. The selected profile
keeps its own expansion range and total work limit.

A worker can mark offers with `"calibration_only": true`. The host
skips these offers in both uncalibrated allocation rounds, even with
ample capacity. A matching timing report can enable them after the
ordinary output, device, budget and phase checks. A missing, stale
or invalid report restores the uncalibrated behavior. The host strips
all offers before worker launch. Update the host before importing
packages that use this optional field.

A worker may mark individual entries with `"intermediate": true`.
These optional steps use the same IDs, cost ordering and device checks.
Without calibration the host allocates regular tiers across the whole
pool first. It distributes any remaining capacity in rounds among
uncalibrated plans, charging only the difference from the current tier.
Packages declare exact costs even when allocator rounding is nonlinear.

Calibration measures the regular tiers that fit and the most expensive
fitting offer if it is intermediate. When that boundary is also
calibration-only, the host tests one additional fallback if available.
It takes the largest calibration-only offer above the last fitting
regular cost and at or below the midpoint between that cost and the
boundary. With no regular tier the starting cost is zero. The rule
applies separately to each profile. A measured intermediate competes
on the same terms as any other measured tier. Unmeasured layouts remain
ineligible for that plan until the next calibration.

When resolving a local native deployment the host considers fixed plans
with one compute queue and a declared pool domain. It takes the lower of
physical availability after system reserve and outstanding unbacked
grants, and logical capacity after existing grants. It deducts the fixed
peaks of all deployed plans, including those without prewarm, then
compares all affordable layouts in each pool when calibration covers them.
It chooses at most one layout per plan. If calibration batches specify
`completion_target_us`, it minimizes the frequency-weighted sum of positive
batch overruns first. For equal overrun, including workloads without any
targets, it maximizes measured time savings relative to the base plans. A more expensive tier can win
even when that leaves another plan at its base. Equal savings favor
lower total cost, then the first combination encountered.
When two or more plans offer choices in the same pool and all have
valid measurements, the host also considers compact profiles that are
slower in isolation. The memory they free can enable a larger measured
saving on another plan. Per-batch phase requirements still apply.
If any participating plan lacks calibration, each measured alternative
must improve on its own primary base before the host shares spare memory.
A profile change requires enough known capacity for the combined peaks.
A valid timing report restricts its plan to measured tiers. Rerun
calibration to consider larger tiers after memory pressure clears.
If a plan with no valid report has an affordable regular tier, the host offers each plan
one upgrade per round. Fully measured rounds maximize savings from
current layouts, while incomplete rounds follow declaration order.
The host minimizes weighted target overruns, then weighted median
completion times by default. For plans using `completion_slack_pct`,
eligible measurements in the tolerance band contribute the same best
completion cost. When summed completion costs tie, the allocator compares
summed first-output savings for those plans, including each starting
layout's measured latency. Plans without the preference contribute zero
to this tie-break. Lower memory use breaks any remaining ties.
First-output targets also allow the host to narrow
or disable a declared `open_batch_expand` range for the chosen layout.
The package retains control of the maximum range and step width.
See the
[calibrated workload](first-chat.md#optional-layout-calibration).
Each declared batch count applies over the same time window across
models. A single batch without an explicit count contributes once.
Unknown free memory or unmet device requirements leave the base plan
intact. The planner adds the selected cost to resident MiB and sends
the opaque ID as `options.muxrt_resident_layout`. The offer list is
removed from the resolved options. A pre-resolved catalog retains its
selection. Normal admission and cross-process launch checks still apply.
The host never adjusts an active instance's fixed pool in place.

## 原生接入

原生模型通过 muxrt_model.json 声明配套文件、设备目标、资源和工作进程。native_worker 必须指向包中明确列出的可执行文件。设备插件也可以直接绑定原生目标。阶段导出使用 tvm_ffi 共享库。旧脚本包需要重新构建。

### 合批的内存与时间预算

计划可声明 `batch_work_mib` 数组，第 1 项对应一行，第 2 项对应两行，依次类推。每项包含与 `work_mib` 相同的全部物理内存域，给出该宽度下任何可执行步骤的临时工作区上限，单位 MiB。各域额度随宽度单调递增，未列出的宽度沿用 `work_mib`。例如某编码器计划在 GPU 上允许最多四行，四档工作区可分别填写 8、12、17、22 MiB。调度器保留各活跃会话的独立额度，同时为整批计一次工作区。每轮根据逻辑账本和探测到的可用内存决定能加入多少行。

单会话可通过目录工具 `--step-slice-ms 30` 或清单顶层 `step_slice_ms` 设置每步软时间预算，单位为毫秒，取正整数。直连 SDK 使用该值，共享服务还会为同一计算队列上有时限、调度优先级不低于当前请求的工作预留时间。即便未配置固定时间片，同队列请求的剩余时限也可触发预算。装载和打开会话消耗的时间会从竞争请求的剩余窗口扣除。独立设备上的时限请求可以同时执行。

评分任务的分块方式由模型插件负责。Kev 在同一执行计划上按 `chunk` 对预填充分块，最后一块取剩余输入长度。页额度不足时，它先请求接下来一整块需要的容量。这样，相同输入的分数不会随同机请求的到达顺序改变。调度器可以在块间让路，单块计算可能超过时间片。生成任务仍可根据软预算选择块长。一次调度若先补充缓存额度或重建常驻对象，执行器会在后续模型步开始时传入剩余的竞争时间。


交互策略会把批内请求最早的剩余时限用于选批。部署方也可在清单顶层设置可选的 `batch_slice_ms`，给单次合批设定软时间目标。每次成功的热态派发采样一次。续跑时，兼容键决定哪些请求可以合批。调度器按计划、任务、兼容键、下一阶段、工作量和批宽估时。插件可通过 `next_phase` 和 `telemetry.next_batch_work.units` 表达下一步的计算负载。工作量按 1、2–3、4–7 等区间分组，缺失值单独记录。

续跑时，如果候选会话使预计批耗时超过当前窗口，调度器会保留已选会话，继续按票号尝试后面的兼容会话。跳过的会话保留排队位置和原有时限，既不占用批宽，也不改变已选会话的工作量和上限。调度器仍会为等待中的限时会话预留时间。首步合批继续采用有序前缀。

同类批次缺少当前宽度的样本时，按最接近的较小批宽外推。混合批次按各类行数匹配历史样本，行序无关。首次遇到某种组合时，若每一类都有可用估计，则累加各类估计。否则回退到计划的 `step_ms`，没有估计时按资源额度选批。首行依然能够推进。轮转策略沿用自己的选批规则。启用 `trace` 可查看选定的 `batch_width`、`estimated_step_ms`、`batch_window_ms`、`reserved_work_mib` 和实际往返 `ms`。[单卡额度与重复回放](acceptance.md#按显存额度阶段成本与时限选批)

同一优先级与等待级别内，交互策略按请求剩余时限减去预计执行耗时排序。模型包知道同阶段剩余步数时可用 `remaining_steps` 声明上界；其余情形估到下一安全点。较早入队的普通请求在单步能及时归还设备时可先行，扩大批宽时还须给竞争该设备的有时限请求留出时间。首次派发遇到冷启动预计超时时，若兼容的热实例有会话名额、可用内存以及可估计的设备释放时间，可等待一次热实例。服务继续处理其他可执行请求。开启 `trace` 可在首步的 `route_wait` 查看两条计划、冷路径估时、预计占用和实际等待。以上均为调度估计。设备耗时随输入和外部负载变化。

### 查看时限风险和超时回执

通过本机服务发送 `{"resources":true}`，或调用 Rust 客户端的 `Client::resources()`。`deadlines` 为每个设置了 `deadline_ms` 的活动请求列出状态、剩余毫秒、预计设备占用时间，以及可估计的下一安全点和同阶段剩余耗时。请求在队列中时，预测计入当前在途派发的剩余时间；请求已经合批执行时，各行使用整批的剩余时间。插件提供 `remaining_steps` 时才外推同阶段后续工作。未来其他排队任务、释放内存的等待以及等待用户输入的时间无法从单步耗时得出。

| 状态 | 含义 |
|---|---|
| `at_risk` | 当前各候选路径已知的预计耗时均超出剩余时限。即使缺少新任务的单步样本，已占用设备的工作也可能单独耗尽预算 |
| `within_estimate` | 至少有一条路径的可估计工作在预算内。完整任务可能还有未声明的后续阶段 |
| `unknown` | 现有信息不足。尚未得到采样的冷启动、超过原估时的在途步骤、外部输入或迁移维护均可能出现该状态 |
| `expired` | 已到时限，绑定实例仍可持有会话及资源，直到工作进程确认释放 |

多个限时请求必须在同一计算队列逐个执行时，交互策略按截止时刻排序，累计每个请求到下一安全点的预计耗时。每经过一个截止时刻，剩余时间减去截至该时刻的累计工作，最小差值用于限制普通请求借用一轮执行、扩批和协作式步长。有可替换设备、可合批步骤或缺少耗时估计的请求继续沿用原有逐请求估算。资源查询的 `serial_deadline_queues` 按队列列出最紧的截止请求、该时间窗内的步数、预计工作毫秒和带符号的余量。负值表示仅这些已知串行步骤就可能超过该时间窗。该统计不含加载、在途工作和等待内存的耗时。

配置日志目录后，信息级日志为每个请求最多发出一次 `deadline_at_risk`。超时回执维持 `error_kind=deadline`，同时给出时限、总耗时、超出时限的毫秒数、首次派发耗时、累计工作时间及结算时的会话状态。排队到期的请求首次派发字段为 `null`。运行中超时的请求按插件安全点完成或取消；启用 `trace` 可看到实际走过的工作阶段。工作时间度量执行器往返墙钟时长，包含工作进程内等待，合批中的每行均观察到该批时长。[实测记录](../replays/evidence/small-gpu/deadline-outcomes.json)

### CUDA Graph 的显存额度和回收

Qwen 的词表投影支持按行数捕获。部署方可以在计划的 `options` 中同时设置 `"cuda_graph_buckets": [1, 4]` 和 `"cuda_graph_bucket_mib": {"1": 3, "4": 24}`。数值是为每个桶留出的常驻 MiB，按目标卡和实际权重校准。显式分配的合计必须放得进该计划在权重额度和缓存池额度之外的 GPU 常驻空间。只配置桶列表的旧计划仍可运行。

显式额度为零、缺少该桶额度或输入输出张量的最低成本已超额时，执行器直接用普通投影。首次捕获还会量出静态输入和图私有池实际占用；若超出该桶额度，就释放这次捕获并继续普通计算。首次探测仍需要工作区预算。用请求的 `trace` 查看 `cuda_graph_buckets` 中的行数、重放次数、捕获耗时、私有池和合计字节数。图使用的常驻权重单独计费。

另一个模型争用 GPU 时，设备插件可以在安全点回收图，保留词表权重和会话。调度器按实例确认返还的整 MiB 记账。设置了每桶额度的实例，在同一形状再次至少两次需要投影、且距回收已超过该桶上次捕获耗时后，可以申请恢复。调度器为当前步和重新授予的额度计账，还会预留同额度的空闲余量，并检查相关交互请求的时间预算。容量不足时继续普通投影。旧计划只有桶列表时，回收后在下次装载时恢复图。[初次回收](acceptance.md#cuda-图桶与同卡模型的显存借用) · [原实例重新授额实测](acceptance.md#运行中恢复可选常驻对象)

## 接收外部制品


Qwen 的变体可通过 `variant.json` 的 `tensor_overlays` 提供物理裁剪后的投影权重，通过 `layer_shapes` 更新对应层的维度。规则分组的注意力只需声明头数。若剪枝或重排改变了分组，在该层声明 `q_to_kv`，按实际 Q 投影的行顺序给出每个 Q 头对应的 KV 头下标，从 0 开始。例如 7 个 Q 头可使用 `[0, 1, 0, 1, 0, 1, 0]` 访问 2 个 KV 头。Q 投影中的门控行和输出投影中的列须与该顺序一致。其他层继承基础配置。内置 Qwen 插件在装载时校验映射与各投影形状，页池按实际 KV 头数、精度和页宽分配。此能力属于模型与算子插件，外部模型仍可自行解释任意权重布局。[真机对照](../replays/evidence/small-gpu/kv-head-variant.json)

历史离线实验与当时使用的脚本可在提交 `73dde4b` 查看。当前开发及验收围绕请求调度、执行结果、资源占用、等待时间和故障恢复展开。


### 在共享服务中迁移活动会话

Rust 客户端可调用 `Client::relocate(id, target, staging_mib)`。Unix socket 接受同一控制请求，例如 `{"relocate":"session-7","target":"text-b","staging_mib":64}`。目标计划须已加载、满足请求原有约束，两个执行插件均须支持有界状态快照。服务在计算安全点预留目标会话、两端工作区和主机暂存额度。目标确认恢复后释放源副本，后续输入和取消沿用原会话 ID。预算拒绝或插件拒绝快照时，健康的源实例继续服务。调用方可以指定目标实例。

有界迁移按导出目录内所有普通文件的长度之和核算，包括嵌套文件、格式头和会话元数据。SDK 的 `relocate_with_staging_limit` 接受字节，服务的 `staging_mib` 以 MiB 计。模型插件在导出时遵守额度，执行器在导出回执之后、调用目标恢复之前独立核对目录。超额时可在源实例继续或增加额度重试。有界迁移成功后，顶层 `serialized_bytes` 是执行器核对的值，`snapshot` 和 `destination` 保留插件回执。服务的迁移轨迹与完成日志带有相同的字节数。这个数描述序列化文件长度，不能直接换算为设备总线流量。[边界回归](../src/products/muxrt/tests/snapshot_directory_limit.rs) · [真机结果](../replays/evidence/small-gpu/snapshot-directory-budget.json)


共享调度服务也能在资源不足时自动合并常驻实例。执行插件通过装载报告的 `snapshot_group` 声明可交换的状态格式和制品身份，并在握手时声明支持有界快照。调度器优先选择直接执行、回收空闲对象或卸载空闲实例。如果高优先级请求仍无法准入，调度器会检查整个源实例上的会话能否转到同一兼容目标，逐次预留搬运峰值，复核源实例卸载后各内存域能否满足等待请求。每次恢复后重新评估队列，正常卸载确认后才归还原实例额度。会话轨迹中的 `relocate.resources.waiting_request` 记录触发该决策的请求。清单顶层设置 `"pressure_migration": false` 可以关闭自动合并，保留显式迁移入口。

支持主存换出的执行器还可以在装载报告中声明 `"host_checkpoint":"directory-v1"`。插件须能将已提交状态导出为目录中的普通文件，并在重新装载同一制品和计划后校验及恢复。调度器预算允许时会保存源实例上的全部会话；任一导出拒绝，原实例继续执行。恢复前重新为设备、暂存和需要的缓存增长授额，已挂起的输入序号及固定计划仍绑定原会话。资源查询中的 `host_checkpoint` 表示服务进程持有的主存额度。关闭 `pressure_migration` 会同时关闭自动整组换出。

当同一源实例有多个可行目标时，调度器为每个目标检查整组会话能否迁入。交互策略按源计划、目标计划、任务和插件声明的下一阶段查询成功搬运的耗时，求和得到整组迁移估时。既有热态排序的首选副本也有完整样本时，交互策略从有完整样本的目标中选预计搬运时间最短的一条，微秒级估时相同则沿用热态优先级。首选缺少样本时保留首选。每个会话迁移确认后，调度器重新检查其他会话与当时的容量。前台请求开启 `trace` 后，源实例的 `lifecycle.last_replica_choice` 会记录最近一次多目标比较中的首选、实际选择和各目标的整组估时（毫秒）；缺样本的目标显示 `null`。轮转策略沿用自己的副本排序。[GPU 与 NPU 自动选路回放](../replays/evidence/intel-npu/automatic-replica-routing.json)

副本迁移、整实例换出到主存、从主存恢复都使用主存中转。调度器在派发时登记，收到结束回执后结算。资源查询和请求轨迹中的 `peak_host_staging_ops` 是该操作从派发至回执期间，在途中转操作数的最高值。估算时按路径和任务阶段区分独占（`solo`）与重叠（`overlapping`）两组成功样本。副本比较和副本迁移与主存换出的比较会记录 `staging_load`。缺少对应条件的样本时使用原有可行性与热态排序。观测区间包含序列化、模型恢复钩子和工作进程回执，物理链路带宽需要单独测量。[GPU 与 NPU 并行中转回放](../replays/evidence/intel-npu/staging-overlap.json)


如果已有兼容常驻副本，且同一源实例也能整组换出到主存，交互策略可以根据本次服务运行的历史样本作选择。两条路径先分别通过会话兼容性、搬运峰值、前台准入和对应的容量检查。副本路径按方向、任务和阶段估计每个会话的迁移耗时，合计后加上源进程退出时间。主存路径取相同会话数的一次整组换出记录，再计一次模型冷加载和每个会话的恢复耗时。完成回执用于校准，预算归还仍需执行器确认。

通常选择预计总开销较低的路径。若前台请求设置时限，先从剩余时间中减去可估计的前台工作耗时。如果副本路径预计无法及时腾出空间，策略优先选择能较早释放设备的路径。缺少匹配的迁移、换出或恢复样本时，沿用可行的副本迁移。可以通过 `{"instances":true}` 查看源计划的 `lifecycle.last_placement_choice`，其中记录触发请求、两条路径预计多久能释放资源、主存路径后续恢复耗时、前台可等待时间及实际选择。当前比较范围是已选副本迁移方案与同一源上的主存换出。[同卡双路径回放](../replays/evidence/small-gpu/placement-cost.json)

交互策略按本服务内该计划最近一次成功装载的耗时估算重载成本，未观测的计划沿用清单 `load_ms`。冷计划路由还计入请求阶段的单步估时；选择可回收实例时，同时考虑最近使用轮次和重载成本。轮转策略及只实现旧接口的自定义策略沿用各自的排序。单独已超物理容量的冷计划不能触发其他实例卸载。

执行插件在已知同一阶段可自行跑到结束时，可在 `Progress` 中返回 `next_phase` 和正整数 `remaining_steps`。后者是剩余执行步数上界。Qwen 普通贪心生成在最后一块 prefill 完成后报告这一提示。交互策略仅在拟整组换出时比较成本，使用同计划、任务及阶段兼容键的实测单请求耗时，估算整组跑完的时间。若前台已等时间加上该估时仍在可避免的冷装载时间以内，调度器允许后台继续推进，并在下个安全点重算。前台带显式时限、后台等待输入或授额、任一会话缺少上界或成本样本时，继续按原有换出条件处理。`instances` 查询中的 `lifecycle.last_drain` 记录最近一次实际放行后台步骤时的依据。[等待与换出对照](../replays/evidence/small-gpu/drain-cost.json)

### 交付 C++ 模型与权重


| 模型已有的入口 | 对接方法 |
|---|---|
| 单次 C++ 前向 | 继承 `muxrt::ForwardModel`，在工厂中从包目录读取权重，在 `predict(task, input)` 返回 JSON 结果。`main` 调用 `muxrt::serve_forward(factory)`。 |
| C++ 多步或增量推理 | 实现 `muxrt::Model::open(task, input)`，返回模型自有的 `muxrt::Session`。每次 `step()` 返回带阶段名的进度，`input_boundary` 表示等待输入，`output` 表示结束。需要后续输入时实现 `append(chunk)`。驱动核对输入序号并在结束、步进报错、取消或卸载时释放会话对象。追加输入被拒绝时保留原会话位置，可重试。入口为 `muxrt::serve_model(factory)`。 |
| C++ 批量前向 | 模型可另外继承 `muxrt::RequestBatch`，实现 `predict_batch(task, inputs)`。在目标的 `batch` 中按任务声明最大批宽。每个成功位置交付带 `output` 的终结进度。 |
| C++ 连续合批 | 模型可另外继承 `muxrt::StepBatch`，实现 `step_batch(sessions)`，在 `step_batch` 中声明任务上限。由模型在安全点返回 `batch_key`。本次借用的会话对象按输入顺序排列，模型返回对应的新进度或错误。 |
| 自有 ABI 1 工作进程 | 直接交付程序。可以使用其他语言，也可实现已有协议的状态快照等操作。 |
| 依赖设备插件派生执行条件 | 同时提供 `native_worker` 和 `provider_options`。设备插件仍校验制品，提供输入约束、计划选项及启动所需的参数和环境。随包程序需能消费该绑定结果。 |

工厂接收已安装的包根目录和计划，`plan.compute` 给出实际设备。模型可提供 `warmup(config)` 和 `load_report()`。每步的设备操作须在交回安全点前完成。C++ 公共头文件使用 C++17 与 nlohmann/json，均在编译模型时使用。[单次前向接口](../src/platform/native/include/muxrt/forward_worker.hpp) · [会话接口](../src/platform/native/include/muxrt/model_worker.hpp)

`src/platform/native/include` 只含与厂商无关的 SDK 头文件。CUDA 固定内存池适配器属于 CUDA 设备插件，位于 [src/plugins/devices/cuda/native/include](../src/plugins/devices/cuda/native/include/muxrt/cuda_fixed_pool.hpp)，编译时另加该目录。原平台转发头已删除。使用 `<muxrt/cuda_fixed_pool.hpp>` 时须显式传入 `-Isrc/plugins/devices/cuda/native/include`。

固定池默认在启动时为可用池额度提供物理显存，适合运行期还需要申请工作区或会话缓冲的执行器。
若所有槽位、权重和工作区在加载时已完整分配，可显式构造
`muxrt::CudaFixedPool pool(muxrt::CudaFixedPool::Lifetime::LoadOnly);`。
这种模式使用私有池，不替换设备默认池。插件必须通过 `pool.take` 取得持久缓冲，不得在推理时另行申请设备内存。
`fixed_ready` 同步后核对已用量、物理分配量和进程用量，空池拒绝就绪。
就绪后回执中 `sealed` 为真，`pool_limit_bytes` 等于实际分配的 `backed_bytes`。
此后 `take` 拒绝新分配，非零 `with_workspace` 返回 false，已有缓冲仍可使用和释放。
调度器保持完整的峰值额度到卸载，`unbacked_mib` 仍计入跨进程保留量，不能据此增加并发。

自回归执行器可向 `Generation` 构造函数传入由模型持有的 `SessionStorage*`。对象须覆盖所有会话的生命周期。`slots()` 返回 1 表示共享池，返回并发上限表示每个槽位独占一段页号。执行器负责分配槽位，在打开、执行和释放时调用 `touch`。设备插件负责驻留状态，执行器在写页前通过 `available` 检查，缺页行直接返回 `wait_for` 回执，其余行按原顺序执行。回执中的 `cache_debt_target_mib` 是恢复该行后允许剩余的实例欠额。未传入该接口时继续使用公共页池。

需要跨实例出借空闲额度时，非固定计划可让 `Model::resident_pool()` 返回模型自己持有的 `muxrt::ResidentPool*`，直到模型卸载前始终有效。驱动在安全点串行处理宿主的 `revoke_pool` 和 `grow_cache`，将实际回收量或完整授予量连同 `report()` 的绝对用量返回。启用后以这个报告为准。未接入的模型仍可用 `resident_pool_bytes()` 只报告用量。固定计划拒绝上述两条调整命令。

[CUDA 可调池](../src/plugins/devices/cuda/native/include/muxrt/cuda_resident_pool.hpp)实现 `ProgramMemory`。构造时传入物理内存域、初始额度和可选增长上限，后两项单位为 MiB。初始额度应包含在计划的常驻预算内，另计上下文、驱动开销和其他分配。大小以申请的字节数统计，`take` 和 `release` 使用同步设备分配与释放，适合在安全点增减大块缓冲区。只可借出未分配的整 MiB，借出不改变现有指针。若继续执行需要恢复额度，会话在安全点返回 `cache_wait`，由调度器重新准入。[可执行样例](../tests/fixtures/native_pool/worker.cpp)演示会话保持数据、等待额度和恢复后的分配。

设备访问结束后，模型可把不含有效状态的整 MiB 临时块交给 `CudaResidentPool::recycle`。调用后原指针不再归模型使用。池优先复用同尺寸块，缺少空间时可释放闲置块。未调用 `recycle` 的活跃分配始终由调用者持有。`used_bytes()` 和池报告的 `allocated` 都计入尚未释放的闲置块。

可回收的物理存储由 `ResidentPool::reclaimable_mib()` 单独上报。调度器通过 `trim_memory` 指定域和目标 MiB，CUDA 池按完整块归还，可能超过目标。驱动在释放成功后同步报告 `released_mib`、`cache_released_mib`、剩余可回收量及绝对池用量。池报告内可选的 `cache_reclaimable_mib` 指明总可回收量中属于缓存的部分，宿主按该域已分配字节数限制此值。调度器在为该实例恢复额度时从候选量中扣除这部分，其他实例仍能申请回收。未声明此字段的包保留原有行为。保护页额度的命令不会释放该池。归还后额度同步减少，再次使用前由调度器授额。上述操作不保存块内容，含有效数据的页须继续持有。

批量回调返回 `muxrt::BatchRows`。成功行填写 JSON 进度，失败行填写 `std::string` 错误原因。模型可将有效行压紧后一次提交设备，并将结果映射回原位置。回调抛异常或返回数量错误时，本次参与的请求都收到错误，其他会话可继续运行。宽度为一时仍调用普通前向或 `Session::step()`。示例的 `project-window` 接受多次读数，在相邻读数之间允许其他请求加入或离开同一批。[GPU 批宽与连续合批实测](../replays/evidence/small-gpu/native-batching.json)

在仓库根目录执行下列命令可生成示例包。假设本机有带 cuBLAS 开发库的 CUDA Toolkit，`CUDA_HOME` 指向其安装目录，并且编译器可找到 nlohmann/json 头文件。

> Historical example retired. See revision 795d1c3a for the original procedure.

示例保留两个输入列，将四位权重解包成 FP32 矩阵，调用 cuBLAS 计算，预期输出为 `[-4,10]`。同一程序也提供 `project-series`，可以在等待下次采样时将设备交给其他请求。[模型代码](../src/products/muxrt/examples/native_projection/model.cpp) · [GPU 回放](../replays/evidence/small-gpu/native-model-package.json) · [NPU 原生单图包](../replays/evidence/intel-npu/packaged-native-worker.json)

### 执行计划与会话能力

同一设备提供多种实现时，把 `targets[设备插件 ID]` 写成列表。每项是一份完整的设备目标，加上在该列表中唯一的 `profile` 名称。例如单图和双图目标分别声明 `input_equals` 为 `{"/tensors/Input3/shape":[1,1,28,28]}` 和 `{"/tensors/Input3/shape":[2,1,28,28]}`。目标中的可选 `files` 从顶层清单选取其权重、代码依赖或编译图，声明文件始终随计划安装。省略时安装整包。生成目录时用整包所有文件计算共同版本，运行时只取所选计划的文件。已有的单目标字典写法继续生成原来的计划 ID。共享服务的 `{"models":true}` 或 Rust 客户端 `Client::models()` 可在启动实例前查询 `plans`，其中按计划 ID 列出模型、版本、具名计划、任务、计算设备及输入条件。

会话私有状态会随输入或步数增长时，在目标的 `lazy_session_domains` 列出相应的 `session_mib` 内存域，例如 `["$device","cpu:0"]`。从开始到释放，每个会话都保有该域的完整逻辑额度。模型可在每次安全点用 `telemetry.session_allocated_bytes` 返回这个会话已实际持有的私有存储字节数，键为解析后的物理域 ID。只报告可以确认的下界，重复的张量视图只计一次。共享页、前缀快照和权重分别由它们的持有者记账。批量执行按行报告，恢复完成时设备工作进程也可以在恢复报告中填同一字段。报告缺失或超过声明额度时，该域按零已确认字节计算。

共享服务在新的物理余量样本覆盖该会话的稳定分配后，才抵扣这部分已经被样本反映的存储。剩余额度从可用量中扣除，按物理域向上取整到 MiB；逻辑账本另外约束总额。查询 `resources` 时，会话行的 `reserved_mib` 是额度，`session_allocated_bytes` 是最近报告，`sampled_session_bytes` 是目前可以抵扣的部分。原先在打开时一次分配的域可保留原声明。[流式 ASR 与 embedding 的准入对照](../replays/evidence/small-gpu/private-session-pressure.json)

对于 Qwen 文本插件生成的单 CUDA 分页计划，会话预算从实际层结构计算。私有递归状态、可能由卷积尾部保留的输入窗口和决策头需跨步保存的隐向量计入会话；共享 KV 页由实例的页池承担。修改剪枝结构、上下文或块长后重新生成目录即可得到相应预算。离线 SDK 和共享服务继续读取计划内的额度。[满上下文实测](../replays/evidence/small-gpu/paged-session-bounds.json)

Qwen 和 Kev 按底层存储区分三类状态。连续 KV、递归状态和决策头保留的张量，在只被一个会话持有时计入该会话。页数据及页内量化比例因子计入物理页池；Radix 索引另外保留的递归张量计入实例的前缀预算。实例的 `resident_pool_bytes` 按域合计两种预算与实际分配。移除索引后，如果两个会话仍共同持有一块存储，实例用 `shared_session_bytes` 上报它的绝对字节数，每块计一次。该字段用于观察；授额时仍分别保护每个活动会话的预留。只剩一个持有者后，工作进程在该会话下一个安全点报告独占字节。

会话迁移成功时，直连 SDK 和调度服务都返回目标的 `destination` 与源的 `source_release`。文本插件在目标的 `placement` 中分别报告 `private_destination_bytes` 和 `pooled_destination_bytes`。分配私有张量前校验会话额度，恢复完整 KV 页时使用目标已经获准的池容量。[真机回放](../replays/evidence/small-gpu/text-storage-owners.json) · [迁移回执](../replays/evidence/small-gpu/text-storage-transfer.json)


使用按需分配的常驻池时，包可在模型对象或单次前向函数上提供 `resident_pool_bytes()`。它按物理内存域返回绝对字节数，例如 `{"cpu:0":{"quota":8388608,"allocated":1048576}}`。`quota` 是已计入该实例常驻预算的总池额度，`allocated` 是池实际持有的底层存储，包含仍占内存的空闲块。多个池按域合计，共享引用的底层存储只计一次。普通固定内存模型可省略这个方法。设备插件也可在装载和步骤遥测中提供相同字段。池容量的增加需经过资源准入。


新请求在自己的会话缓冲区上调用 `restore_into(scope, keys, buffers, limit=最大可恢复步数)`。变长状态可用 `factory(position, byte_lengths)` 提供目标缓冲区。返回值区分 `matched_units`、`restored_units`、快照物理驻留字节和实际复制字节。模型从完整恢复位置继续派发。池提供现有协议的 `resident_pool_bytes`、`resident_demand`、`revoke_pool`、`grow_cache` 和 `trim_memory`；拥有多个池的插件须按物理域汇总回报，并将额度操作分派给对应池。共享域由可信调用方确定。

离线 SDK 示例可以用 `stream_input CATALOG PLAN --reuse` 在一次装载后按顺序读入多条请求 JSONL。增量请求的分块仍紧随该请求；开启 `trace` 可观察每一步的前缀命中和预算。[NPU 模型包与服务、SDK 真机回放](acceptance.md#npu-模型包跨请求恢复多块递归状态)

可出借的池在同一条域记录中增加 `revocable_mib`，填写模型允许收回的整 MiB 数。调度器同时按 `floor((quota − allocated) / 1048576)` 限制这个值。出现竞争时，在实例安全点调用 `revoke_pool(domain, mib) -> int`。模型原子降低上限并返回实际撤回量，已分配的缓存、权重、图和活动会话继续保留。执行器随回执提供更新后的绝对额度及底层字节数，调度器据此减少常驻承诺；设备观测余量沿用采样器读数。部分确认可以继续处理剩余缺额，拒绝或不一致的回执保留原账，随后沿用既有回收与卸载路径。

计划可选填写 `state_spec` 按层声明状态形态：`groups` 中每组写 `kind`（`paged_kv`、`recurrent` 或 `sliding`）、`layers`、`dtype`、`format`，分页 KV 加 `page_tokens` 与 `bytes_per_token`，滑窗加 `window` 与 `bytes_per_token`，递归快照写 `bytes_per_seq`，可选 `domain`。加载前校验声明；平台用 `runtime.state_spec.state_mib(plan, tokens, seqs)` 换算各域 MiB，规格摘要并入会话快照的 `snapshot_group`，不同状态格式的快照互不导入。未声明的计划沿用自报的 `session_mib` 与 `cache_growth_mib`，快照分组不变。类型定义见 `contracts::StateSpec`。


缓存命中并绑定程序后，worker 必须在加载回执中确认选定的程序清单。宿主在预热前核对格式、构建器及版本、设备指纹、源图和状态摘要、分桶与文件列表。缺失或不匹配时本次启动失败。通用回退路径无需返回缓存程序清单。

原生步进程序的加载回执在 `program.memory` 中报告 `grant_bytes` 和 `high_water_bytes`。宿主按物理域核对额度，扣除 `outside_pool_mib`，并检查 `fixed_ready` 返回的可选 `pool_limit_bytes`。固定池计划使用池所在域，无池且仅有一个正额度域时自动推断。其他无池计划必须在 `program.memory.domain` 指明实际使用的物理域。跨域相加、与固定池冲突或超额的回执均拒绝加载。

多步模型需要取回额度时，在安全点报告 `telemetry.cache_wait_domain` 和 `cache_debt_target_mib`。后者表示本次增长后距池上限还差多少 MiB，填 0 表示需要恢复到上限。设备目标可用 `cache_growth_mib` 指明冷启动时尚未获授的额度；后续撤额也会增加该差额。共享调度器同时预留增长额度和等待会话下一步的工作区。实例在同一个派发轮次内先执行 `grow_cache(domain, mib)`，随即推进该会话一次，到达安全点后才能出借闲置额度。`last_cache_grant.grant_and_step_ms` 记录这两项操作的总耗时，工作进程日志单独记录授额耗时。独立 SDK 对应 `Executor::revoke_pool` 和 `Executor::grant_cache`。单 GPU 的 Qwen 分页插件采用这套协议。包只提供存储统计时，原有执行流程照常使用。[仓库外模型包续算回放](../replays/evidence/package-pool-lending.json) · [SDK 示例](../src/products/muxrt/examples/cache_budget.rs)

如果扩容只影响后续状态的复用效率，插件可随一次正常步进返回 `telemetry.optional_cache_growth`，例如 `{"domain":"cpu:0","debt_target_mib":0}`。调度器先为下一步检查工作区，再检查该域能否同时容纳整笔增量。可以满足时一次派发包含还款和步进，余量不足时照常推进。插件可在后续安全点根据当时的需求重新报告。相同协议可用于模型包自定义的状态池。


`resources` 的 resident 所有者行展示上述两个数和 `sampled_allocated`。后者表示已由后续设备采样覆盖、可从预留额度中抵扣的底层字节数。调度器从观测余量扣除 `ceil((quota − sampled_allocated) / 1048576)` MiB。普通池在采样与工作重叠时暂按整个池额度扣减。设备报告的是整卡余量，包保留自己的张量和算子实现。[两种模型竞争同一显存域的回放](../replays/evidence/small-gpu/pool-commitments.json)

包可在各物理域的 `resident_pool_bytes` 回执中附带可选的 `allocation_generation`（无符号 64 位整数）。同一实例、同一域连续报告相同代号，表示两次回执之间该域所报存储一直由池持有。池可能释放、替换或重新分配其中任何存储时，应在操作前换用该实例内尚未使用的代号，即使操作后字节数相同。一个域由多个池组成时，这个约定覆盖它们合计的物理存储。

当一次成功的设备采样在首次确认该代号后开始并与执行重叠，调度器先保留承诺。待模型的安全点回执确认代号及占用字节数连续一致，便可用该样本更新 `sampled_allocated`。代号改变、计数不符或读数失败时，需要重新确认。CUDA 的可重建权重缓存已提供这个字段，普通查表和流式重建临时张量沿用同一个代号，回收或补回常驻权重会换用新代号。动态 KV 池可以继续使用原来的配额与字节回执。

同一版本可以在不同设备上提供不同的任务和输入形状。设备目标的 `tasks` 可以取包级任务列表的非空子集，省略时继承全部任务。例如图像模型在 GPU 上提供分类和特征提取，编译到 NPU 的图只提供分类。

`input_equals` 是设备计划对**初始请求**的约束。例如 `{"/tensors/Input3/shape": [1, 1, 28, 28]}` 要求该字段存在且值相等。键是相对 `request.input` 的 JSON Pointer，多个条件要同时满足，显式 `null` 区别于字段缺失。Intel NPU 插件根据原生图清单生成各输入端口的形状条件，加载时继续核对驱动报告的真实端口，执行时检查元素个数。其他模型可选自己的字段。共享服务先筛选任务、输入、版本和设备，再比较可用预算和执行成本。独立 SDK 对显式加载的计划在 `start` 时检查。已开始的会话向另一计划迁移时，SDK 核对目标任务及原始输入已经匹配的条件，只保留同模型、同版本目录中声明且命中的值。另一个目录新增的条件需要重新发起请求以供核对。[指针语法](https://www.rfc-editor.org/rfc/rfc6901) · [双设备回放](../replays/evidence/intel-npu/input-routing.json)

计划可在 `input_optional` 中列出 `input_equals` 里允许省略的路径。省略时沿用模型自己的缺省行为，显式传入的值仍须严格匹配，JSON `null` 也作为显式值处理。目录查询、请求准入、选择同形状的不同设备计划和 SDK 的会话迁移使用这套规则。NPU 单图插件用它兼容省略类型的 FP32 请求；由包内代码调用的图仍可自行定义面向应用的输入。[整数端口与同形状路由回放](../replays/evidence/intel-npu/integer-ports.json)

计划也可以用 `input_max_items` 声明各任务初始输入中数组的长度上限。例如 `{"apply":{"":2}}` 接受根输入为至多两个元素的数组，`{"next-token":{"/input_ids":64}}` 约束对象中的一个数组。路径按 JSON Pointer 解释，任务的各项约束须同时满足。缺失或非数组无法匹配，上限 0 接受空数组。省略该任务时沿用其已有条件。共享服务在装载前筛选计划，直连 SDK 在打开会话和选择迁移目标时使用同一条件。

同一字段也接受精确长度集合。配置 `{"forward":{"/token_ids":{"only":[4,8]}}}` 只匹配长度 4 和 8。另一份目标使用 `{"except":[4,8]}` 即可覆盖其余数组长度。对象只能包含一个键，取值必须是严格递增、非空的非负整数列表。两种写法都要求该字段存在且为数组。长度以打开请求时的输入为准，后续追加不重新选择计划。整数上限的 JSON 格式不变。Rust 直接构建 Plan 时，原先的整数上限改用 `contracts::ArrayLimit::Max(n)`。旧宿主无法解析集合约束，应使用同版本宿主和部署工具。

Qwen 的预分词任务由模型插件生成长度上限。每个放置了分页层的内存域先用该域页池上限除以一组物理页的实际字节数，取整后乘以页宽。各域结果再与上下文长度取最小值。量化比例因子计入页大小，初始已授额度可以为零。该值衡量一条提示独占完整页池时的容量。并发会话、生成阶段和临时分配仍须逐步准入。聊天消息经模型自己的模板分词后由模型插件检查长度。

包的每个设备目标可用正整数 `max_sessions` 限制共享调度器在该计划上同时绑定的会话数。新请求、首次合批与迁入目标共用这一上限。等待输入的会话继续占用名额，取消或完成后释放。省略该字段时，计划按各物理域额度准入。独立 SDK 由宿主管理并发。对支持多行步进合批的计划，交互策略还会比较当前就绪会话数与包声明的批宽。相同任务和优先级的就绪会话在所有兼容计划上都够一批时，已有计算优先于再开普通会话；等不到可派发工作时仍尝试新请求。显式时限请求沿用正常优先级，正在等追加输入的会话不参与就绪计数。

包的每个设备目标可以按任务选择两种合批方式。省略配置时，调度器逐个调用原来的入口。

| 设备目标字段 | 模型侧约定 | 调度语义 |
|---|---|---|
| `batch`，例如 `{"score":4}` | 模型对象或单次前向函数提供 `predict_batch(task, inputs)`，按输入顺序返回每项 `{"ok": 输出}` 或 `{"error": 原因}` | 新请求一次完成，同任务可在第一次派发时合批。包负责兼容输入形状及逐项校验 |
| `step_batch`，例如 `{"sample-latent":4}` | `step` 在安全点返回下一步的 `batch_key`，`step_batch(states)` 按顺序返回每个会话的 `{"ok": 进度}` 或 `{"error": 原因}` | 已启动的会话在同计划、任务、优先级和兼容键下合批。插件可以用键区分时间步、形状和算子路径 |

`batch_work_mib` 按批宽 1、2、3……列出整批在各物理域的工作区上界。没有列出的宽度采用 `work_mib`。`phase_work_mib` 可为指定阶段声明更小的单行工作区，执行器用 `next_phase` 告知调度器。首次派发默认采用单行上界。扩批时会按候选批宽重新检查各个内存域。

如果包作者掌握初始输入规模与峰值工作区的关系，可在设备目标中按任务声明 `input_workspace`。下面的 `apply` 按输入里 `rows` 数组的长度选择单请求工作区。每档覆盖从创建会话到第一次前向返回的峰值，包含这期间同时存活的临时分配。

```json
{
  "input_workspace": {
    "apply": {
      "array": "/rows",
      "tiers": [
        {"max_items": 4, "work_mib": {"$device": 4}},
        {"max_items": 8, "work_mib": {"$device": 8}}
      ]
    }
  }
}
```

`array` 是相对于任务输入的 JSON Pointer，空字符串表示输入本身。引擎选择首个能容纳该数组的档位。阈值须递增，各档须覆盖单行预算的全部物理域，且每域数值在该域单行上界内。缺少数组、类型不符或超过最大档位时使用计划的完整单行工作区。冷启动按域取装载峰值与首步峰值中的较大值，省略装载预算时保留完整单行峰值。整机仍先核对该计划的常驻、单会话和完整单行预算可在设备上独立运行。分档用于多个实例共享现有额度。服务的 `models` 查询公布已解析的物理域和档位；直连 SDK 的宿主可用 `Plan::opening_workspace` 查询首步预算。[GPU 与 NPU 资源竞争回放](acceptance.md#按初始输入规模为首步授额)


多步模型可选择支持**会话换出和恢复**。包作者在 `load_model` 返回的对象上提供以下接口。

| 接口 | 包作者的责任 |
|---|---|
| `checkpoint_format` | 为状态的字节布局指定版本，例如 `ddim-xy-f32-v1`。执行器把它与协议版本、模型名、代码和权重的内容摘要共同作为兼容组 |
| `checkpoint_size(state) -> int` | 在搬运前返回模型状态序列化后的精确字节数。暂存额度还需覆盖执行器保存的会话元数据 |
| `checkpoint_payload_bound(state) -> int 或 None`（可选） | 在当前安全点给出包内载荷的字节上界，适合可低成本计算的状态。执行器加上请求标识、输入序号、边界等元数据的实际长度，以 `checkpoint_staging_bytes` 上报完整目录上界 |
| `write_checkpoint(state, stream)` | 从已提交的安全点向二进制流写入恰好上述数量的字节，保留源状态可继续执行。随机采样器需要保存续算所用的随机数状态 |
| `read_checkpoint(task, stream) -> state` | 在目标计划的设备上重建可交给 `step` 的独立会话。扩散包可以恢复 latent 和时间步，音频包可以恢复特征窗口 |

执行器保存任务、请求 ID、下一个输入序号和待输入边界，先核对文件总大小及版本身份，再调用模型的读取函数。调度器选择何时迁移，监管进程持有换出文件和对应的主存额度，目标确认恢复后释放源副本。暂存字节数度量序列化产物；模型编解码所需的临时张量和设备工作区仍需计入目标计划的预算。没有提供这组接口的模型仍能运行和按步让路，其活动会话保留在原实例。[去噪会话回放](../replays/evidence/small-gpu/package-checkpoints.json)


同一模型的不同剪枝结构或打包格式可保留同一逻辑模型名，包内代码负责权重校验、实际计算以及格式需要的转换。内容版本覆盖入口和全部声明文件；文件不变时搬动目录可生成相同计划 ID，更换代码或权重则产生新 ID。请求携带 `model` 和 `revision` 可固定制品版本，同时允许调度器在该版本的设备计划中选择；`plan` 则固定具体部署计划。模型目录接口 `GET /muxrt/v1/models` 的 `revisions` 字段列出有版本记录的模型及可选版本。初次部署会读取文件计算摘要，并在首次装载时校验和安装，各请求复用已安装的版本。


### 离线 SDK 在输入边界保存与恢复

共享服务的请求可选填 `"stream_checkpoint_bytes": 4096`。每次模型返回输入边界时，服务先尝试保存，再发出含 `next_sequence` 和 `partial` 的回执。成功时另含 `"checkpoint": {"saved": true, "bytes": 279}`，其中 279 是示例的完整序列化目录字节数。给定上限分别约束目录和序列化后的部分输出，主存按二者实际字节数之和向上取整至 MiB 记账，可从资源查询的 `stream_checkpoint` 项核对。工作进程缺少编解码能力、额度不足或导出被拒时，回执含 `saved: false` 和 `reason`，调用方仍可按序提交下一块。


流式应用可在收到部分结果时调用 `Executor::save_input_boundary(id, next_sequence, &partial, staging_bytes)`，传入应用已提交的下一输入序号、该次部分结果和快照字节上限。首个输入边界的序号为 0。模型驱动核对两个值后导出状态，SDK 按完整目录实际大小检查上限，返回字节数，并在宿主主存中保存一份快照。每个会话只保留最新一份。新的执行进度成功返回后，旧快照失效。需要覆盖下一个输入边界时再次保存。

确认原模型子进程退出后，保留原 `Executor`，创建目标执行器，调用 `source.recover_input_boundary(id, &mut target, next_sequence, &partial)`。成功回执表明目标已经接管，应用可以从该序号追加尚未确认的输入。恢复核对模型版本、输入约束、快照协议、兼容组和输入边界。它只恢复模型进程内的推理状态。应用负责保留待确认的输入和输出位置，宿主进程退出会释放这份内存快照。


**工作进程命令超时。** 模型包可在各设备目标设置 `worker_timeout_ms`（正整数），目录生成器将它写入对应计划的 `options.worker_timeout_ms`。默认值为 300000 毫秒。每次命令从开始写入请求到收到一行完整回复共用一次计时，适用于模型装载、预热、推理和快照传输命令。超时后执行器结束并回收该工作进程，共享服务结算该实例的请求与资源，直连 SDK 调用方可重新装载实例。模型通过协议主动返回输入错误时，工作进程可以继续服务。业务请求的端到端时限另由调度器管理。[同一 NPU 队列上的故障回放](../replays/evidence/intel-npu/worker-timeout.json)

> Historical example retired. See revision 795d1c3a for the original procedure.


### 外部模型包的可选常驻对象

模型可以把能重新构建的表、投影图等对象借给同一物理内存域上的其他实例。对象名由模型包定义。服务保留同一常驻实例内按域、按对象的归还记录；新进程从自己的装载计划起步。

| 入口 | 包内实现和反馈 |
| --- | --- |
| `resident_demand()` | 可选。返回工作步的资源反馈，例如 `{"reclaimable_mib": {"cpu:0": 8}}`。需要重新使用对象时可返回 `{"optional_resident_object": {"domain": "cpu:0", "object": "buckets", "setup_ms": 3}}`。分步模型也可直接在进度的 `telemetry` 中填这些字段。 |
| `trim_memory(domain, mib, *, keep_page_quota)` | 在安全点实际释放后返回 `released_mib`，并用 `released_objects_mib` 给出可重新授予的子项，例如 `{"released_mib":8, "released_objects_mib":{"buckets":8}}`。分页归还的份额单列为 `page_released_mib`。各项共用本次确认释放量。 |
| `renew_resident(domain, object_id, mib)` | 检查对象和完整额度后接纳，成功可以返回 `None`。若要保留普通计算路径，可以保持原状态并返回 `False`。服务收到明确拒绝后撤回本次预留。 |
| `resident_pool_bytes()` | 按域报告包括所有可选对象在内的总额度和实际物理存储。没有池报告时，调度器把已授予且尚未确认归还的对象额度保守地视为未兑现承诺。 |


### Stage bindings

An ABI 1 target may declare `stage_composition` when its model runner exposes replaceable stages. Stage names and slot names belong to the package. A release with an indivisible graph can keep its existing target declaration.

```json
{
  "stage_composition": {
    "stages": {
      "decode": {
        "verify": {
          "requires": {
            "name": "verify-proposals",
            "version": 1,
            "attributes": {"dtype": "bf16", "kv": "paged-v2", "semantics": "greedy"}
          },
          "provider": "packed-verifier"
        }
      }
    },
    "providers": {
      "packed-verifier": {
        "offers": {
          "name": "verify-proposals",
          "version": 1,
          "attributes": {"dtype": "bf16", "kv": "paged-v2", "semantics": "greedy"}
        },
        "devices": ["cuda"]
      }
    }
  }
}
```

A package can specialize a slot for the feature tags reported by a compute queue. For example, the following slot prefers a particular architecture, then a general GPU implementation, then its default provider.

```json
{
  "requires": {"name": "project", "version": 1, "attributes": {"dtype": "bf16"}},
  "provider": "portable",
  "variants": [
    {"features": ["cuda", "sm_120"], "provider": "wide"},
    {"features": ["cuda"], "provider": "standard"}
  ]
}
```

Declare each implementation in the same composition's `providers` table. The resolver chooses the first variant whose nonempty feature list is fully present on this queue. Feature names match exactly. Without a match it keeps the original slot, so a required slot with no default rejects the placement. A selected implementation still has to pass the slot contract, dependencies, device, memory backing and startup checks. A failed check rejects that placement without silently trying another provider.

The resolver removes `variants` and adds the selected tags to the concrete plan's device requirements. The worker receives ordinary `stage_bindings`. The choice lasts for the instance. A package must account for every selectable implementation within its declared memory bounds, or use separate resource profiles. This selects a provider at deployment time. Shape-specific kernel choice within the provider remains local to the worker.

A stage provider can declare the instance memory protocols it supports, for example `"memory_backings": ["cuda-async-pool"]`. The field is optional. An omitted list accepts all protocols, and an empty list makes the provider ineligible wherever it is selected.

| Protocol | What the worker can rely on |
| --- | --- |
| `cuda-async-pool` | The host configures the fixed CUDA allocator and sends `prepare_fixed_pool` for the instance's physical CUDA domain. |
| `worker-fixed` | The instance has a fixed grant and its worker confirms physical backing through `fixed_ready`. The NPU worker uses this protocol. |
| `unmanaged` | The host does not impose a fixed memory pool. The package checks any allocator-specific preconditions at activation. |

The release selects the stage implementations. The resolver checks their declarations against the effective deployment, including a fixed grant supplied by deployment defaults. It can choose another compatible release or profile before starting a worker. Pinning an incompatible combination returns the affected stage, provider and backing. Physical domains and their device provider determine the protocol, including for custom queue names.

The low-level Rust loaders `Instance::load` and `load_prepared` use the unmanaged protocol. `load_admitted` derives the protocol from the catalog and the plan. All three check the selected stage and its startup cases before invoking the worker. The profiling API checks the same constraints before consulting its cache or probing the device. A preinstalled release follows the same rules. [Instance loading](../src/platform/crates/host/src/worker.rs) · [Contract regressions](../src/products/muxrt/tests/sdk_plan_contract.rs)

A selected provider may declare `requires_slots` when it consumes a capability from another named slot in the same release. For example, an input preparation provider for independent encoder rows can require the row-turn contract on the encoder.

```json
{
  "offers": {"name": "embedding.row-inputs", "version": 1},
  "devices": ["cuda"],
  "requires_slots": {
    "encode": {
      "turn": {"name": "embedding.turn", "version": 1, "attributes": {"unit": "texts"}}
    }
  }
}
```

The deployment resolver checks that each referenced slot has a selected provider with the specified contract. An optional slot left unbound cannot satisfy the requirement. An unused provider imposes no constraints. The package can replace the implementation of a referenced slot with any compatible provider. These checks express which selections can coexist. The package still owns stage order and startup binding. Only the resolved provider IDs cross the worker load boundary. Existing ABI 1 packages can omit the field. Hosts reading a manifest that uses it need the resolver support introduced in `0a36ec0`.

```json
{"runner": ["installed_projection.storage"]}
```

For a source-backed installed adapter or declared helper, the built-in probe identifies both the source bytes and the code selected by the worker interpreter. Timestamp-valid bytecode can survive a same-size source update. Removing that bytecode can change the allocation made by the same deployment. A CUDA fixture that removed only the old bytecode measured a new 64 MiB allocation and reused it on the following launch. [Four activation receipts](../replays/evidence/stage-composition/plugin-boundaries/graph-prediction/installed-code-profile.json)

The service publishes its Unix socket after it has resolved the catalog, validated the stage contracts and initialized admission. A rejected catalog leaves the requested endpoint available for a corrected launch. To check whether an individual model can execute, inspect its instance state. A ready instance has passed its own load and warm-up checks under its resource grant.

The `models` response describes the selected executable plan on an available queue. Its workspace shape tiers remain visible when the scheduler folds their peak into a fixed grant. If the plan selects a result encoder, its `result_encoder` field names the callable before loading. After startup, `instances.load_report` confirms the encoder and stage bindings for that activation. The host reserves `result_encoder` and `stage_bindings` in the load report for these selections. An opaque package can publish its own diagnostics under other names.


A target can exercise additional shapes or input representations before publishing readiness. Set `plugin_warmup_cases` to a mapping from probe ID to an ordered, nonempty list of ordinary probe inputs. Each ID must have a base probe, either in `plugin_warmups` or in a stage provider's `warmup`. Only activated probes run. For each one, the host sends the base input followed by its extra inputs, using the existing `warmup_plugin` operation. The base receipt remains in `load_report.plugin_warmups`; the ordered extra receipts appear in `load_report.plugin_warmup_cases`. The host publishes these two fields from the probes it ran for this instance. It publishes the fixed-memory receipt after the device confirms backing. Package diagnostics can use their own fields in the load report. A failed case stops startup and identifies its plugin and one-based position. The logical plan and its profiling identity include the case list. A release that requires these extra checks needs a host that supports this field.

For example, a projection plugin that accepts a row count can exercise two additional batch sizes while a separate decoder keeps its own input format.

```json
{
  "plugin_warmups": {"projection": {"rows": 1}},
  "plugin_warmup_cases": {"projection": [{"rows": 4}, {"rows": 16}]}
}
```

#### Multi-sequence step shared objects

An ABI 1 program can export the C symbol
[`muxrt_step_batch_v1`](../src/platform/native/include/muxrt/step_batch_abi.h)
with default visibility. The CUDA worker queries its table after creation.
One program owns the weights and the grant. The worker leases independent
slot IDs to requests and keeps sampling, stop conditions and logits dumps
per request. A program without the symbol retains one sequence.

For a program offering three slots, the plan can include

```json
{"max_sessions":3,"step_batch":{"generate":3},"open_batch":["generate"]}
```

Declare `open_batch` only for tasks that accept any eligible opening group.
Size the fixed grant for the maximum live states and supported input widths.
Batch width cannot exceed the physical slot count. By default the same
limit applies to live sessions. Check
`program.sequence_slots` and `program.step_batch_abi` in the load receipt.
The latter is present only for the extension.

* Implement `process` for one to `slots` rows in one call. A row's position may
  change between calls. Index persistent state by `slot`. Initialize fresh
  state only on the first chunk (`prefill == 1`), including a one-token prompt. The row bucket bounds
  its token count, independently of the number of participants.
* Return the greedy token if requested and fill any provided host logits
  buffer. A greedy request dumping logits needs both. Finish host writes
  before returning. The worker advertises unfinished rows with the
  `decode` batch key and next phase.
* Set a row error for an isolated failure. Returning a nonzero status
  retires all participants in that call. Other live slots stay valid.
  The worker invokes `release` once on completion, cancellation, error or
  unload. Handle cancellation before first use. Order outstanding device
  work before reusing a slot.

For programs that support repeated appends, set `chunk` in the native
target to bound prompt work per row and scheduling turn. The CUDA worker
caps the value at the largest declared bucket and reports the effective
`program.prefill_chunk`. Without this option the entire prompt must fit
one bucket. An optional `context` bounds the number of positions appended,
including the prompt and up to `max_tokens - 1` decode inputs.

On an intermediate chunk both `need_greedy` and `logits` are zero. Append
the input without sampling. Subsequent prompt chunks continue the same state
with `prefill == 0`. The last chunk emits the first token. The original
single-sequence ABI works by calling `muxrt_step_process` repeatedly before
the first pick. Each chunk reports actual input work and the count of
emitted tokens separately. Chunked multi-slot programs offer the `mixed`
key for resumed prompt and decode rows. State stays resident between turns by
default.

See the [CUDA batch fixture](../tests/fixtures/step_program/batch.cu)
for a single launch across rows with per-slot device state.

#### Reclaiming step slots between turns

To allow more live requests than device slots, export the optional
[`muxrt_step_snapshot_v1`](../src/platform/native/include/muxrt/step_snapshot_abi.h)
alongside the batch API. Declare a host allowance per session large enough
for its largest image and other per-session host data. For example, a
three-slot program with small images may use

```json
{"max_sessions":4,"step_batch":{"generate":3},"open_batch":["generate"],
 "session_mib":{"cpu:0":1}}
```

The worker checks the image size against `session_mib["cpu:0"]` and rejects
excess sessions without the callbacks or budget. The load receipt reports
`max_sessions`, `sequence_slots` and, when enabled, `slot_snapshot_bytes`.
Only enable this mode when the additional admission capacity justifies
synchronous host transfers.

Programs with growing state may also export `muxrt_step_snapshot_size_v1`.
It must return the current image length from host metadata without a device
sync. The worker treats `slot_snapshot_bytes` as the admission maximum.
The save and restore callbacks receive the exact same image length, even
when the state later occupies another slot. Fixed-size programs omit the
query and keep their existing ABI.

The scheduler chooses each turn. The [worker slot manager](../src/platform/native/include/muxrt/step_residency.hpp)
protects all participants, uses empty slots first and then selects the
smallest unselected image. Ties favor the least recently used slot.
Zero or oversized lengths exclude a slot from eviction. If no valid
candidate remains the incoming call fails without retiring those slots.
Save must leave state intact on failure. After a successful save the worker
releases the physical slot. Restore must accept any empty slot.
The program owns the device representation and completes transfers before
returning. The worker owns the host image and retains sampling state.
Cancellation drops a saved image without restoring it. Images are local
to one live instance and do not survive unload.

The row acquiring a slot reports `slot_saved_bytes` and `slot_save_ms` for
the eviction it caused. A restored row reports `slot_restored_bytes` and
`slot_restore_ms`. Both can appear on the same turn. These are elapsed
host times including image allocation and slot release on save, and
image deallocation on restore. They exclude model execution.

#### Finishing a resident step before eviction

An oversubscribed worker reports `telemetry.state_slot` with the physical
`index`, slot `capacity` and live image `bytes`. A zero length clears
the ownership hint. Once decode is the only remaining phase the worker
also reports the upper bound `remaining_steps` until completion.

The interactive scheduler can let a single resident finish before a fresh
open when all physical slots are occupied. It requires one eligible route,
one remaining turn, no compatible resume peers and no pending scheduling
deadline. The ordinary grant checks still apply. The worker instance keeps
recent save and restore samples by exact image size. A separate width-one
stage estimate uses turns without transfers. Missing samples keep normal
ordering. A cold start never borrows measurements from another instance.

For a higher-priority arrival the wait already incurred plus the estimated
final turn must be less than the measured save time. For peers the avoided
cost includes restoration. The instance lifecycle reports
`last_slot_finish` when the scheduler selects this order. Round-robin
scheduling retains its ordinary order.

#### CUDA device profile for step shared objects

The worker inspects the active device once during load. The
[device profile](../src/plugins/devices/cuda/native/include/muxrt/cuda_device_profile.h)
contains the process-local CUDA ordinal, compute capability, SM count,
warp size, maximum threads and 32-bit registers per SM, shared bytes per SM,
L2 and global memory sizes in bytes, memory bus width in bits and CUDA
driver and runtime API versions. Use these values for kernel selection.
Use the ABI 1 memory grant for allocations. The global memory size includes
capacity outside the grant. The ordinal is local to this worker and cannot
identify a cached binary across processes.

A `muxrt.step.cuda-so` library may export
[`muxrt_step_create_cuda_v1`](../src/plugins/devices/cuda/native/include/muxrt/cuda_step_device.h)
with C linkage and default visibility alongside the required ABI 1 symbols.
The worker calls this constructor in place of `muxrt_step_create` when
present, before binding optional workspace or querying batch capacity.
The device pointer remains valid until destruction returns. On failure
release partial state, write the error and return null. The worker stops
loading without retrying the legacy constructor. Older workers can still
call `muxrt_step_create`, so keep any mandatory compatibility checks there too.

Every successful load reports the measured fields under `program.cuda_device`.
Only a successful device-aware constructor adds `program.cuda_device_abi = 1`.
The optional constructor and the device record require only C headers.

Native workers can include `<muxrt/cuda_device_profile.hpp>` and call
`muxrt::cuda::inspect_device(profile)` after selecting their CUDA device.
The dense worker stores one record per decoder and reports it under
`load_report.cuda_device`. Pass the same record to
`Bf16PanelPlan::prepare(profile, output_elements)`,
`Bf16SwiGLU::prepare(channels, &profile)` and
`AttentionPlan::prepare<Dim>(heads, kv_heads, page_width, &profile)`.
Use it only on the device that produced it. Each kernel still queries
its own register count and occupancy at setup. Device properties alone
cannot determine the occupancy of a compiled kernel.

#### CUDA workspace for step shared objects

A `muxrt.step.cuda-so` program can export the optional
[`muxrt_step_bind_cuda_workspace_v1`](../src/plugins/devices/cuda/native/include/muxrt/cuda_step_workspace.h)
C symbol with default visibility. The worker calls it once after creation.
Store the supplied table in the step instance. It remains valid until
`muxrt_step_destroy` returns. Return zero to accept or write an error
and return nonzero to reject loading. Rejection destroys the step.
The load receipt includes `program.cuda_workspace_abi = 1` on success.
The original ABI 1 memory table and programs without the symbol are unchanged.
A program supporting older workers should handle an unbound table at execution.

In C++, include `<muxrt/cuda_step_workspace.hpp>` and construct
`muxrt::cuda::StepWorkspace pool(*step->table)` before calling
`try_run_pooled` or `try_product_pooled`. The adapter keeps callback exceptions
inside the shared object and rethrows them after the worker schedules release.
Catch them before returning to the worker. The C interface returns 1 for
allocation refusal, 0 for submission and -1 for a fatal error. Only refusal
allows a smaller retry.

Use the explicit stream that runs the operation. The callback runs synchronously
on the host and queues device work. Never retain the pointer, pass it to
`give`, or capture it in a graph. Reserve persistent graph addresses via
`take`. The [worker fixture](../tests/fixtures/step_program/workspace.hpp)
demonstrates both lifetimes in a single step.

#### Native CUDA kernel dispatch

After a stage provider is bound, its worker may use
[KernelTuning](../src/plugins/devices/cuda/native/include/muxrt/kernel_pair_tuning.cuh)
to choose among equivalent implementations on each call. The worker owns one
table per device and stable set of kernels. Sites identify independent
operations. The provider maps shapes to buckets and keeps implementation
IDs stable. Separate tables or sites should cover incompatible types,
layouts and numerical policies.

```cpp
#include <muxrt/kernel_pair_tuning.cuh>

using Dispatch = muxrt::cuda::KernelTuning<16, 1, 3>;
Dispatch dispatch;  // member of one worker
// Begin one turn before submitting its operations.
dispatch.begin();
// Repeat this part for each execution of the operator.
Dispatch::Options options{{{0, reference_ok}, {tile_bytes, tile_ok},
                            {full_bytes, full_ok}}};
bool launched = dispatch.try_run(0, bucket, options, available_bytes,
    [&](unsigned implementation) { enqueue(implementation, stream); }, stream);
if (!launched) handle_no_eligible_kernel();
// At the worker's existing completion barrier, after the stream is done
dispatch.finish();
```

For eager execution with a worker's prepared `muxrt::CudaFixedPool`,
replace the launch above with

```cpp
bool launched = dispatch.try_run_pooled(0, bucket, options, ceiling_bytes,
    pool, stream, [&](unsigned implementation, void* scratch) {
        enqueue(implementation, scratch, stream);
    });
```

The ceiling limits this operation within the worker grant. A comparison
reserves enough for all eligible implementations. A cached decision needs
only the winner's bytes. Allocation refusal retries with a smaller budget.
Exhaustion returns false without launching. A zero-byte implementation
receives null. A launch error propagates without retry.

Use the borrowed pointer only on the supplied stream during the callback.
The pool enqueues its release on return or exception. Keep the pool alive
through completion. During graph capture use persistent scratch and
`select` instead. The pool rejects temporary loans on a capturing stream.

The native BF16 projection accepts this same pool through
`Bf16PanelPlan::try_product_pooled<Lanes>(gemm, packed, pool, x, out, m, k, n, ceiling_bytes)`.
Build with `--default-stream per-thread` so restoration, cuBLAS and the loan
share one stream. The first call for a shape needs full scratch for a
bitwise comparison. If that allocation fails, the operation returns false
without claiming a shape slot. After a match, a smaller panel can be used.
The caller still owns packed weights, activations and output storage.

To run the [BF16 pool check](../replays/benchmarks/native_stock/bf16_pool.cu)
with CUDA 13, point `MUXRT_JSON_INCLUDE` at the directory containing
`nlohmann/json.hpp` and make cuBLAS available to the loader.

```sh
nvcc -std=c++17 -O3 --default-stream per-thread -arch=native \
  -Isrc/plugins/devices/cuda/native/include -Isrc/platform/native/include \
  -I"$MUXRT_JSON_INCLUDE" -I"$MUXRT_CUBLAS_ROOT/include" \
  replays/benchmarks/native_stock/bf16_pool.cu -ldl -o /tmp/muxrt-bf16-pool
/tmp/muxrt-bf16-pool "cuda:$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
```

Add `-DMUXRT_SHORT_BF16 -I"$MUXRT_CUTLASS_ROOT/include"` to include CUTLASS.
Exit code 77 indicates an incompatible L2 size for this fixture.

The caller supplies the actual scratch allowance and verifies correctness
before enabling each candidate for an exact shape. Byte requirements cover
scratch already owned by the worker. Dispatch does not allocate that scratch.
Every call filters the candidate set, including cached choices. If no option
fits, the callback is never invoked. A single option runs without timing.
Otherwise calibration alternates launches on the supplied stream. The table
publishes a median for each candidate only after three complete rounds on
the same site, bucket and eligible set. A shorter turn cannot replace earlier
measurements. The first reused bucket at each site is due for refresh after
64 completed uses.

For a site that runs once per step, call `finish_incremental()` after the
usual stream completion barrier on each step. Use it only for comparable
work across steps. Each site samples one bucket per turn. At the barrier
the dispatcher reads elapsed event times into a bounded host table allocated
on the first partial comparison. Different buckets can alternate or sit idle
without losing their samples. All buckets reuse the same event slots per site.
A bucket resumes only when the ordered eligible IDs match. A changed set
starts that bucket over. Abandoning a sampled turn invalidates its consumed
prefix. The default `finish()` discards all unfinished comparisons.
Only complete medians are published to read-only selection or persisted.

For graph capture use `dispatch.select(site, bucket, options, available_bytes)`.
This read-only lookup returns the fastest eligible measured implementation,
the first eligible one when none has a measurement, or an empty optional.
Capture the returned implementation directly. Recheck its eligibility and
buffer addresses before replay. A changed decision requires a compatible
graph or an ordinary launch. Timing events belong outside capture.

The [BF16 projection plan](../src/plugins/devices/cuda/native/include/muxrt/bf16_panel.cuh)
accepts an optional final scratch byte count. Without it the caller promises
space for the full matrix. The first comparison still needs that space.
A validated shape can later execute with just one restored panel.
For eligible short products a CUTLASS worker can also validate a
smaller panel using the device SM count. The caller can query
`wave_rows(m, n, base_panel_rows, sms)` for this candidate's width.
Zero indicates that no such candidate exists. A positive width is
only an estimate of scratch demand before numerical validation.
Keep device geometry fixed for the lifetime of the plan. A false
return leaves the destination untouched and requires the caller to choose
a legal fallback.

#### Reusing CUDA kernel timings after worker restart

[KernelTimingFile](../src/plugins/devices/cuda/native/include/muxrt/kernel_timing_file.hpp)
stores completed comparisons on Linux. Declare it after the tuning table
so that the table survives publication. At worker setup, call
`file.attach(table, cache_root, identity)` before the first `table.begin()`.
The caller supplies a stable, nonempty identity covering device, driver,
runtime, binary, numerical policy, layout, shape mapping and candidate order.
Change the identity when any of those change. Keep secrets, inputs and
user paths out of the identity. The file stores the identity verbatim.
Use a private writable directory.

The adapter checks file size, checksum, full identity, table dimensions
and timing values before restoring any measurements. Only per-variant
medians, sampling order and refresh age survive a restart. Candidates must
still satisfy the current numerical and scratch requirements. Cache misses
and I/O failures leave inference available. On orderly destruction, changed
tables replace their files atomically. Concurrent writers may lose timing
updates. An interrupted comparison never replaces a published result.
No request performs file I/O for timing persistence.

#### BF16 matrix timing recovery

After preparing the cuBLAS handle and output arena, call
`attach_cache(root, provenance, gemm, sites)` on a
[direct projection plan](../src/plugins/devices/cuda/native/include/muxrt/bf16_short_plan.cuh)
or a [panel plan](../src/plugins/devices/cuda/native/include/muxrt/bf16_panel.cuh).
Supply a complete, ordered array of `ProjectionSite{m,k,lanes}` with
unique positive matrix dimensions and the packing lane count. Keep the
same cuBLAS handle for the plan's lifetime. The declared order fixes the
timing slots even if the first request visits the matrices in reverse order.
A call outside the declared geometry returns false for the caller's fallback.

Include the worker digest, device and layout in the provenance. The backend
adds the ordered site map, cuBLAS version, reduction and workspace policy.
Panel timing keys also distinguish L2 size and short versus long row ranges.
Missing cuBLAS version information disables file reuse. Exact-shape numerical
qualification remains local to the new instance. A cached cuBLAS winner
can skip the direct tile probe until its next refresh only if all currently
eligible tiles have measurements. Panel comparisons
still require a full-size scratch grant for the initial reference check.

With `MUXRT_CACHE` configured, the dense CUDA worker reports restored tables
in `load_report.kernel_timings_restored`. The fields `direct`, `panel_short`,
`panel_long` and `swiglu` appear for the corresponding configured paths.
A restored table can contain unmeasured row ranges.

#### Routed BF16 SwiGLU experts

The [CUDA expert operator](../src/plugins/devices/cuda/native/include/muxrt/bf16_experts.cuh)
takes a package-defined routing decision. Supply contiguous device arrays of
int32 expert indices and finite FP32 coefficients of shape `[tokens, slots]`.
Use negative indices for padding. Check routing bounds in the package since
out-of-range indices silently contribute zero. Shared experts with the same
width can use an extra slot of weight one. The expert operator consumes these arrays without further normalization.

Packages can also use the optional [BF16 router](../src/plugins/devices/cuda/native/include/muxrt/bf16_router.cuh)
to fill both arrays on the same stream. Pass a 16-byte aligned BF16 projection
matrix [E-shared,H] and the input rows to `bf16_route`. It ranks up to 256
routed experts and selects `slots-shared` distinct entries, breaking ties by
lower index. Softmax ranks logits. Sigmoid and square-root softplus optionally
add a finite FP32 correction vector to ranking scores only. Set `normalize`
to divide selected scores by their sum plus 1e-20 before applying `scale`.
Otherwise softmax uses all routed experts for its denominator and the other
modes use raw scores. Shared rows follow the routed rows with unit coefficients.

Call `RouterPlan::prepare` once per worker device before capture and pass
the plan to `bf16_route`. When 1024 threads fit, there are at least 32 routed
experts and the token count fits one row per SM, the plan uses 32 warps per
row. The fallback uses eight. The router needs no global scratch beyond the
two route arrays. Keep both live through expert execution.

Pass input and output rows of width H, two weights [E,M,H] and one [E,H,M]
in contiguous BF16 with 16-byte alignment. Both H and M must be multiples
of eight. A positive limit clamps both rounded projections symmetrically
before SwiGLU. The down projection rounds to BF16 before FP32 weighted
reduction in slot order. Reserve `ExpertShape::scratch_bytes()` from the step
workspace before capture (zero means unsupported). All buffers retain fixed
addresses through completion on the supplied stream. Routing data may change
on every replay.

For up to eight tokens and 64 total routes, the direct projections
interleave output tiles across routes when H/8 and M/8 both fit the CUDA
grid Y limit of 65535. Adjacent blocks can then reuse cached weights for
repeated experts. A single slot applies its coefficient in the down projection
after BF16 rounding. Neither optimization changes the workspace contract.

To extend interleaving to larger direct projections, pass
`ExpertPlan{device.l2_bytes}` as the plan argument of `bf16_experts` after
binding the worker device. Keep the same grid Y limit. Let R be the number
of routes and D the smaller of R and the expert count. For each stripe of
eight columns the plan estimates (16D + R)H BF16 elements for gate/up and
(8D + R)M for down, including input vectors. Both estimates must fit half
the reported L2 cache. This is a heuristic without a cache allocation or a
residency guarantee. An omitted or zero cache size keeps the small-batch
rule. Graph replay can change expert IDs without querying the device again.

The grouped path takes precedence when the workspace allows it.
With at least 16 tokens, at most 256 experts, both widths divisible by 64
and R = tokens × slots between 4E and 4096 inclusive, the preferred grant
includes a device tile table. It adds `4 + 2R + 8 * (ceil(R / 8) + E)` bytes.
Each replay stores one 16-bit route index per slot and an eight-byte
descriptor per group with the first index, expert and live count.
Invalid IDs share an extra bucket and produce zeros. The maximum number
of groups is ceil(R / group size) + E, including that bucket.

Groups begin at each expert's own boundary. When R ≥ 8E and the three
BF16 stacks (6EHM bytes) exceed the reported nonzero L2 size, a warp
reads each weight fragment once for up to 32 rows (four tensor core
tiles). Otherwise groups cover up to eight rows. The grant covers both
sizes. Routing and live counts may change on replay without recapture.
The same rule applies to optional lossless reads. The weight footprint
estimate uses the original slot sizes in both cases. Both projections scatter back to the original slots so reduction
order stays fixed. The matrix product uses a different FP32 accumulation
order and may differ slightly after rounding. Reserve only
`scratch_bytes(false)` to use the direct projections under memory pressure.
That minimum is `2 * R * (H + M)` bytes. Any smaller grant is rejected.

Run the independent reference test from the repository root with CUDA and
command for a first-layer safetensors fixture. Only the test uses PyTorch.
Set `MUXRT_PROFILE_EXPERTS=1` for CUDA event timings of the default router,
prepared router, direct experts, dispatched experts and combined graph.
The three dispatch cases also time the default and device-bound plans in
both orders and require identical BF16 output. Each value is the median of
seven 100-replay batches divided by 100 after ten warmup replays.

> Historical example retired. See revision 795d1c3a for the original procedure.

#### Optional FlashInfer BF16 SwiGLU

The [CUDA backend](../src/plugins/devices/cuda/native/include/muxrt/bf16_swiglu.cuh)
provides a packed native implementation and an optional FlashInfer
`act_and_mul_kernel` candidate. Both apply the same FP32 SiLU function and
multiply by the up projection before rounding to BF16. Use separate,
16-byte aligned buffers with shapes `[rows, 2, channels]` and
`[rows, channels]`. The channel count must be a positive multiple of 512.
Neither implementation needs a scratch allocation.

For the dense CUDA extension set `MUXRT_FLASHINFER_INCLUDE` to the directory
containing `flashinfer/activation.cuh` before running
`sh extensions/dense-cuda/build.sh <plugin-directory>` with cuBLAS headers.
Leave it unset to build only the native activation. This option is independent
of CUTLASS. Other workers can define `MUXRT_FLASHINFER_ACTIVATION` and add the

Keep one `muxrt::cuda::Bf16SwiGLU` per site and device. Check
`prepare(channels)` at load time. The backend queries the compiled kernel's
active blocks per SM. FlashInfer uses one block per row, so only turns with
at least that many rows across all SMs enter the comparison. Use `begin()`
before the turn, `run<channels>(input, output, rows, stream)` per layer and
`finish()` after stream completion. Timings accumulate by power-of-two row
range. For graph capture pass `false` as the final argument to `run` to
freeze the current selection. A cold capture uses the native kernel.

With `MUXRT_CACHE` set, the FlashInfer-enabled dense worker reuses
activation timings under `$MUXRT_CACHE/kernel-timings` when the installed
worker digest and GPU UUID are available. The key includes the CUDA device
profile, channel count and occupancy threshold. The worker reports
`load_report.swiglu_timings_restored` for the BF16 full-window path.
A hit can still leave unseen row ranges to measure.

```json
"stage_entrypoints": {"packed-verifier": "kernels.verify:prepare"}
```

```json
"stage_entrypoints": {
  "packed-verifier": "kernels.verify:prepare",
  "shared-projection": {"source": "installed", "entrypoint": "device_ops.projection:bind"}
}
```

A provider can also be a native library loaded through the [tvm-ffi](https://github.com/apache/tvm-ffi) C ABI. Write it in C++ or Rust, ship the `.so` in the target files and declare it as a release-relative path and exported function:

```json
"stage_entrypoints": {"packed-verifier": {"source": "tvm_ffi", "entrypoint": "native/verify.so:prepare"}}
```

During a LOAD, slots selecting the same exported provider ID receive the same callable. This also applies when the module constructs a handle on attribute access. A later activation resolves its own set of exports. The package controls any state captured by its callables.

A worker can reuse graph-owned output buffers within a synchronous turn. The package consumes borrowed tensors before their producer replays. A resumable session must own or pin every tensor it will need after returning to the scheduler, including views such as the pending token anchor. Direct single-round entry points have the same lifetime boundary. For example, an MTP package consumes verified hidden states in the next draft round and copies only the last live prefix before yielding. Both the captured graph and its persistent input buffers belong to the worker instance. [Interleaved MTP validation](../replays/evidence/stage-composition/whole-release/mtp-turn-ownership/README.md)


A dense tree verifier can keep a device pointer table for its resident KV columns. The configured graph owns the table and the tensors it addresses. On an accepted sibling path, the model package copies the selected columns before publishing the committed prefix. The dispatcher sees the same verified progress and fixed grant. The DSpark release prepares the position-independent CUDA operator during startup. [Short and long timing](../replays/evidence/stage-composition/whole-release/tree-column-storage/long/README.md) · [Session ownership and admission](../replays/evidence/stage-composition/whole-release/tree-column-storage/sessions.md)

#### Repeating work inside one dispatch


> Historical example retired. See revision 795d1c3a for the original procedure.

Each repeated step must fit the current workspace grant and commit its device work before returning progress. If the next step needs a new grant, return its resource report at that boundary. A plain same-phase work report allows another iteration. The worker checks the elapsed budget and the instance's yield signal between iterations. An output, new phase announcement, input boundary, resource report or other additional fields return control to the host. The final report includes all work completed in that turn. Model tensors and caches stay with the session. The time allowance is soft because one device step must finish before the model can yield. A single-step or opaque package can use its existing worker entrypoint.

#### Retaining a device buffer across a yield


> Historical example retired. See revision 795d1c3a for the original procedure.

The package serializes all writers and orders device work on the same stream or by equivalent fences. Every write to an alias must obey the same handle. `hold()` reserves independent scratch within the fixed grant immediately. The yielded reservation reports capacity. Read the result from the original buffer after resumption. Closing the suspended generator drops its reservation and leaves the current writer's value intact. Profile both a spill and a restore during warmup. A package with independent session buffers can keep its existing ownership scheme.


#### Configuration and live handles during activation

| --- | --- | --- |
| Device provider `load_context(plan)` | A private copy of the resolved configuration. The provider may consume fields as it creates device resources. | Live handles for this worker, available to the factory under `context["provider"]`. The worker snapshots the device's fixed-memory receipt. |
| Model factory `load_model(context)` | The package's configuration, the live device handles and any resolved stage callables. | The resident model and its task state. |
| Runner `bind_stages(selected)` | A fresh copy of the selected stage and provider IDs. | The IDs actually installed. Activation checks this acknowledgement before the host can dispatch a request. |


#### Choosing a stage boundary

Keep a fused AxonMill release intact when its weight layout, kernels and execution graph are qualified together. Expose a stage when the package has interchangeable implementations with the same observable contract. Describe state that crosses that boundary, including its layout, precision and ownership. This lets the same logical model select a different stage boundary on another device. For example, the DDIM sample binds a CUDA noise predictor on one target and an entire compiled step on Intel NPU. A portable checkpoint after the completed step allows a session to move between these two plans. [Device-specific package and transfer receipts](../replays/evidence/stage-composition/npu/ddim-transfer.json)

A binding boundary and a scheduling boundary serve different purposes. The worker can call multiple bound implementations inside one dispatch. It returns control when it has a consistent session state, such as a verified token prefix or a completed denoising step. Pick slice sizes using both a solo throughput panel and a mixed-arrival replay. [DFlash slice crossover](../replays/evidence/stage-composition/dflash/8b-tree-slices/summary.json) · [Shared-GPU latency measurements](../replays/evidence/stage-composition/embedding/mixed-summary.json)

Local discovery checks the selected provider's contract and device before choosing a queue. If one profile requests an unavailable mandatory slot or an incompatible contract, another eligible profile in the same package can still run. Pinning the incompatible profile reports the affected stage and slot. The local and cloud paths were exercised with a real Whisper encoder and decoder. The remote index offered an incompatible encoder version, and both requests resolved to the same local package revision and returned the archived transcription. Only the index was requested from the registry. [Placement and inference receipts](../replays/evidence/stage-composition/placement/whisper.json)

A CUDA target or named target profile can declare `"outside_pool_mib": 224` alongside its resident and workspace estimates. This value partitions the fixed device grant between the private pool and memory used outside it. Local packages, release-index candidates and fallbacks use the selected target's declaration. The deployment can override it. [Deployment and precedence](deployment.md)

### Device graphs and result ownership

A release may expose graph capture as a stage slot. The embedding example binds
`encode.capture` at load time, independently of its tokenizer, encoder and
row-turn provider. A release without this slot keeps its own forward path. The
dispatcher sees the same scheduled unit in either case.

The capture provider owns the graph, stream and buffers for one worker. Its
contract specifies when the consumer may read the result and how long the
returned view remains valid. The pinned-result example waits for the replay
before returning a host view. The runner consumes that view before the next
replay can overwrite it. Oversized inputs use the package's ordinary forward.

A provider that copies between devices inside a graph can call
`Transfers.record_transfer(source, destination, size, role)` after completion.
Use the number of bytes actually copied, including padded positions. The worker
can report those bytes without a separate control-plane command per copy.
[CUDA measurements](../replays/evidence/stage-composition/plugin-boundaries/embedding-graph-io/README.md)

### Native autoregressive runner

The [generation plugin](../src/plugins/llm/execution/native/include/muxrt/generation.hpp) supplies ABI 1 sessions and resumed batches independently of optional speculation. Build with the platform and execution include directories. The model subclasses `muxrt::llm::Generation` with its vocabulary, context, concurrent session count, page size, prefill chunk and aggregate token limit. Match these values to the package plan. The model allocates backing for `Limits::pages()` blocks per layer within its grant.

A request supplies `input_ids`, `max_new_tokens`, optional `stop_ids` and sampling options. A forward receives one borrowed token span and page view per row, plus a shared time allowance in milliseconds (zero when unspecified). Read only the committed prefix and write the pending suffix. Complete device access before returning or throwing. Return one logits vector per row, optionally empty for intermediate prefill chunks. The runner validates widths, commits the input positions, samples and keeps the new token pending for the next step. Completion and cancellation release all logical pages. The device allocation stays in the instance.

Workers rebuilt with the native runner can pause a `generate` session at
an output boundary. For example, send these lines in order to
`muxrt stream DEPLOYMENT --reuse`, using the deployed model name.

```jsonl
{"id":"a","model":"example","task":"generate","input":{"input_ids":[16,17,18],"max_new_tokens":1,"more_generation":true}}
{"sequence":0,"end":false,"data":{"max_new_tokens":7}}
{"sequence":1,"end":true,"data":{"max_new_tokens":8}}
```

The two partial replies contain the first 1 and 8 generated IDs. The
final reply contains all 16. Scores are cumulative when the worker supports
`return_logprobs` and the request enables it. The partial `position` counts
committed KV entries. The most recent prediction becomes the next input
when generation resumes. The runner retains the session slot, cache and
sampler until completion or cancellation. A stop ID ends the session even
if another segment was requested.

When using a rebuilt dense CUDA worker, set `temperature` to 0, `top_k` to 1
and `return_logprobs` to true for greedy scores. The runtime computes the
selected token’s log probability from the full, unfiltered logits. This
requires a vocabulary readback on the dense path. Unscored greedy requests
retain the device argmax. Compare like-for-like requests when timing.

Rebuilt dense and mixed CUDA workers that return the full vocabulary also
accept an optional integer `top_logprobs` from 1 to the smaller of 20 and
the vocabulary size. This requires greedy sampling and `return_logprobs`.
The result contains one list of `{token_id, logprob}` objects per generated
position, ordered by descending raw logit and then increasing token ID.
These are log probabilities over the full vocabulary. The requested width
does not affect sampling. Stream deltas carry the current list, while
continuation updates and final results carry all lists so far. Workers
that return only the selected token and its score cannot supply this view.
For a one-token request with five alternatives use

```json
{"input_ids":[16,17,18],"max_new_tokens":1,"temperature":0,"top_k":1,"return_logprobs":true,"top_logprobs":5}
```

Each chunk specifies a positive **additional** token count. Reserve at
least one more context position when requesting another boundary. In a
shared service use `append_input` with the original request ID. A rejected
length leaves the waiting session at the same sequence number. Cancel
unused sessions to release their resources. Older workers may ignore
`more_generation`. Check for a partial reply before sending a chunk.

CUDA workers can allocate one [`PagedTurn`](../src/plugins/devices/cuda/native/include/muxrt/paged_turn.cuh)
per serial execution lane. Call `prepare(pool, max_tokens, max_pages)` once.
The device grant supplies one block of `12 * max_tokens + 4 * max_pages`
bytes and the worker holds the same capacity on the host, preferring pinned
memory. `upload(rows, stream)` checks the combined lengths, packs token IDs,
positions and page IDs and submits a single copy of the active data.
Call it before capture or replay. View addresses depend on the packed
token count. Reuse a graph only for the same count and compatible compute
shape. Order consumers on the supplied stream and complete it before the
next upload or destruction. Concurrent lanes require independent buffers.


### Fixed transfers during CUDA graph replay

A serial CUDA worker can use [CapturedGraph](../src/plugins/devices/cuda/native/include/muxrt/cuda_graph.cuh)
with the per-thread default stream. Call `run_to_host(launch, device_result,
host_result, bytes, upload)` for a fixed device result. An optional
`GraphInput{device, host, bytes}` stages one fixed-size input. The graph
owns one pinned host allocation sized to the larger transfer and reuses it
in stream order. If pinning fails for lack of memory the worker uses
separate copies. No extra device allocation is required.

Use one graph per serial lane, launch shape and stable set of device
addresses. Only host buffers and their contents may change between
replays. The result is ready on return. The callback runs during capture
and must submit work to the same stream. Use a different graph for
launch-only `run` calls. Keep variable-size page tables outside capture.

Set `MUXRT_CUDA_GRAPH_TRANSFERS=1` before starting a worker to enable
the experiment in full-window dense decoding and Whisper decoding.
Dense replay returns the fixed array of greedy winners. Sampled rows
still read logits separately. Whisper also uploads its position and
token IDs. The default uses separate transfers in both plugins.
