# 增量执行计划 v1

外部编译器分析模型前向计算，确定哪些值需要跨阶段保存，并生成计划、配套算子和权重。模型包在目标配置中提供可选的 `execution_plan`。已有包可以沿用自己的完整 runner。原生执行无需 Python 或 PyTorch。

## 接入路径

1. 参考[两任务计划](../tests/fixtures/execution_plan/plan.json)和[配套部署配置](../tests/plugins/native_execution_plan.py)。将计划写入目标的 `execution_plan`，将状态布局写入同一目标的 `state_spec`。直接使用 catalog 时两个字段都在 `plans[]` 下。
2. 宿主按[结构契约](../src/platform/crates/contracts/src/execution_plan.rs)校验任务覆盖、可达性、退出路径、节点顺序、状态映射与所选设备上的算子槽位。直接 SDK 与共享调度使用相同检查。每个阶段必须存在通往结束的路径，实际循环的终止条件由包提供。
3. 按[原生样例](../tests/fixtures/execution_plan/worker.cpp)实现算子绑定和阶段决策。用 `muxrt::serve_model` 创建 [PlanModel<T>](../src/platform/native/include/muxrt/execution_plan.hpp)。工厂可以从包目录读取权重，绑定器按算子名和已选 provider 返回可调用对象。未指定槽位时 provider 为空。拒绝未知组合。加载回执包含实际绑定和 `execution_plan: {ir, state_spec}`，宿主拒绝缺失或不一致的回执。回执检查不能证明算子实现的数学正确性。
4. 调度器每次派发一个阶段。执行器返回阶段名、工作量，以及下一阶段或最终输出。宿主继续管理准入、时间片和取消，算子负责遵守阶段预算。长阶段需要编译器拆分或算子主动分块。

## 连续历史与分页目录

每个私有张量历史由一个 `PagedRow::Store` 管理。逻辑页号直接索引页记录，主机按实际追加量扩容。
同一时刻仅允许一个待提交视图，只有它能写入并推进已提交长度。销毁未提交视图时回滚本次新增的页，
旧快照仍按原来的长度和窗口读取。主机页记录可能随历史增长重新分配，提供方只能保留底层数据地址。
`PagedRow::stage` 返回 `PagedRow::Handle`。直接使用 C++ 头文件的实现应将显式的
`std::shared_ptr<PagedRow>` 改为此类型或用 `auto` 接收，并重新编译。复制句柄保留同一视图，
移动转交所有权。与 `Buffer` 一样，句柄操作由执行器串行执行。只在最后一个句柄释放后回滚
未提交修改或解除窗口固定。存储最多保留一个空闲的主机视图描述符，返还前断开其存储引用。
裸指针仅在持有句柄期间有效，地址可能被下一次追加复用。外部图和执行计划格式保持不变。

跨请求共享物理页的生成插件仍通过 `PagePool` 和 `PageTable` 管理分配与归还。

`RowLayout::map` 默认在分配每一段新页时写入对应的目录项。支持连续寻址的提供方可以额外注册 `map_split`。首段可一次覆盖多个逻辑页，首次写入与继续填充段尾时，`PagedRow::contiguous_data()` 返回首行地址，`directory()` 返回空指针。读取者须按视图行数访问，当前写入地址仍由 `data()` 提供。

出现第二段时，提供方在同一条流中一次写入前两段的页地址。之后的追加继续使用原有 `map`。旧的连续视图始终使用原地址。映射或提交失败时释放未发布的新页，重试重新写完整的待发布区间。设备目录的空间从首次分配起即保留。默认提供方的调用顺序和内存额度保持不变。

## 只读状态输入

原生算子注册后可调用 `TensorRegistry::bind_state_input(op, provider)`。该节点只能读取一个状态，不能有普通输入、状态写入、跨轮缓存、分页布局或合批实现。后续算子仍可合批。缺少状态时运行初始化实现，存在状态时逐次从当前请求取只读张量，检查数据类型、设备域、形状和步幅。缓存计划不持有请求地址。写入者另行分配下一状态，整轮成功后才提交。初始轮的临时槽仍须保留。

DDPM 的 `latent` 使用此接口。启用工作量采样时，在请求输入中同时打开 `trace_tensors` 和 `trace_state_inputs`，实际复用的样本会带有 `borrowed_state`。用 `denoise_installed.py --observations` 导出两个步骤，在 AxonMill 仓库执行 `python -m axonmill.compilers.phase_memory observations.json` 可分别估算临时张量开销。

## 逐算子工作量

原生算子可调用 `Frame::record_work(Json)` 提交一个对象。执行器按调用顺序把记录附在本轮当前请求的 `telemetry.operators`，开启 trace 后从 `resources.operators` 读取。记录只随成功提交的阶段返回，失败或取消的记录不会带入下一轮。交给算子的诊断对象不能覆盖调度字段。未记录时不增加回执字段。算子自行控制采样开关，工作量与耗时分别报告。

## 计算与状态

| 字段 | 约定 |
| --- | --- |
| `version`、`tasks` | 版本为 1。任务与部署声明一致，各自有入口 `entry` 和阶段表 `phases`。 |
| `nodes` | 按拓扑顺序排列。每个节点有阶段内唯一的 `id` 和算子名 `op`。可选 `slot` 对应当前阶段的 `stage_composition` 槽位。 |
| `inputs`、`reads` | 前者按序引用本阶段之前的节点，后者按序读取上一次提交的状态。首次读取可为空，绑定算子负责初始化或报错。 |
| `write` | 将节点结果暂存为下一版状态，每个状态在每阶段最多写一次。同阶段依赖新值时通过 `inputs` 获取。 |
| `next`、`terminal` | 末节点结果传给决策函数。选择已声明的下一阶段，或在允许结束时返回非空输出。每次提交推进正数个逻辑位置。 |
| `states` | 每个名字独占一个 `state_spec.groups` 下标，复用已有物理布局说明。无状态时填空对象，可省略 `state_spec`。 |

节点参数在加载时解析为索引。类型 T 可以是标量或可复制的不可变设备缓冲区句柄。中间值留在进程内。算子需要负责异步流顺序、内存生命周期和写时复制。只有所有算子和决策成功后，游标才共同发布新状态与位置。对已提交缓冲区的原地写入、外部副作用或尚未报告的异步错误均无法由游标回滚。worker 遇到失败会释放对应会话。

## 动态张量与阶段规划

原生包可以选用 [TensorModel](../src/platform/native/include/muxrt/tensor_planner.hpp)。它为同一个 `PlanModel` 游标增加阶段预检，共用已有的执行计划 v1、状态提交、缓存回收和取消路径。普通 `PlanModel<T>` 保留原先的直接调用方式。

1. 用 [TensorSpec](../src/platform/native/include/muxrt/tensor.hpp) 描述数据类型、物理内存域、形状和以元素为单位的步长。省略步长时采用连续行主序。支持 U8、I32、F16、BF16 和 F32。空维度列表表示标量。零长度维、可能重叠的步长、越界的元素数和字节数会被拒绝。存储按实际跨度计算，包含填充。
2. 用 `TensorRegistry::add` 为算子名和已绑定的 provider 登记形状推导函数及有序实现列表。无槽位的算子使用空 provider。推导函数读取请求、当前位置、上游描述和已提交状态的描述。实现的 `supports` 可以捕获设备插件探测的硬件能力。默认按注册顺序使用首个兼容实现。推导和匹配必须无副作用。
3. 每次进入阶段时，规划器先遍历全部节点。检查输出内存域、复用结果的描述和可用实现，依据最后一次读取位置、待提交写入和本游标持有的已提交状态估算必须同时在用的字节数。若最低需求已超出会话预留，整个阶段在首个算子启动前失败。快照、外部引用、碎片和算子内部工作区仍可能导致执行期分配失败。
4. 预检通过后，执行器为每个未命中缓存的输出申请缓冲区，调用实现的 `launch`。实现按输出描述写入指定地址，执行器管理句柄生命周期。算子仍需保证类型、实际写入范围、流同步及数学语义正确。

[样例计划](../tests/fixtures/execution_plan/tensors.json)与[算子实现](../tests/fixtures/execution_plan/tensors.cpp)展示同一任务切换列宽时的分派过程。运行 `native_execution_plan` 会覆盖直接游标、SDK 和共享调度入口。默认每次进入阶段时推导形状。可按下述约定启用阶段缓存。暂不支持由张量内容决定输出长度的算子。

### 跨请求的阶段计划缓存

构造 `TensorRegistry` 时可以传入共享的 `TensorProfiles`，指定每阶段的条目上限和签名函数。签名需要覆盖会影响形状推导和实现兼容性的所有请求参数、位置和外部条件。签名相同就会跳过这些函数，包必须保证推导结果和候选集合不变。无法保证时返回 `std::nullopt` 逐步推导。引擎额外区分加载实例、任务、阶段、状态是否存在及其类型、形状、内存域和步长。

阶段查找直接借用当前游标的状态表，逐项比较空槽和布局。仅在未命中时保存不可变的布局描述。地址已经有序时直接合并相邻别名，乱序时先按地址和槽号排序。同一地址只计入首个槽的占用，恢复后的会话仍按当前内存池重新核算。

分页计划记录全部写入都能容纳的最晚起点。多行写入还按页宽合并最严格的页内偏移上限。页首允许连续跨页，页内只能填满当前页。命中时在任何节点执行前检查当前起点，避免相同签名在不同请求的页尾或容量末端触发部分执行。

计划保留输出描述、候选引用和峰值估计。命中时仍检查当前状态占用、可复用张量的描述和会话配额。实际设备内存由当前游标分配。计划不会保留请求数据或上一次调用的张量指针。每个阶段单独淘汰最近最少使用项，统计信息通过 `profiles->stats` 读取。

[ShapeBuckets](../src/platform/native/include/muxrt/shape_buckets.hpp) 和 StepProgram 共用最小可容纳规格的选取规则。只有包已明确填充、掩码和输出裁剪语义时，才可以将不同逻辑长度归入同一物理规格。超过最大规格时可在签名函数中选择动态路径。参考[变长请求与双会话回归](../tests/fixtures/execution_plan/profiles.cpp)。

### CUDA Graph 回放

[TensorGraph](../src/plugins/devices/cuda/native/include/muxrt/tensor_graph.hpp) 供 CUDA 实现显式选用。每个实例绑定固定的启动函数及稳定的常驻权重。按 `--default-stream per-thread` 编译，在同一工作线程的每线程默认流上执行，只捕获支持 CUDA Graph 的设备操作。采样期间直接调用算子，冻结之后按实测决定是否回放。

图绑定输出、输入和状态的完整描述及设备地址。动态值应由张量内容传入，禁止让启动函数捕获下一轮会变化的主机标量、请求或临时设备地址。每次回放都核对当前游标的内存预留身份，地址相同也不能跨预留重放。图缓存只弱引用预留。恢复后的状态仍属其他预留时回退至直接启动。图缓存和阶段计划缓存独立，详见[权重回放记录](../replays/evidence/tensor-dispatch/README.md#phase-plan-and-cuda-graph-comparison)。

### 可选的实测算子选择

给 `TensorRegistry::add` 的最后一个参数传入 [TensorTuning](../src/platform/native/include/muxrt/tensor_tuning.hpp)。只有通过数值等价验证且已满足当前资源限制的实现才能登记为候选。调优无法自行判断实现是否等价。每个调用只执行一次。形状推导、内存预算与实现兼容性检查仍在每次派发时进行。

[CUDA 计时适配器](../src/plugins/devices/cuda/native/include/muxrt/tensor_timing.hpp) 通过 `tensor_timing_cache(stream, root, artifact_revision)` 创建。传入实际执行流和可区分权重、实现、编译参数的制品版本。空目录路径禁用持久化。计时记录同时绑定设备特征、驱动、运行时、算子名、provider、候选顺序、输入、状态和输出的类型、内存域、形状及步长。无效文件按未命中处理。缓存只包含耗时提示，不保存设备指针。

每个候选预热一次，之后交替正序和倒序各轮采样，共取七次有效时间的中位数。默认实现的中位耗时下降超过 5% 才切换。此阈值是初始抗噪策略。CUDA 事件尚未完成时继续使用默认实现，后续调用再检查。工作进程内默认最多保留 128 个键，超出时淘汰最近最少使用项。

在进入正式服务或 CUDA Graph 捕获前对代表性输入预热，再调用 `freeze()`。冻结前可能读写计时文件，冻结后不再测量、读写文件或加入新键。尚未测完的形状和新形状使用默认实现。可用 `stats()` 和 `for_each_result()` 检查采样、命中、恢复、淘汰次数和候选中位耗时。见 [BF16 回放](../replays/evidence/tensor-dispatch/README.md)。

## 同一游标内的跨步复用

在节点上声明 `"reuse": "dependencies"`，并向 `PlanModel` 传入第四个参数 `AllowReuse(op, provider)`。两个条件同时满足才允许缓存。省略回调即可用同一计划做完整重算对照。默认行为兼容已有计划。

- 生成方和算子提供方共同保证输出是不可变请求、固定权重、声明的输入和状态的纯函数。依赖步数、时间片、随机数、外部可变缓冲区或未声明形状信息的运算必须保留为动态节点。宿主只能校验结构。
- 可复用节点不能写状态，其所有输入也须声明可复用。提供方拒绝上游节点时，下游关联节点自动回退到重算。读取状态允许复用到下一次写入为止。
- [布局分析](../src/platform/native/include/muxrt/execution_layout.hpp)在加载期计算每个节点直接和间接读取的状态。任意阶段成功写入后，游标丢弃依赖这些组的所有结果。失败时清空派生缓存，已提交状态不变。新请求和恢复后的游标从空缓存开始。
- 每个获准节点最多保存一个结果。包需要将这些句柄持有的实际存储计入会话峰值。可以在阶段间调用 `discard_reuse()` 主动释放。启用下述会话内存时，分配压力会触发派生缓存清理。
- 阶段中间值按照最后一次读取时间回收句柄槽位，`temporary_slots()` 返回当前阶段槽位数。算子可以自行管理存储，也可使用会话缓冲区。句柄槽位减少不等于显存用量同比降低。

[逐步对照测试](../tests/fixtures/execution_plan/incremental.cpp)覆盖状态写入、重复输入、分支、部分禁用、回滚、恢复、显式清理及动态长度。CPU 和 CUDA 接入测试在基础计划中插入偏置节点，对照启用与禁用复用时的协议结果。

## 在会话配额内复用设备缓冲区

[会话内存](../src/platform/native/include/muxrt/execution_memory.hpp)和原有 StepProgram 共用 [ProgramMemory](../src/platform/native/include/muxrt/program_memory.hpp)。设备插件提供底层分配器。模型工厂选定物理内存域，在该域的 `session_mib` 内为每个游标指定一个以字节计的连续区间，大小必须是 256 的正整数倍。包还需为区间外的状态和其他会话内存预留预算。已有的标量和自管存储插件可以省略这个参数。

```cpp
using namespace muxrt::execution;
using Engine = PlanModel<Buffer>;
SessionMemory memory(plan, domain, pool, bytes);
auto model = std::make_unique<Engine>(plan, bind, finish, allow_reuse, memory);
```

- 创建游标时从共享池申请一次连续存储。算子调用 `frame.allocate(bytes)` 取得输出，用 `writable()` 初始化独占缓冲区，通过 `data()` 只读访问输入。每次申请按 256 字节取整，分配器优先选取能容纳请求的最小空闲区间。
- 最后一个引用释放时合并相邻空闲区间。没有足够连续空间时，先清空本游标的派生缓存，再尝试一次。仍然不足则抛出异常。直接使用 C++ 游标时可以释放快照后重试，ABI 1 worker 在 tick 失败时仍会结束该会话。
- `buffer_stats()` 返回预留容量、在用字节、在用峰值、成功分配次数和压力清理次数。释放子区间仅用于游标内部复用。游标和所有外部引用都释放后才向底层池归还整个区间。持有快照可能延长整个区间的生命周期。底层池的实际归还行为由设备插件决定。
- 工作进程串行操作游标及句柄。CUDA 算子须在同一有序流上使用缓冲区，或由提供方在跨流交接和归还之前完成同步。执行器没有插入跨流事件。

[缓冲区测试](../tests/fixtures/execution_plan/buffers.cpp)在 CPU 使用整数，在 NVIDIA GPU 使用 BF16。两条路径都覆盖区间拆分与合并、共享写保护、硬配额、缓存清理、状态快照和错误恢复。

## 恢复边界

`checkpoint()` 在工作进程内保存游标快照。调用方先核实输入前缀、条件信息、采样状态和恢复阶段，再对新游标调用 `restore_verified`。同一实例、同一任务、同一续接阶段、全部状态存在且长度为正时，执行器按所有组共同允许的范围恢复。

- `replay` 禁止恢复，调用方从头执行。
- `exact` 只允许快照原位置。
- `truncate` 要求完整分页历史和编译器的前缀稳定性保证。缩短时必须提供只读切片函数。任何一个组不允许缩短时，不调用切片函数。

当前恢复接口仅供原生进程内显式使用。宿主不自动匹配请求或跨实例迁移快照。计划也不证明张量形状、精度或算子等价性。跨请求批处理使用下述 StepBatch 路径。

## 动态合批

原生包选用 [BatchedTensorModel](../src/platform/native/include/muxrt/tensor_batch.hpp) 后，在目标中设置 `step_batch` 各任务的最大宽度。需要合并首次执行的任务还要列入 `open_batch`。继续执行的游标把下一阶段名放在 `batch_key`，调度器据此形成下一轮候选。各会话仍单独持有显存预留、已提交状态和派生缓存。

1. 先在 `TensorRegistry` 注册单行实现，再调用 `add_batch(op, provider, TensorBatch{limit, group, launch})`。批量回调与单行路径须通过数值等价验证。
2. 调度器决定可一起派发的请求。模型内按已加载的阶段分开处理。执行器对每条请求独立预检，逐节点跳过可复用结果。未登记批量实现的节点继续走单行路径。
3. `group(frame, output)` 为当前行返回兼容键。不同形状只有在实现能处理变长数据时才可以共用键。返回空值可以选择单行执行。单独剩下的一行也会走单行路径。
4. `launch(rows)` 最多接收 `limit` 行，各行都有自己的输入、状态、输出描述和目标地址。回调可异步向同一有序设备流提交计算。不可保留主机行引用。提供方负责流间依赖、共享工作区、完成同步和异步错误报告。合批回调显式抛错时，仅该次调用的参与行失败。设备级异常可能影响整个进程。
5. 每行在阶段决策成功后独立提交。预算按整批共享，自派发开始计时，后续节点收到剩余毫秒数。终止、取消或失败不会占用下一轮的行位置。

[变长向量样例](../tests/fixtures/execution_plan/batch.cpp)展示一个 CUDA 内核如何更新不同长度的循环状态。运行以下命令对照逐条执行，并验证初始合批、持续合批、退出、加入、取消、分组和失败隔离。

```sh
python3 -m tests --profile release native_tensor_batch
MUXRT_TEST_PLAN_CUDA=1 python3 -m tests.plugins.native_tensor_batch
```

## 完整模型接入

[DDPM 参考扩展](../extensions/ddpm-cuda/worker.cu)在检查和装载时展开静态 UNet 拓扑。输入、时间编码、卷积展开、矩阵投影、归一化、注意力、拼接、上采样及扩散更新形成显式节点，整次迭代仍对应一个调度安全点。首节点读已提交的 latent，末节点写待提交的 latent，只有阶段成功才推进步号。运行时按实际模型重新构造依赖，拒绝与制品不一致的边或状态。形状和临时存储由通用 TensorRegistry 和会话内存处理。原生扩展与 BF16 图入口共用 bind_scratch，按最后使用位置分配临时槽，比较栈式与按大小匹配的总预留。写入状态的输出和跨步可复用输出不能绑定临时槽。

[去噪图导入器](../builders/graph/README.md#ddpm-去噪图)从 Torch 或指定 ONNX 子集生成包内的版本化拓扑。扩展校验依赖、形状和权重范围，负责时间编码、采样与 RGB 编码。当前仅支持单图，不支持扩散多图合批。更换工作进程须重新检查并打包。[检查点对照](../replays/evidence/denoise-plan/README.md)包含新旧制品的构建、逐步验证和观测命令。

[分页生成绑定](../src/plugins/llm/execution/native/include/muxrt/generation_plan.hpp)在装载时匹配两种固定计划。检查器从真实 KV 形状导出每层每 token 的 K、V 总字节数、页长、层数、数据类型和布局标识。页池已计入常驻预算。工作进程验证整个图和布局后回执，额外节点、替换边、截断恢复和不匹配的布局均拒绝。旧制品缺少执行计划时保留原有行为。

生成插件用已提交的页表长度判断是否还在 prefill。预留页面、层间暂停和恢复均在阶段内部完成。跨会话仅声明 replay 恢复。两个计划共用均分提示窗口的 prefill。新检查器选择 `paged.decode.budgeted`，允许在一次有预算的调度内连续生成最多 8 个 token，随时响应让出请求。`paged.decode.single` 默认逐 token 返回。请求的 `decode_steps` 可以覆盖默认值。流式输出和混合批保持单步。模型包仍提供批量前向实现，当前绑定没有把前向内部的各层拆成通用张量节点。

## 复现

从仓库根目录运行，需 C++17 和 nlohmann/json。最后一项另需 NVIDIA GPU 和支持本机架构的 nvcc。

```sh
cargo build --locked --release -p muxrt --bin muxrt --example stream_input
python3 -m tests --profile release native_execution_plan
MUXRT_TEST_PLAN_CUDA=1 python3 -m tests --profile release native_execution_plan
```

CPU 用例包含[故障和混合状态恢复测试](../tests/fixtures/execution_plan/recovery.cpp)。CUDA 用例在偏置和累加节点启动真实内核，迭代节点仍使用标量实现。两条路径都比较 SDK 与共享调度的输出和阶段序列，并检查取消隔离和错误绑定。样例只验证协议，不能据此估算真实模型的加速比。
