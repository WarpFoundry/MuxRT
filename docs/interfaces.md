# SDK、共享服务与日志

## 开发者入口

Rust 应用使用 muxrt crate。C++ 工作进程使用原生头文件与 ABI 1 协议。模型清单为 muxrt_model.json。

## 单请求首次调度耗时

设备插件可在目标清单中声明 `"opening_timing_input":{"generate":"/input_ids"}`。键为任务，值为相对请求输入的 JSON 指针。调度器按计划、任务和数组长度的二进制数量级分开记录耗时，例如 16 到 31 行共享一组。缺失、空数组或非数组沿用未分组的估计。该字段仅用于单请求开场阶段，不改变批量准入、显存配额或模型输入。启用开场批处理的任务继续使用原有批处理契约。

`trace[].estimated_step_ms` 是派发前的工作进程耗时估计，缺少历史时为空。最多保留 256 个阶段和批宽组合，每个组合保留最近五次有效时长。前两次沿用原有启动权重，之后取中位数。[实测与复算](../replays/evidence/graph-checkpoint/opening-costs/)区分预测误差与推理速度。

## 跨进程恢复调度估计

默认关闭。使用私有可写目录，运行时设置 `MUXRT_TIMING_CACHE=1 MUXRT_CACHE=/path/to/cache`。宿主在 `dispatch-v1/` 下按计划保存耗时摘要。仅支持身份可核验的制品内可执行文件和已识别的计算设备。宿主、模型制品、计划、设备或驱动标识变化时重新采样。

同一组合至少积累三次有效观测才写入。活跃期间写回间隔至少两秒，正常排空时再检查一次。恢复值从原始观测起十分钟内有效，仅匹配相同阶段、工作量分组和批宽。首次有效实测接管，恢复值不参与平滑或跨组合推算。短进程只刷新部分组合时，其余组合保留原到期时间。单计划最多写入 256 组，优先保留本进程确认的样本。文件损坏、过期或不可用时继续运行。摘要不含提示词、生成内容、KV 或会话状态。[重启验证](../replays/evidence/graph-checkpoint/timing-priors/)

## 按完整请求耗时选择计划

同一模型有多个已验证的候选计划时，可在各目标上声明以下字段。

```json
{
  "opening_timing_input": {"generate": "/input_ids"},
  "service_timing_budget": {"generate": "/max_new_tokens"}
}
```

调度器按计划、任务、精确输入行数和正整数输出预算记录完整工作耗时。只计已加载的单请求从开始到成功结束的工作进程耗时之和。批处理、取消、超时和跨计划转移不提供完整样本。提前结束的请求按实际耗时记录。输入内容和其他参数可能影响实测分布。

用请求的 `plan` 字段轮流指定各候选进行校准。每个候选至少需要三次有效热运行，最近五次取中位数，十分钟内有效。可使用上节的持久化缓存恢复。交互式策略仅在所有候选声明相同指针且有匹配数据时按完整耗时排序，制品可用性、下载和加载成本仍参与选择。缺测时沿用首步排序。指定计划、已绑定会话和带时限的请求沿用原规则。系统不主动试跑未知计划。[双布局实测](../replays/evidence/graph-checkpoint/service-routing/)

## 同时提交多个请求

`muxrt run` 的标准输入支持每行一个请求，也支持一行包含 1 到 64 个推理请求的 JSON 数组。服务在下一次调度前处理同一数组内的所有请求。数组格式或请求结构解析失败时整行报错。解析成功后，每条请求独立准入、执行并按 ID 返回，完成顺序可能与提交顺序不同。Unix 套接字仍然每次接收一个请求。

```json
[{"id":"a","model":"Qwen3-4B","task":"generate","input":{"input_ids":[1,2],"max_new_tokens":8}},{"id":"b","model":"Qwen3-4B","task":"generate","input":{"input_ids":[3,4],"max_new_tokens":8}}]
```

插件可在部署计划的 `open_batch` 中列出允许首步合批的任务。默认采用该任务的 `step_batch` 宽度。若设备一次能并行处理的首步输入较少，插件可通过 `open_batch_limit` 按任务缩小首步调度宽度。每个键必须在 `open_batch` 中声明，值为 1 到该任务 `step_batch` 上限的整数。手工构造 Rust `Plan` 时可用空映射保留默认行为。

```json
{"max_sessions":4,"step_batch":{"generate":4},"open_batch":["generate"],"open_batch_limit":{"generate":2}}
```

这个计划允许每次新开两个请求，完成后即可交付更新，后续步骤仍能合并四个兼容会话。插件需支持批内任意通过 `open` 的同类请求，包括部分请求打开失败后剩下的单条请求。调度器还会检查会话数、内存和时限。后续步骤继续使用插件返回的 `batch_key` 与工作量。首步合批任务不能同时声明终结型 `batch`，对应计划不能使用分级执行或按批宽追加常驻显存。

计划可额外声明 `open_batch_expand`。调度器按票号取候选组，仅当每个请求的 `input` 中指定的 JSON 指针都指向数组且长度落在闭区间内，才允许将首步宽度提高到 `step_batch`。字段缺失、类型不符或长度越界时，整组沿用 `open_batch_limit`，不会跳过队列中的长请求。这个条件只影响合批，不改变接入资格。启用时该任务的首步上限须至少为 2 且小于后续步骤上限。手工构造 Rust `Plan` 时可将新字段设为空映射。

```json
{"max_sessions":4,"step_batch":{"generate":4},"open_batch":["generate"],"open_batch_limit":{"generate":2},"open_batch_expand":{"generate":{"pointer":"/input_ids","min_items":2,"max_items":128}}}
```

### 有行数上限时的预填充分组

支持不等长输入的执行器可以用 `open_batch_work` 限制一批的总行数。`pack` 默认关闭，下面的 256 仅为示例，不应覆盖设备已有的较大可用预算。

```json
{"open_batch_work":{"generate":{"pointer":"/input_ids","limit":256,"padded":false,"pack":true}}}
```

启用后，在当前可用批宽内最多检查八条同优先级请求。保留队首及按票序能装下的连续请求，尝试将后面的请求放入首批。仅当剩余请求按票序处理时预计能减少批次，才允许补位。候选窗口超过八条、长度未知、单条超出预算、窗口含时限、计划有执行分级或按批宽追加常驻显存时沿用连续顺序。补位方案仍需整体通过显存和时间检查，不能完整接纳时退回原顺序。未选请求保留票号。此选项不能与 `padded:true` 组合。

例如 128、192、64、64 行在 256 行预算下可分成 128+64 与 192+64 两批。第二条请求需要多等首批的 64 行计算。适用于已有严格总行数约束且多个请求同时就绪的场合。[实测](../replays/evidence/graph-checkpoint/packed-openings/)同时记录了逐条提交时的表现。

### 预填充与解码混合调度

支持混合执行的全窗口插件可在请求的 `input` 中接受 `"mix_prefill_decode":true`。两条请求都要启用，并由工作进程在完成当前计算窗口后返回兼容的 `batch_key` 与工作量。宿主不会把不兼容的步骤强行合批。具体能力和分块上限见[执行器说明](../extensions/dense-cuda/README.md#mixing-prefill-and-decode)。

部署文件的顶层字段 `"adaptive_mixed_batches":true` 可开启耗时比较，默认关闭。调度器分别检查当前已选批次、待加入的单行和加入后的混合批次。三个组合都需要相同计划、相应阶段、工作量分组和实际批宽的本进程记录，每组至少三条，最近一次观测须在十分钟内。保留最近五次，满五次时去掉最大和最小值。仅当混合批次的最短耗时仍大于前两者各自最长耗时之和时，暂缓加入这一行。该行保留队列位置，后续候选仍可参与。缺少样本、只有磁盘预测或估算批宽时，沿用原有准入判断。

部署文件也可设置正整数 `batch_slice_ms`，作为交互式策略限制批次扩展的软时间预算。它对普通批次也生效，无法中断已经派发的工作。执行器合作让出使用独立的 `step_slice_ms`。过紧的组批预算可能拖慢整个请求，见[双请求实测](../replays/evidence/graph-checkpoint/mixed-turns/)。

## 共享只读 KV 前缀

默认关闭。适用于固定显存、全窗口 BF16 的 dense CUDA 执行器。启用后，同一个工作进程可对重复出现的系统提示词或文档前缀复用完整 KV 页。当前仅验证 Qwen3-0.6B 和 Qwen3-4B。使用会话交换、递归状态或其他原生执行器时请保持关闭。

先在模型清单相应目标的 `worker_options` 中设置 `"kv_prefix_entries":4`。允许 1 到 64 个条目，0 表示关闭。请求需要在 `input` 中单独声明复用范围，例如下面的配置用于至少 385 个输入 Token 的请求。

```json
{"kv_prefix":{"scope":"local-document","tokens":384,"store":true}}
```

- `scope` 是 1 至 128 字节的非空字符串。仅在同一信任域内共享工作进程。应用应控制作用域和请求参数，客户端自报的字符串不能提供身份验证。缓存会在内存中保留前缀 Token ID 和 KV，命中时间可能暴露前缀是否存在。
- `tokens` 必须是正数、整页对齐且小于输入长度。该执行器每页 16 个 Token。工作进程比较作用域、分块上限、前缀长度和全部前缀 ID。后缀由请求独立计算，最后一个输入 Token 始终参与计算。
- `store` 默认开启。工作进程生成最终输出时才发布新条目。`false` 允许读取，不写入新条目，也不刷新其淘汰顺序。省略 `kv_prefix` 会跳过读写。页池不足时，所有请求都可能触发回收。
- 条目数超限时默认淘汰最近最少使用的条目（LRU）。页池紧张时先回收能释放物理页的条目。已被活动请求引用的页直到最后一个读者退出才归还。工作进程退出时缓存失效。
- 开启条目缓存后可在同一组 `worker_options` 中设置 `"kv_prefix_policy":"cost"`，默认值为 `"lru"`。成本策略优先保留每页预填充耗时高、近期反复命中的前缀。批量执行按各行待处理 Token 数分摊耗时。只读命中不增加权重。工作集频繁切换时旧热点可能拖慢新文档加载，参见[两种策略的对照](../replays/evidence/graph-checkpoint/kv-policy/)。

请求打开 `trace` 后，正常步骤的 `resources.reused_tokens` 表示本请求复用的 Token 总数，不要逐步累加。`prefix_evictions` 是进程累计淘汰次数。`cached_tokens` 包含复用和新增位置。未命中时为确定共享边界可能增加一次前向，分块也可能影响数值。[对照测试](../replays/evidence/graph-checkpoint/kv-prefix/)列出了三种情况的耗时。

### 在主机内存保留被淘汰的前缀

纯文本、固定显存的全窗口 BF16 执行器可在同一组 `worker_options` 中指定以下选项。

```json
{"kv_prefix_entries":2,"kv_prefix_host_mib":512}
```

省略 `kv_prefix_host_mib` 即关闭主机缓存。开启时要求显存条目数为正，主机预算为 1 到 4096 的整数，单位为 MiB。每个工作进程按需分配锁页内存，最多保留 64 个快照。预算只计算 KV 数据，另有少量索引和 Token ID 开销。多个进程分别占用预算。前缀数据会保留在主机内存中，适用同一信任域限制。

显存条目被替换或因页池压力回收时，执行器保存完整前缀，超预算的单个快照直接跳过。主机空间不足时按 LRU 淘汰，锁页分配失败时跳过保存。命中时需有足够空闲显存页，否则按未命中处理。恢复以整页为单位，所有层的键和值拷贝完成后才提交。传输错误会中止当前操作。允许写入的请求成功生成后可重新发布显存条目，主机副本仍可保留以减少再次写回。只读命中不会更新淘汰顺序。

`trace` 中的 `resources.restored_tokens` 是 `reused_tokens` 中来自主机的部分，`prefix_host_bytes` 是当时的主机 KV 数据占用。首次分配和传输可能抵消复用收益，请按实际请求分布比较总耗时。见[双模型主机缓存实测](../replays/evidence/graph-checkpoint/kv-host/)。

## 流式输出

多步插件可以在已提交的步骤中用 `delta` 返回一条非空 JSON 更新。插件定义开启条件和数据结构。调度器按照请求 ID 转发更新，保留会话和回复通道。收到 `input_boundary` 时优先进入等待输入状态，收到 `output` 时优先完成请求。已取消和超时的请求丢弃迟到的更新，已经交付的内容无法撤回。

`muxrt run` 和 Unix 套接字服务每次交付一行 `{"id":"s","delta":...}`。客户端按 ID 分流，持续读取到 `ok`、`error` 或 `await_input`。增量数据不进入完成日志。Rust SDK 通过 `Progress.delta` 读取更新。手工构造 `Progress` 的 Rust 调用方需为该字段赋值，默认用 `None`。旧版 JSON 帧允许省略该字段。单次响应的 HTTP 适配器消费中间更新，只向调用方返回最终结果或输入边界。

内置文本插件通过 [生成请求示例](first-chat.md#use-the-scheduler) 中的 `input.stream` 开启逐 token 推送。其他插件可以提供不同的内容，例如已完成的图像块。流式更新没有断线重放保证。

## 离线 SDK 与本机服务

单应用使用 Rust 的 muxrt::Executor。共享设备预算时启动本机服务，多个应用经 Unix 套接字提交请求。旧 HTTP 网关已移除。

先启动调度服务，`runs/catalog.json` 换成本机目录工具生成的部署清单。

```bash
cargo build --release --locked --bin muxrt
target/release/muxrt serve runs/catalog.json /tmp/muxrt.sock
```

## 运行日志

SDK 直连和共享服务可将运行事件写入同一目录。启动进程前设置 `MUXRT_LOG_DIR` 即启用，省略时关闭。请求 ID 会原样记录，调用方宜使用独立编号。一次请求在流式会话的各步沿用同一 ID。工作进程事件还包含模型、计划 ID、计划内容的 SHA-256、计划绑定的计算设备、监管进程与工作进程 PID，以及协议往返耗时。计划摘要标识清单内容，本地路径引用的权重若需按内容校验，应使用带摘要的制品清单。

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `MUXRT_LOG_LEVEL` | `info` | `error` 记录失败，`info` 增加准入、加载、完成、资源调整等事件，`debug` 增加中间推理步 |
| `MUXRT_LOG_SAMPLE_EVERY` | 1 | 每 N 个 debug 事件保留一个，前台不等写盘 |
| `MUXRT_LOG_QUEUE` | 256 | 每个日志接收器的队列条数，满时丢弃本条并计数 |
| `MUXRT_LOG_FILE_BYTES` | 1048576 | 单文件字节上限；单条记录还须在 64 KiB 以内 |
| `MUXRT_LOG_FILES` | 4 | 保留文件数，含当前的 `muxrt.jsonl`，上一份为 `muxrt.1.jsonl` |

多个进程共用目录时使用相同轮转参数。默认配置在新目录中最多保留 4 MiB JSONL。原始输入、输出、错误文本和插件任意遥测字段均排除在文件日志之外。各模型插件自行写入的 stderr 属于插件自身的输出。

共享服务通过 Unix socket 发送 `{"observability":true}` 或调用 Rust `Client::observability()` 可查询本服务累计写入、队列丢弃、过大记录、采样略过和写入失败数。直连时调用 `Executor::observability()`。宿主可通过 `Journal::with_sink` 注入接收完整 JSON 行的回调，用 `Executor::load_with_journal` 在多个执行器之间共享它。接收器在独立线程运行，正常释放最后一个句柄时排空队列。进程被强制终止时，仍在队列中的事件可能丢失。[日志模块](../src/platform/crates/host/src/journal.rs) · [实机证据](../replays/evidence/small-gpu/runtime-journal.json)

### Worker execution timing


The shared native generation runner reads the same flag at instance creation. In a traced batch only the first participating row carries `resources.generation_timing`. Group rows by scheduler turn. Rows waiting for KV or reserving pages without a forward have no timing. The record contains the active width, the optional effective `grant_ms`, and `run_ns` measured after storage selection through construction of the step results, before publishing the timing record. The ordered `steps` array includes partially executed forwards that paused before sampling.

Each step records wall time in the model callback (`forward_ns`), in the page table commits (`commit_ns`), and in the runner's sampling calls (`sample_ns`), plus the cumulative offset `end_ns` just before checking whether to continue. KV writes and fused device sampling inside the model callback count toward forward time. The remaining runner interval includes row preparation, validation and result construction. Host turn time minus runner time includes work outside this interval such as memory management, transport and telemetry serialization. These measurements do not isolate device kernel time. Leave the flag unset for performance qualification.

### Response target for an input chunk

A shared-service client can set `response_target_ms` on an individual append. The positive integer is measured from dispatcher acceptance until the next input boundary or final response. The interactive policy uses it when ordering runnable work and computing the time available for competing steps. Reaching the target leaves the session live. The request's existing `deadline_ms` continues to govern expiry and cancellation across the whole session. Every append selects its own target. After a rejected chunk, send the target again when retrying its sequence.

```json
{"append_input":"stream-7","response_target_ms":120,"chunk":{"sequence":0,"end":false,"data":{"value":17}}}
```

With native HTTP, send the same body to `/muxrt/v1/input` with `id` in place of `append_input`. Rust service clients can call `Client::append_input_with_target`. Omitting the field preserves the existing scheduling path. Direct single-instance SDK execution has no shared queue to arbitrate.

For an active target with an unknown number of steps to the next boundary, one measured step gives insufficient information to promise time to competing work. The interactive policy retains the input's queue age across short steps for up to a configured service slice (`step_slice_ms`, charged using completed dispatch time). Other ready requests continue to age, and the scheduler reconsiders them at each step. An indivisible worker step can exceed the slice. When tracing is enabled, the input dispatch row records the sequence, service acceptance timestamp and selected target. The final response trace contains intermediate yields in the same clock domain.

### Cooperative response to a competing arrival


### Batched worker inputs

For a newly admitted batch, the instance writes the ordered `requests` array from the scheduler-owned rows directly to its worker pipe. A profiling batch uses the same writer with inputs borrowed from the dummy case. `resident_grant_mib` carries the optional graph allocation. The host validates row identity in the reply and checks a live grant receipt before accepting the batch. An enabled journal records the request IDs. [Batch command](../src/platform/crates/host/src/worker/command.rs) · [Timing, memory and device replays](../replays/evidence/stage-composition/plugin-boundaries/worker-batch-frames/README.md)

### Optional single-call inference

A worker whose tasks always finish in one call may return `"stateless_infer": true` in its ABI 1 hello reply. For a new single request the host sends `{"op":"infer","request":...}` and expects the usual terminal progress with an output. The worker releases any temporary state by the time it replies, including on a rejected request. The host can reuse the request ID after rejection. Existing error kinds retain their meanings. A worker advertising step budgets can also receive `budget_ms`. Batches keep their own protocol. Session-oriented workers support `open` followed by `tick`. The native Intel classifier supports both entry points, including older hosts that always open a session.


### First cooperative turn

An ABI 1 worker can advertise `"open_tick": true` in the successful `hello` result. On a new cooperative request the host may then send `{"op":"open_tick","request":...}` with an optional `budget_ms`. The worker opens the session and executes exactly its first granted step. It returns the usual progress, including a terminal result, input boundary or committed work. An unfinished session belongs to the same instance and accepts subsequent commands under its original request ID. The command has one transport timeout.


### First cooperative batch

An ABI 1 worker can independently advertise `"open_tick_batch": true` in `hello`. A scheduler that has already admitted an initial step batch can send one command with `op` set to `open_tick_batch` and a nonempty `requests` array in dispatch order. Only workers advertising `batch_budget` receive the optional `budget_ms`. The slice starts at the first step. The native driver also advertises `open_tick_batch_deadline` when it can identify its Linux monotonic clock. With both opening capabilities, step and batch budget support and a matching clock domain, the host can include `deadline_monotonic_ns` in `open_tick_batch`. After all opens and immediately before invoking the callback, the worker clamps the shared slice to the remaining competitor allowance, floored at zero. An expired allowance still permits the ordinary progress attempt. Without this negotiation a competing deadline requires separate opens and a fresh budget calculation before `tick_batch`. Workers without `open_tick_batch` always use separate opens.

Request IDs must be unique in the command. Open each session once. Preserve existing sessions on an ID collision, report a row error and exclude refused opens from execution. Invoke the step batch callback once with the accepted sessions in order, skipping it if every open failed. Return one `id` and `ok` or `error` per original row in order and the ordinary optional `batch_report`. Keep unfinished sessions under their original IDs, including input boundaries. A failed callback retires its participants. This command shares one transport timeout and cannot request a resident grant.

### Cooperative turn after streaming input


### Scheduling timestamps

A successful traced inference reply includes `request_accepted_us`, measured from the same monotonic origin as `trace[].dispatch_us` and `finish_us`. An appended stream chunk has its own `input_accepted_us` on the input turn. Compare a competing turn's dispatch with the relevant acceptance to distinguish work already in flight from work selected while the request was waiting. Timestamps with the same microsecond value do not establish order. These timestamps are local to one service lifetime.

When a traced worker turn receives a cooperative handoff request, `yield_requested_us` records the host clock immediately after the first successful write to that worker's hint page. A repeated signal during the same turn keeps the original timestamp. Batch members share the turn timestamp. The interval to `finish_us` includes pending device work and delivery of the receipt. A model's next poll can observe the flag after publication, or the turn can complete without polling again. The field is absent on turns without a recorded publication.
