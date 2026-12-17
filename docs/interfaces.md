# SDK、HTTP 接口与日志

## 开发者入口

Rust SDK 的包名和导入名均为 `muxrt`，C++ SDK 使用 `#include <muxrt/forward_worker.hpp>` 和 `muxrt::` 命名空间。模型包使用 `muxrt_model.json`，或在 `muxrt_model.py` 中声明 `MUXRT_MODEL`。原生 HTTP 接口以 `/muxrt/v1/` 开头。运行时配置使用 `MUXRT_*` 环境变量。CUDA 算子通过 `torch.ops.muxrt_native` 调用，Intel NPU 图接口使用 `muxrt_graph_*`。

使用旧 Rust 包名的应用应将路径依赖改到 `src/platform/crates/host`，并将导入改为 `muxrt::`。已有部署仍可使用旧 CLI、环境变量、HTTP 路径和模型包声明。同时配置新旧环境变量时以新变量为准。`MUXRT_LOG_DIR` 写入 `muxrt.jsonl`，仅配置 `EDGE_LOG_DIR` 时沿用旧日志命名。全机启动锁、固定额度租约和 ABI 1 快照标识保持跨版本兼容，以便新旧进程共享同一本资源账。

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

## 流式输出

多步插件可以在已提交的步骤中用 `delta` 返回一条非空 JSON 更新。插件定义开启条件和数据结构。调度器按照请求 ID 转发更新，保留会话和回复通道。收到 `input_boundary` 时优先进入等待输入状态，收到 `output` 时优先完成请求。已取消和超时的请求丢弃迟到的更新，已经交付的内容无法撤回。

`muxrt run` 和 Unix 套接字服务每次交付一行 `{"id":"s","delta":...}`。客户端按 ID 分流，持续读取到 `ok`、`error` 或 `await_input`。增量数据不进入完成日志。Rust SDK 通过 `Progress.delta` 读取更新。手工构造 `Progress` 的 Rust 调用方需为该字段赋值，默认用 `None`。旧版 JSON 帧允许省略该字段。单次响应的 HTTP 适配器消费中间更新，只向调用方返回最终结果或输入边界。

内置文本插件通过 [生成请求示例](first-chat.md#use-the-scheduler) 中的 `input.stream` 开启逐 token 推送。其他插件可以提供不同的内容，例如已完成的图像块。流式更新没有断线重放保证。

## 离线 SDK 与本机 HTTP

只嵌入单应用执行器时，可使用 `cargo build --release -p muxrt --no-default-features --lib`。依赖该 crate 的应用设置 `default-features = false` 即可独立编译 SDK。已有脚本可以继续使用 `edge` 命令。默认构建启用 `scheduler`，同时提供 `muxrt serve` 和 `muxrt run`。

单应用可直接使用 Rust `muxrt::Executor` 装载计划。多应用通过同一个 `muxrt serve` 进程共享设备预算。可选的 HTTP 网关监听 `127.0.0.1`，按协议加载适配器，模型仍由 Rust 服务按需启动。网关运行依赖 Python 与 aiohttp，官方客户端仅用于调用和复测。

先启动调度服务，`runs/catalog.json` 换成本机目录工具生成的部署清单。

```bash
cargo build --release --locked --bin muxrt
target/release/muxrt serve runs/catalog.json /tmp/muxrt.sock
```

在另一个终端启动 HTTP 接入。首次安装依赖后即可离线运行。

```bash
python3 -m venv .venv-http
.venv-http/bin/python -m pip install 'aiohttp>=3.9,<4'
.venv-http/bin/python src/products/muxrt/tools/http_api.py /tmp/muxrt.sock --port 8080
```

| HTTP 路径 | 当前已实现的行为 |
|---|---|
| `GET /v1/models` | 从正在运行的服务汇总兼容计划的逻辑模型 ID。查询时各模型可保持未加载。 |
| `POST /v1/chat/completions` | OpenAI 格式的单回复文本生成，支持多轮历史、历史函数调用与结果、生成上限、模型模板参数，以及 `temperature`、`top_p`、`seed`、`stop`（字符串或字符串数组）。 |
| `POST /v1/messages` | Anthropic 格式的非流式文本回复，支持顶层 system、文本块、已有 tool_use 和 tool_result 历史，以及 `temperature`、`top_k`、`top_p`、`stop_sequences`。命中停止串时返回 `stop_reason: "stop_sequence"` 和命中的 `stop_sequence`。 |
| `POST /v1/embeddings` | 单个字符串或文本数组，返回有序的浮点向量或 base64 编码的小端 float32。 |
| `POST /v1/audio/transcriptions` | multipart WAV 上传，指定 model、language、file，返回 JSON 转写。当前 Whisper 使用 16 kHz 单声道 PCM16，每句最长 30 秒。 |
| `GET /muxrt/v1/models` | 查询逻辑模型、任务与已发布的版本。 |
| `GET /muxrt/v1/resources`、`GET /muxrt/v1/instances`、`GET /muxrt/v1/observability` | 查询共享服务的资源额度与归属、实例状态及日志状态。 |
| `POST /muxrt/v1/relocate` | 传入 `id`、已驻留的目标计划 `target` 与暂存预算 `staging_mib`，在兼容安全点迁移会话。 |
| `POST /muxrt/v1/infer` | 提交原生任务，包括 Kev 决策、自定义任务、固定计划或设备、优先级和时限。 |
| `POST /muxrt/v1/input`、`POST /muxrt/v1/cancel` | 以 `{"id": "...", "chunk": {...}}` 追加输入，或以 `{"id": "..."}` 取消会话。 |

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.5-0.8B","messages":[{"role":"user","content":"只回答数字，六乘七是多少？"}],"temperature":0,"max_tokens":16}'
```

生成端点当前一次返回整条消息。采样字段原样转交模型插件，由插件校验；不支持的字段由插件返回 HTTP 400。省略 `temperature` 或设为 0 时为贪心解码。指定 `seed` 时，同一模型与同一输入得到相同回复。命中停止串时，回复截断在最早命中处之前，`finish_reason` 为 `stop`。工具历史按角色和调用 ID 转为模型消息，再由部署的 chat template 拼接。新工具选择、SSE 增量输出和多模态聊天仍待实现。文本 token 计数来自模型实际使用的模板输入和交付的输出 token，嵌入计数排除 batch 填充。HTTP 兼容范围按上表核对。[Chat Completions 协议](https://developers.openai.com/api/reference/resources/chat) · [Embeddings 协议](https://developers.openai.com/api/reference/resources/embeddings/methods/create) · [转写协议](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create) · [Messages 协议](https://platform.claude.com/docs/en/api/messages/create)

原生任务可以返回 `await_input`、会话 ID 和下一片输入的序号。应用用返回的 ID 追加输入或取消。单次请求的 OpenAI、Anthropic 接口遇到这种边界时会取消会话并返回 HTTP 422。

未指定原生请求 ID 时，网关为该调用分配唯一 ID。HTTP 客户端在等待期间断开，网关收到 Rust 服务的提交确认后会发出取消，正在执行的一步可在安全点结束。原生调用者指定 ID 时拥有会话生命周期，可跨连接追加输入和显式取消。断开一个连接后，其他客户端继续使用原有模型实例。

只启用某些协议时重复指定 `--protocol openai --protocol native`。仓库外可信模块通过 `--adapter /path/to/adapter.py` 加载；同 ID 替换内置协议。模块声明 `PLUGIN_ID`、`HTTP_ABI = 1`、`routes` 和 `error_response`。路由是 `(method, path, async_handler)`，处理器接收共享服务客户端和已解析的请求体。上传类端点可通过 `request_readers[(method, path)]` 声明读取方式。[仓库外替换测试](../tests/plugins/http_adapters.py) · [四模型 HTTP 回放](../replays/plugins/http_api.py)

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

Set `MUXRT_MEASURE_WORKER_STEPS=1` before starting a cooperative Python worker and request a trace to inspect its host-side execution time. A single tick reports `resources.worker_step_us`. Batched forwards and ticks report the same `worker_batch_us` interval on each successful row. Count that interval once per batch. Timing begins after parsing the command and ends before the final pool sample, response encoding and transport. Asynchronous device work can outlive this interval. Compare it to the service dispatch-to-finish time when diagnosing contention. The default leaves the timing clock disabled.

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

Set `MUXRT_COOPERATIVE_YIELD=1` when starting the shared service to enable an instance-local scheduling hint under the interactive policy. If a newly runnable request has higher priority or a nearer scheduling deadline at equal priority and every eligible route competes for the in-flight device, the service signals the worker. A participating speculative decoder checks the shared byte between completed verification rounds and can return its committed tokens before its original slice expires. The [native dense decoder](../extensions/dense-cuda/README.md#priority-handoff) can return a `prefill_layers` step with work measured in layers. This step carries no generated tokens. Its `cached_tokens` reflects the last completed token window and `completed_layers` identifies the resume point in the pending window. The subsequent `prefill` response accounts for the window's tokens once. A supported BF16 decode can similarly return `decode_layers` before publishing a token. The worker keeps its pending KV append and reports the generated token on the resumed `decode` step. The command deadline and fixed resource grant still apply. Workers without cooperative boundaries finish their current step normally. The default disables this hint. [Arrival, priority and device-routing regression](../tests/scheduler/arrival_yield.py)

### Batched worker inputs

For a newly admitted batch, the instance writes the ordered `requests` array from the scheduler-owned rows directly to its worker pipe. A profiling batch uses the same writer with inputs borrowed from the dummy case. `resident_grant_mib` carries the optional graph allocation. The host validates row identity in the reply and checks a live grant receipt before accepting the batch. An enabled journal records the request IDs. [Batch command](../src/platform/crates/host/src/worker/command.rs) · [Timing, memory and device replays](../replays/evidence/stage-composition/plugin-boundaries/worker-batch-frames/README.md)

### Optional single-call inference

A worker whose tasks always finish in one call may return `"stateless_infer": true` in its ABI 1 hello reply. For a new single request the host sends `{"op":"infer","request":...}` and expects the usual terminal progress with an output. The worker releases any temporary state by the time it replies, including on a rejected request. The host can reuse the request ID after rejection. Existing error kinds retain their meanings. A worker advertising step budgets can also receive `budget_ms`. Batches keep their own protocol. Session-oriented workers support `open` followed by `tick`. The native Intel classifier supports both entry points, including older hosts that always open a session.

A generic worker may resolve this capability when it activates a particular plan. Return `{"ok": <load report>, "stateless_infer": true}` on successful `load` when that runner completes a new request in one forward. The host and direct SDK use the same negotiation. Each load selects the current runner's mode. The package's nested load report is ordinary model data. The Python worker advertises the capability for its built-in callable adapter after binding, and retains the session protocol for cooperative runners with input, cancellation, checkpoint or yield boundaries. The one-command path returns the same terminal progress, timing, pool feedback and model-output errors as the callable adapter's session path. Single-row memory profiling and fixed-grant boundary checks use the activated runner's single-request protocol. A terminal runner must return an output in one call, even when the profiling case permits multiple steps. The profile cache version changes with this measurement path, so existing persistent profiles are measured again on first use.

### First cooperative turn

An ABI 1 worker can advertise `"open_tick": true` in the successful `hello` result. On a new cooperative request the host may then send `{"op":"open_tick","request":...}` with an optional `budget_ms`. The worker opens the session and executes exactly its first granted step. It returns the usual progress, including a terminal result, input boundary or committed work. An unfinished session belongs to the same instance and accepts subsequent commands under its original request ID. The command has one transport timeout.

Only opening the session can decline a route or report that a peer owns a session slot. On failure after opening, the worker cleans up the newly created state before replying. A duplicate request must preserve the existing session. On Linux, a worker can advertise `monotonic_clock` in its hello reply as the boot ID, a slash and the target of `/proc/self/ns/time`. A host in the same clock domain can include `deadline_monotonic_ns` with a combined command. Immediately before the tick the worker limits `budget_ms` to the remaining time until that CLOCK_MONOTONIC cutoff, floored at zero. A worker that also advertises `tick_deadline: true` can receive the same cutoff on a standalone `tick` when a competitor is waiting. This lets the worker account for time spent waiting to read the command. A plain slice starts at the tick. A missing or different clock identity keeps competing deadlines on the separate-command path. With `MUXRT_MEASURE_WORKER_STEPS=1`, a combined command reports its setup in `worker_open_us` or `worker_append_us` and its first step in `worker_step_us`. These are disjoint worker wall-clock intervals. The service records the entire command interval. [Session driver](../src/platform/python/runtime/task_worker.py) · [Budget and command-count regression](../tests/scheduler/step_budget.py)

### First cooperative batch

An ABI 1 worker can independently advertise `"open_tick_batch": true` in `hello`. A scheduler that has already admitted an initial step batch can send one command with `op` set to `open_tick_batch` and a nonempty `requests` array in dispatch order. Only workers advertising `batch_budget` receive the optional `budget_ms`. The slice starts at the first step. The native driver also advertises `open_tick_batch_deadline` when it can identify its Linux monotonic clock. With both opening capabilities, step and batch budget support and a matching clock domain, the host can include `deadline_monotonic_ns` in `open_tick_batch`. After all opens and immediately before invoking the callback, the worker clamps the shared slice to the remaining competitor allowance, floored at zero. An expired allowance still permits the ordinary progress attempt. Without this negotiation a competing deadline requires separate opens and a fresh budget calculation before `tick_batch`. Workers without `open_tick_batch` always use separate opens.

Request IDs must be unique in the command. Open each session once. Preserve existing sessions on an ID collision, report a row error and exclude refused opens from execution. Invoke the step batch callback once with the accepted sessions in order, skipping it if every open failed. Return one `id` and `ok` or `error` per original row in order and the ordinary optional `batch_report`. Keep unfinished sessions under their original IDs, including input boundaries. A failed callback retires its participants. This command shares one transport timeout and cannot request a resident grant.

### Cooperative turn after streaming input

An ABI 1 runner may advertise `"input_tick": true` alongside the successful `load` result. The Python session driver does this when the activated runner defines `input_tick = True`. Each load selects its own mode. Existing packages use the separate commands by default. A package author can qualify the combined turn against typical input sizes before enabling it. The service and SDK can then send the session ID, chunk and optional `budget_ms` in a single `input_tick` command. One successful response confirms acceptance and reports one granted step. If the append is rejected before acceptance, the worker returns `error_kind: input_rejected` and preserves the input boundary for a corrected chunk with the same sequence. A step failure after acceptance terminates that request. A lost connection leaves the input unconfirmed. The same optional clock negotiation applies after append. Workers with separate input and tick commands retain host-side budget sampling. [Stream API regression](../tests/runtime/stream_input_turn.py)

### Worker-local memory providers

A trusted device queue can set `worker_env.MUXRT_WORKER_MEMORY_PROVIDER` to an installed Python module. A static catalog can set the same variable in the worker plugin's `env`. The cooperative worker captures the selection at launch and imports that module on its first memory operation. Subsequent changes to the environment inside a loaded model leave that selection intact. An ABI 1 catalog that omits the setting uses the bundled CUDA implementation for a CUDA physical domain. A package-managed backend, including Intel NPU graph backing, may confirm its own fixed allocation during activation.

| Operation | Provider contract |
| --- | --- |
| Fixed pool preparation | `prepare_fixed_pool(domain, peak_mib, outside_pool_mib)` returns a process-local pool. Its `receipt()` reports physical backing. Its `oom(exc)` returns error fields for allocation failures and an empty mapping for unrelated exceptions. |
| Process memory measurement | `profile_memory(domain, reset)` reports the allocator and driver counters used by the host profiler. The host supplies the physical domain and controls the sampling points. |

The host selects the operation supported by its backing and profiling protocols. A provider override on a CUDA plan must honor that plan's allocator and measurement semantics. An external sampler's module identity participates in the calibration key. List additional installed helper modules that affect measurements in `memory_profile.python_modules`. A worker that only executes sessions never imports an allocator through this interface.


### Scheduling timestamps

A successful traced inference reply includes `request_accepted_us`, measured from the same monotonic origin as `trace[].dispatch_us` and `finish_us`. An appended stream chunk has its own `input_accepted_us` on the input turn. Compare a competing turn's dispatch with the relevant acceptance to distinguish work already in flight from work selected while the request was waiting. Timestamps with the same microsecond value do not establish order. These timestamps are local to one service lifetime.

When a traced worker turn receives a cooperative handoff request, `yield_requested_us` records the host clock immediately after the first successful write to that worker's hint page. A repeated signal during the same turn keeps the original timestamp. Batch members share the turn timestamp. The interval to `finish_us` includes pending device work and delivery of the receipt. A model's next poll can observe the flag after publication, or the turn can complete without polling again. The field is absent on turns without a recorded publication.
