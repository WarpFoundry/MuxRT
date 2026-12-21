# 模型包与插件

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

## External model packages

Pass a package directory containing `muxrt_model.json` directly to `src/products/muxrt/tools/catalog.py`. The catalog fingerprints its declared files. At launch MuxRT verifies and installs the release before starting the worker. A provider can expose a Python factory, a native worker or a standalone ABI 1 Python worker. For the latter, set `python_worker` on the target to a declared script and put its options in a `worker_options` object. Use `@release/...` for packaged assets. The script runs in the selected Python environment and can import sibling modules and the MuxRT worker SDK. A `native_worker` target may also carry a `worker_options` object; its keys are merged into the plan options, and platform-owned keys (`entry`, `revision`, `input_snapshot_codec`, `worker_timeout_ms`) take precedence.

To regenerate an older catalog from raw checkpoints, register its trusted external descriptor with `--catalog-adapter /path/to/adapter.py` or set `MUXRT_CATALOG_ADAPTERS` to a colon-separated list on Linux. These environment defaults apply only to raw checkpoints. Prepared packages can be deployed without a descriptor checkout. The optional reference source distribution is called `muxrt-model-packages`.

### Optional speculative decoding in a custom model

For Python model packages, choose a decoder in the device target. MuxRT constructs the target model once and binds the selected decoder in that worker process. The shared scheduler continues to see the same model tasks and ordinary cooperative steps. Each release can provide several named profiles and different draft files or budgets per profile.

The example shows the decoder-specific fields of a target profile. Include the ordinary target's model files and the decoder's source and weights in the profile's `files`. Set resident, session and workspace sizes for the combined model and decoder, and cover draft verification in the package's memory profile.

```json
{
  "profile": "draft",
  "speculative_decoding": {
    "source": "package",
    "entrypoint": "draft_adapter:bind",
    "options": {"max_draft_tokens": 4}
  },
  "plugin_warmups": {"speculative_decoding": {"prompt": [1, 2]}}
}
```

A packaged adapter resolves inside the verified model release. Use `"source": "installed"` to load a trusted independently installed Python module from this worker's interpreter. A plain profile omits both decoder fields and can select a `files` subset containing only the target. A named speculative profile activates only when selected. A package with one unnamed target explicitly declaring a decoder still runs that target directly. Select the desired profile in the deployment row, for example `{"path":"./model","profile":"plain"}`. Custom native workers can expose the same plain and accelerated profiles with their own executable entrypoints.

The entrypoint signature is `bind(target, context, options)`. It receives the live model returned by the release factory, its existing device context and the decoder's options. Return a model implementing the package's declared tasks and cooperative hooks. For a multi-task model, preserve ordinary tasks and delegate model-owned lifecycle, batching and memory hooks as applicable. Register a `plugin_warmups["speculative_decoding"](config)` function on the result. Its `ready` receipt follows an actual proposal, target verification and commit through the selected implementation. MuxRT runs this probe before admitting requests.

A release factory or a bound stage can call
`context["register_plugin_warmup"](plugin_id, callback)` while constructing the
instance. Declare that ID in the target's `plugin_warmups` table. MuxRT calls
the callback with its declared configuration and checks its readiness receipt
before serving requests. The instance owns these callbacks, so an outer task
runner can wrap a prepared target without forwarding its startup hooks.
Existing runners may expose their own `plugin_warmups` mapping. Each declared
ID has exactly one owner across both registration mechanisms.
[SDK and service example](../tests/plugins/stage_entrypoints.py) ·
[Measured FP8 prefill preparation](../replays/evidence/stage-composition/plugin-boundaries/prefill-readiness/README.md)


An iteration can propose a sequence or tree, call the package's matching target verification kernel, and commit the verified path before yielding at a scheduler safe point. Keep transient state in that session. For a hybrid target, restoring KV length can also require restoring recurrent state and convolution tails at the accepted position. A correction or bonus token pending its next target forward must be consumed exactly once. Learned heads, target activation taps, topology, fused kernels and graph capture belong in the compatible target/decoder pair. `step_with_budget(state, budget_ms)` can bound the next round using the model's own measured costs and acceptance. Benchmark plain and accelerated profiles under their actual declared grants.

For linear greedy verification with host-visible token IDs, `plugins.llm.decoding.verification.greedy_commit(proposals, target_ids, remaining, stop_ids)` returns the emitted tokens and accepted draft length. Previously published packages can keep importing this function from `runtime.speculation`. Supply one target prediction per proposal and the extra bonus prediction. Implementations with device-resident tokens can implement this rule in a fused operation; trees and sampled decoding supply their own acceptance rule. The executable regression fixture exercises a forced mismatch, cache truncation, independent installation and a failing startup probe. [Regression](../tests/plugins/speculative_package.py)

### Package-selected task execution

A Python package target can declare an optional task runner. For example, a model factory can return a loaded encoder while a runner owns chunk ordering, session state and output formatting.

```json
"task_runner": {
  "entrypoint": "audio.streaming:bind",
  "options": {"frames_per_chunk": 32}
}
```

The worker calls `bind(model, context, options)` once at startup. Return a callable for one-shot inference or an object with `open` and `step` for cooperative execution. Expose the warmup, fixed-memory, checkpoint and batch callbacks that the target plan declares. A package-local module must be listed in the target files. Use `"source": "installed"` for a trusted adapter installed in the worker environment. If a speculative decoder is configured it binds to the runner's result. Existing factories can continue to supply the complete runner directly. Native and standalone process packages implement their task loop inside their own worker.

A streaming runner can set `input_tick = True` on the object returned by its factory or outer adapter. The service and offline SDK then have the option to append a chunk and run one step in a single worker command. Qualify this choice with the release's real input sizes and arrival pattern. An omitted flag keeps the two commands separate. The dispatcher retains ownership of deadlines, and the runner retains ownership of input acceptance and session state. [Input turn protocol](interfaces.md#cooperative-turn-after-streaming-input)


A Python package factory and its release-local adapters share one import
namespace. They can exchange a state class imported from a sibling module
with normal Python type identity. Separate release directories can use the
same module names. An adapter marked `source: installed` uses the worker
interpreter's installed module. The worker resolves these entrypoints at load
time. [Release imports](../src/platform/python/runtime/release_modules.py) · [Factory and adapter regression](../tests/plugins/task_runner.py)

## 接入设备插件

可信设备插件使用 `PLUGIN_ID` 和 `DEVICE_ABI = 1` 注册。仓库内入口为 `src/plugins/devices/<目录>/device_plugin.py`，也可以用 `src/products/muxrt/tools/catalog.py --device-plugin /绝对路径/device_plugin.py` 加载独立包。外部同 ID 入口覆盖内置实现；`--disable-device-plugin ID` 可关闭某个提供方。插件的 `probe()` 返回一次发现结果：

```python
{"domains": {}, "compute": {"demo:0": {
    "ready": True, "memory_domains": ["cpu:0"], "features": ["demo-abi-v1"]
}}}
```

示例队列与宿主共享已注册的主存。只有提供独立物理内存池的插件才在 `domains` 中发布该域的容量（MiB）。不可用的设备报告 `ready=False` 及 `reason`。可选的 `plans(model_dir, options, ready_queues, repo_root)` 返回工作进程映射和模型计划列表，或以 `None` 表示不支持该模型。这些计划可以和既有架构适配器产生的计划并存。使用 `--device QUEUE` 限定生成的计划，服务和 SDK 使用同一份清单。旧版清单沿用原来的计算设备与内存域对应关系。

设备插件可在发现结果中通过 `compute_probe` 返回 `program`、`args` 和可选的 `env`。服务启用 `live_probe` 后，按提供方独立执行命令，每次完成后间隔一秒，单次命令限时两秒。标准输出是该提供方全部受监测队列的 JSON 对象，例如 `{"npu:0000:00:0b.0":{"ready":false,"reason":"device offline"}}`。目录生成器记录发现时有可用设备和内存域的队列。CUDA 插件查询物理 GPU UUID，Intel NPU 插件检查加速器节点并调用原生设备探针。计算队列状态和 RAM、VRAM 余量分别采样。

查询 `{"resources":true}`，在 `compute_devices` 下读取队列的 `probe_state`、`ready` 和 `reason`。

| 队列状态 | 共享服务行为 |
|---|---|
| `pending` | 等待首次采样；请求可排队、取消或到期，首次派发及预热等待确认 |
| `ready` | 按任务、输入、资源等条件正常准入 |
| `unconfirmed` | 命令超时、执行失败或返回无法解析的报告。暂停该队列上的推理，在已有会话的安全点保留状态，支持取消。采样恢复后可续算 |
| `unavailable` | 提供方明确报告队列不可用，或成功的清单中已无该队列。旧实例在当前命令结束后回收。等待中的自动请求可以使用其他兼容计划，恢复后重新装载 |

直接加载指定计划的 SDK 会在创建实例时访问设备。上述周期监测由共享调度服务执行。新增设备或模型目标需重新生成部署目录。

模型包目标含 `provider_options` 时，目录生成器调用该设备插件的 `bind_package(queue, target, release)`。其中 `queue["id"]` 为该物理计算队列的标识。插件核对可用队列和制品格式，返回 `(工作进程 ID, 启动命令配置, 计划 options)`。第四项可选，填写设备制品要求的 `input_equals` 字典。第五项是其中允许省略的字段路径列表；模型包和设备都声明约束时，仅在双方都允许时接受缺省。目录工具将其与模型目标声明的条件合并，同一位置的值冲突时报告该设备候选无法绑定。其中 `release` 包含包内文件名、来源和摘要；用 `@release/文件名` 访问校验后安装的制品。目标的常驻、会话、工作区和版本仍由通用目录逻辑生成。设备插件可以报告某一目标不兼容，其他设备继续生成计划。包中显式声明的提供方优先于同目录内该提供方的独立清单。

设备插件也可返回 `(None, None, options)`，沿用通用模型包工作进程和用户选择的 Python 解释器。`options["package_context"]` 指向该设备插件的入口文件，其中的 `load_context(plan)` 在当前模型进程中构造运行资源，并通过 `context["provider"]` 交给包的 `load_model`。这让厂商图提交和包内控制流可以独立演进。

已实现 Linux 主机、CUDA、Intel 集成 NPU 的目录发现入口。Intel 插件独立装载预编译图、分配主存张量并通过 Level Zero 提交 NPU 命令。Linux 主存和 CUDA 显存各有独立的运行期采样命令。Intel 集成 NPU 的分配计入已注册的主存域。仓库外设备插件可使用相对导入并发布自己的执行进程，复现命令为 `python3 -m tests.plugins.device_plugins`（先构建 release 的二进制和 examples）。[外部插件协议回归与本机硬件清单](../replays/evidence/device-plugins.json)

设备提供方可以在 `probe()` 的发现结果中加入 `memory_probe`。其格式与其他受信启动命令相同，包含 `program` 和可选的 `args`、`env`。目录工具将该命令绑定到本提供方注册的物理内存域。每次采样运行一次命令，标准输出为 JSON 对象，例如 `{"vram:card0":3840}`，单位为 MiB。共享域由注册该域的提供方统一采样。第三方设备仅使用主存时，直接声明自己的队列引用 `cpu:0` 即可。

共享服务在独立线程中分别运行采样命令，每次结束约 1 秒后再取样，使用 GNU coreutils 的 `timeout` 将单次执行限为 2 秒。某域缺失时只暂停该域有新增额度的派发；整个命令失败时，其负责的域均暂停。已有请求可取消，健康设备继续运行。下次成功取样自动恢复授额。查看 `resources.domains[域名]` 的 `probe_provider`、`probe_state`、`probe_error` 和 `probe_age_ms` 可定位原因。采样命令所在目录为清单目录。旧清单未声明 `memory_probes` 时沿用原有主存和 CUDA 探测；`live_probe=false` 只启用配置预算。[外部显存占用回放](../replays/evidence/small-gpu/device-headroom.json)

### 部署 Intel NPU 插件

Linux 需要可读取和写入的 Intel NPU 节点、Level Zero loader 和 Intel NPU 用户态驱动。构建工具使用 C++17、Level Zero 核心和 Intel graph extension 头文件、nlohmann/json 及 OpenSSL libcrypto。发行版将这些依赖装在系统路径时，运行 `python3 src/products/muxrt/tools/build_intel_npu.py` 即可。也可传入提取到本地目录的 SDK，并为插件单独指定库路径。在线 worker 直接读取已经编译的 Intel 原生图。[低层驱动](https://github.com/intel/linux-npu-driver) · [图扩展接口](https://github.com/intel/level-zero-npu-extensions/blob/main/ze_graph_ext.h)

模型目录中放置图文件和 `intel-npu.json`。清单声明任务、目标 PCI ID、最低图扩展版本、制品 SHA-256、每个命名输入输出的形状与精度，以及共享主存中的常驻、会话和工作区预算。当前 worker 接受固定形状的连续张量，端口类型支持 `fp32`、`int8`、`uint8`、`int16`、`uint16`、`int32` 与 `uint32`，支持 NCHW、CHW、NC、HW 和 C 布局。请求的 `input.tensors` 以端口名为键，每个值包含 `shape`、`dtype` 和按该布局展平的 `values`。原有 FP32 输入允许省略 `dtype`。整数请求须声明类型，元素须为该类型范围内的 JSON 整数。返回的整数张量带有 `dtype`，可直接用作同类型图的输入。任务适配层负责将领域输入转换为这些张量。增加兼容图使用同一清单格式。[本机验证过的模型清单](../replays/evidence/intel-npu/intel-npu.json)

下例中 `NPU_FIXTURE` 是存放验证制品的目录：`sysroot` 为提取的 SDK，`mnist-12` 保存原始 ONNX 模型和官方输入输出。`MODELS` 是存放模型权重的目录，`MODEL_PYTHON` 是能加载 Qwen 模型依赖的解释器。以下命令从仓库根目录执行，需要当前运行账户具有设备权限。测试读取官方样本时使用 Python 的 `onnx` 包。本机隔离的测试依赖位于 `$fixture/test-python`。

```bash
fixture="$(realpath "$NPU_FIXTURE")"
python3 src/products/muxrt/tools/build_intel_npu.py --sysroot "$fixture/sysroot"
export MUXRT_INTEL_NPU_LIBRARY_PATH="$fixture/sysroot/usr/lib/x86_64-linux-gnu"
python3 src/products/muxrt/tools/catalog.py --legacy-elastic "$fixture/mnist-12" "$MODELS/Qwen3.5-0.8B" \
  --python "$MODEL_PYTHON" > "$fixture/dual.json"
PYTHONPATH="$fixture/test-python" python3 -m replays.plugins.intel_npu "$fixture/dual.json" "$fixture/mnist-12"
PYTHONPATH="$fixture/test-python" python3 -m replays.integration.intel_npu_admission "$fixture/dual.json" "$fixture/mnist-12"
```

只部署 NPU 时可在生成目录时指定 `--device npu:0000:00:0b.0`。运行多设备服务时纳入各自的计划，通过请求的 `devices` 或 `plan` 固定执行设备。可用 `MUXRT_INTEL_NPU_WORKER` 替换 worker 路径，或用 `--disable-device-plugin intel-npu` 禁用整个后端。运行期无需修改调度器。

多步模型可以在 Intel NPU 目标的 `provider_options.graphs` 中按名称登记多张图。每项沿用单图的 `blob`、`ports`、`pci_ids` 和 `min_graph_version`，对应图文件列入该目标的制品。目录生成器按设备校验每张图。应用传给模型的输入由包定义；内部图端口属于模型实现。

在 `load_model(context)` 中，从 `context["provider"]["graphs"]` 取出可调用的图。例如一次去噪可调用 `graphs[name]({"latent": state.latent})["updated"]`。输入支持与端口类型一致的连续本机字节序缓冲区。默认输出是该次调用独有的平坦 Python `array`，FP32 使用 `f`，8、16、32 位有符号整数依次使用 `b/h/i`，无符号使用 `B/H/I`。每次调用等待设备完成，包作者可在图结束后返回调度安全点、保存状态或等待用户输入。图的执行走本项目的 Level Zero 后端。构建脚本同时生成 `build/muxrt_npu.so`，可用 `MUXRT_INTEL_NPU_GRAPH_LIBRARY` 指定安装路径。

包可以用 `graph(inputs, outputs={"updated": state.latent})` 把指定输出写回已有的可写连续缓冲。返回映射保留所给缓冲的对象身份，其余输出照常分配。输入与输出可复用同一块数据，多个输出的写入区域必须互不重叠。`graph.staging_bytes(inputs, outputs=...)` 给出该绑定在 Python 侧额外分配的张量数据字节，由新建输出数组产生。连续的只读输入会在同步提交期间借用其原始地址。计算工作区预算时另计包内临时分配与调用开销。普通调用使用图实例绑定的设备可见端口，在设备完成后将结果复制到调用方的输出缓冲。

相邻两张 NPU 图交换同类型、同形状的中间结果时，模型包可借用生产图的输出端口。下例中 `hidden` 只持有端口句柄，消费图将其复制到自己的已绑定输入端口。两图各自持有命令列表和内存预算。

```python
hidden = encoder({"x": source}, borrow_outputs=("hidden",))["hidden"]
result = head({"hidden": hidden}, outputs={"scores": scores})["scores"]
```

生产图的下一次原生提交会使旧句柄过期。若状态需要跨调度安全点保存，可在让出执行前调用 `hidden.copy()` 得到会话自有数组，并把这份分配计入会话预算。`graph.staging_bytes(..., borrow_outputs=...)` 使用与实际调用相同的绑定方式，`graph.copy_bytes()` 返回该图原生适配器累计执行的输入、输出复制字节。更新原生库后可用这两个接口核对执行路径。[真机对照与复验命令](acceptance.md#npu-图间传递与共享主存准入)

每张图加载一次，活跃会话共用已加载的图并各自持有输出。在共享主存域 `cpu:0` 为图文件、已绑定的设备可见端口、驱动和包自身开销预留常驻额度；每个会话的中间结果按会话预算计。插件会在创建设备图之前核对图文件和端口的字节数下界，可从 `context["provider"]["storage"]` 读取这两项。驱动分配和进程 RSS 另行观测。[三步去噪包](../tests/fixtures/npu_denoiser/sampler.py) · [同版本 GPU 与 NPU 的迁移记录](../replays/evidence/intel-npu/cooperative-denoiser.json)

## 接入不同架构

调度器只处理清单声明的任务、资源域、工作区和安全点。插件可以在一次调用返回结果，也可以反复请求输入、在不同阶段使用不同工作单位。执行器通过 `input_boundary.update` 返回可修订结果，通过 `output` 结束会话；`phase` 和 `work.unit` 的取值由插件决定。对存在输入上限或分块需求的模型，可声明 `context` 和 `chunk`。

仓库外的架构可用自己的 worker 程序实现 ABI，也可以复用 Python 会话驱动。下面的示例使用标量递归网络；输入是传感器观测值，输出是状态估计。可将整个示例目录移到仓库外运行。

```bash
mkdir -p runs
python src/products/muxrt/tools/catalog.py --legacy-elastic src/products/muxrt/examples/recurrent_sensor --catalog-adapter src/products/muxrt/examples/recurrent_sensor/adapter.py > runs/sensor.json
cargo build --release --example stream_input --locked
target/release/examples/stream_input runs/sensor.json recurrent_sensor@cpu <<'JSONL'
{"id":"monitor","task":"filter","input":{"initial":0.2}}
{"sequence":0,"data":{"observations":[0.1,0.7]}}
{"sequence":1,"end":true,"data":{"observations":[-0.3]}}
JSONL
```

`--catalog-adapter` 可以重复提供。可信 Python 模块的 `describe(folder, options, devices, features, root)` 检查本架构所需的制品，识别成功时返回 worker 映射和候选计划列表，返回 `None` 则交给下一适配器。插件可用相对导入组织多个文件。采用公共会话驱动时，`load(plan)` 返回后端，`open(task, input)` 创建状态，`step(state)` 推进一步。需要增量输入的状态实现 `append(chunk)`，需要显式释放设备资源的状态可实现 `close()`。提交 `input_boundary` 后调度器保留会话额度，释放本步工作区，直到收到下一块输入、取消或超时。[外部架构示例](../src/products/muxrt/examples/recurrent_sensor/adapter.py) · [服务与 SDK 对照回归](../replays/integration/external_architecture.py)

#### 首步工作量

模型包可在目标声明中给每个任务配置 `open_batch_work`。原生执行计划支持单次前向 `batch` 和可步进的 `open_batch`，Python 目录生成工具支持单次前向。以下目标片段让同一批最多处理 6 个补齐后的帧。

```json
{
  "batch": {"read": 4},
  "open_batch_work": {
    "read": {"pointer": "/frames", "limit": 6, "padded": true}
  }
}
```

三个字段均必填。`pointer` 是相对单行输入的 JSON Pointer，空字符串指向整个输入。工作量取数组元素数。`limit` 是正的 64 位无符号整数。`padded` 为真时按最长行乘以批宽计算，为假时将行长求和。

调度器先执行已有的批宽和扩批规则，再按排队顺序取符合上限的最长前缀，最终仍受资源和时间准入限制。对于长度 2、4、1、1，示例配置依次执行单行 2、单行 4、双行 1 和 1。关闭补齐后可以将 2 和 4 合并。缺失、非数组、空数组或单行超出上限时该行单独执行。该字段只约束调度器的合批决定，插件仍须验证单行输入并为工作区申报安全上限。未声明时保留原有行为。

#### 首步估时与计划选择

声明 `open_batch_work` 的计划复用同一个数组选择器估计执行耗时。调度器按计划、任务和批宽记录热态成功执行的成本，数组长度分为 1、2–3、4–7、8–15 等区间。紧凑布局按批内各区间的行数匹配样本，顺序不影响估时。补齐布局按最长一行所在的区间匹配。首步与续跑样本分开。耗时表不保存输入内容。未声明规则的计划沿用原有估时方式。

交互策略对每个候选计划分别读取输入长度，结合加载成本、资源和时限选路。已测量的精确执行档位优先。同一长度区间内缺少相应批宽样本时可从较小批宽外推。紧凑混合批次还可累加各组估计。没有可用估计时沿用计划声明的 `step_ms`。调度器不会为收集样本额外执行推理。部署者可用指定计划的请求预热各条路径，再让常规请求自动选路。启用 `trace` 可核对实际选择的 `plan`、预计耗时 `estimated_step_ms` 和观测耗时 `ms`。

#### 下一步工作量

连续步进时，模型可在带有 `batch_key` 的回执中附上 `"telemetry":{"next_batch_work":{"units":4,"limit":16}}`。这里的 4 表示本会话下一步的工作量，16 表示本会话可接受的整批上限。`work` 仍记录已完成的工作。同一个键下的单位由模型统一定义，例如 token 或音频帧。两个值均为正的 64 位无符号整数，且 `units <= limit`。每次回执重新声明，字段无效时下一步单独执行。

当计算需要把各行补齐到批内最大长度时，改用 `padded_limit`。例如原生插件可在 `Session::step()` 的进度回执中写入

```cpp
result["batch_key"] = "frames";
result["telemetry"]["next_batch_work"] = {{"units", frames}, {"padded_limit", 6}};
```

此时批工作量为最长行的 `units` 乘以批宽。若设备要求按固定倍数对齐，插件先将每行长度向上取整后再上报。输入依次为 2、4、1 时，使用 `limit` 可以选 2 和 4，使用 `padded_limit` 则选 2 和 1。两种上限只能声明一种。相同兼容键下，两种布局分别组批、分别估时。只支持 `limit` 的旧版组批器会把缺少它的新提示视为无效，单独执行该行。此接口只作用于下一次续跑，首步合批由目标声明控制。

调度器按排队顺序尝试加入同组会话，要求总量不超过所有已选会话上限的最小值。放不下的会话保留原排队位置，后续较小的会话仍可加入。未声明工作量的会话只与同样未声明的会话合批。批宽、内存和时间准入继续生效。该提示只约束合批，模型仍须保证单步可执行并申报资源需求。

原生 C++ 模型驱动在 `hello` 中声明 `open_tick` 和 `open_tick_batch`。宿主可将打开会话与第一次步进合为一条命令。模型仍实现原来的 `Model::open`、`Session::step` 和可选的 `StepBatch`。批内打开失败的请求保留原位置并返回错误，其他请求正常执行。详见[首次合批协议](interfaces.md#first-cooperative-batch)。

连续步进批次可通过 ABI 1 的 `hello.batch_budget=true` 接收 `tick_batch.budget_ms`。整批共享一次协作预算，取单步时间片与剩余合批窗口中较小者。已协商相同单调时钟及 `tick_deadline` 的 worker 还会收到窗口截止时间。Python 的 `step_batch_with_budget(states, budget_ms)` 和原生的 `StepBatch::step_batch_with_budget(sessions, ms)` 可按预算选择安全点。未实现该方法或本轮无预算时沿用 `step_batch`。旧 worker 无需接收新增字段。一次性终结的 `batch` 继续只做派发前选宽。

支持连续合批的插件可在 `step_batch` 中按任务声明上限，在本步结果的 `batch_key` 中标明下一步兼容的形状或阶段。调度器只对同一实例、任务、优先级及兼容键的就绪会话组批。公共驱动将各会话状态交给后端的 `step_batch(states)`，按原顺序接收每条会话自己的结果。示例的 `filter-series` 以观测值更新递归状态，验证了不同长度序列可在同批中独立结束。已有文本插件可以继续使用 `decode_batch` 和 `decode_batch_ready`。兼容层将旧回执映射到独立的无键组，模型包可自由选择任何字符串作为兼容键。

### 合批的内存与时间预算

计划可声明 `batch_work_mib` 数组，第 1 项对应一行，第 2 项对应两行，依次类推。每项包含与 `work_mib` 相同的全部物理内存域，给出该宽度下任何可执行步骤的临时工作区上限，单位 MiB。各域额度随宽度单调递增，未列出的宽度沿用 `work_mib`。例如某编码器计划在 GPU 上允许最多四行，四档工作区可分别填写 8、12、17、22 MiB。调度器保留各活跃会话的独立额度，同时为整批计一次工作区。每轮根据逻辑账本和探测到的可用内存决定能加入多少行。

单会话可通过目录工具 `--step-slice-ms 30` 或清单顶层 `step_slice_ms` 设置每步软时间预算，单位为毫秒，取正整数。直连 SDK 使用该值，共享服务还会为同一计算队列上有时限、调度优先级不低于当前请求的工作预留时间。即便未配置固定时间片，同队列请求的剩余时限也可触发预算。装载和打开会话消耗的时间会从竞争请求的剩余窗口扣除。独立设备上的时限请求可以同时执行。

评分任务的分块方式由模型插件负责。Kev 在同一执行计划上按 `chunk` 对预填充分块，最后一块取剩余输入长度。页额度不足时，它先请求接下来一整块需要的容量。这样，相同输入的分数不会随同机请求的到达顺序改变。调度器可以在块间让路，单块计算可能超过时间片。生成任务仍可根据软预算选择块长。一次调度若先补充缓存额度或重建常驻对象，执行器会在后续模型步开始时传入剩余的竞争时间。

工作进程在 `hello` 中声明 `step_budget: true` 后，单会话 `tick` 可收到可选的 `budget_ms`。Python 模型可实现 `step_with_budget(state, budget_ms)`，原生 C++ 会话可实现 `step_with_budget(double milliseconds)`。模型根据工作单位和安全点决定能推进多少，窗口为零时仍可执行最小的可推进单元。未提供相应钩子的普通前向继续使用 `step`。Qwen 插件从最近一次预填充的块长和耗时估算下一块，最大块长由 `--chunk` 指定，同一步的分页 KV 空间检查采用选定块长。时间预算在每次派发前更新，已提交的设备工作运行至其安全点。自行组合 Rust 调度器与执行器时，先用 `coalesce` 确定本次派发，再将 `Dispatcher::step_budget(&action)` 的返回值传入 `Instance::process_with_budget`。启用工作进程调试日志可在 `worker_command` 的 `budget_ms` 中查看实际发送的值。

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

## 插件与分发

| 入口 | 接口和状态 |
|---|---|
| `src/platform/crates/contracts`、`src/platform/crates/dispatch` | 模型计划、任务能力和硬件约束；队列、物理资源账本与可替换调度策略 |
| `src/platform/crates/host` | 嵌入式 Rust SDK、本机服务、实例生命周期、独立 worker 通信、按摘要缓存的制品 |
| External Qwen model package and native block | 自研混合注意力与递归前向、分层放置、按张量驻留与传输、每会话的状态、语言／决策头 |
| `src/plugins/llm/decoding` | 可选草稿模块。计划中 `options.draft.path` 指向插件文件，目标端验证并提交接受的前缀 |
| `src/plugins/devices` | 实例本地 CUDA 图缓存。用 `options.cuda_graph_buckets=[1,2,4]` 开启常驻词表投影的捕获与重放 |
| `src/plugins/common/memory` | 可选 n-gram 记忆。模型须提供 `muxrt-ngram-gate-v1` 描述、词表映射、表和学习投影。由 `options.engram` 指定 |

worker 的 ABI 1 以 JSONL 提供 `hello/load/open/tick/cancel/unload`。支持批终结任务的插件可在计划中声明 `batch` 并实现 `batch` 操作。支持连续解码的实例还提供 `tick_batch`。支持迁移的插件还提供 `export/restore`。同一实例共享模型权重，不同会话分别持有 KV 与递归状态。设备后端的 ABI、驱动和架构能力由清单的 `features/requires` 匹配。CLI 可只加载 CPU 示例插件。

`src/products/muxrt/tools/publish.py OBJECT_DIR URL ROLE=FILE ...` 为权重、tokenizer、运行时或算子分别生成 SHA-256 对象。将返回的映射放进可信计划的 `release`，通过 `@release/相对路径` 引用各角色。首次使用从源拉取并校验，完整版本原子就绪，实例绑定该版本。相同对象可复用，切回旧清单可回退。缓存位置由 `MUXRT_CACHE` 指定。仓库的分发测试使用本机 HTTP 服务，并验证了断网重启与摘要错误。

多个 SDK 进程和共享服务可使用同一个本地 `MUXRT_CACHE`。冷启动按 SHA-256 和可执行权限合并重复下载，其他内容可同时安装。首次获取者边写入边校验，只有校验通过的文件才进入对象缓存。首次获取失败后，等待方可用自己清单里的来源重试。同一对象下次安装时会清理进程意外退出留下的半成品。

HTTP(S) 默认给连接阶段 30 秒，传输速率持续低于每秒 1 字节达 30 秒也会退出。设备部署可用 `MUXRT_FETCH_STALL_SECS`（正整数秒）设置这两个时间窗口。持续取得数据的大权重可以超过该时长。这个设置只影响远程制品获取，模型进程的命令时限由设备计划配置。[并发安装与失败接续的实测](../replays/evidence/intel-npu/concurrent-install.json)

共享服务在准备 `release` 期间报告 `instances[计划 ID].state = "installing"`。制品下载、摘要校验和发布在独立线程执行，这时请求仍可取消或按排队时限到期。下载结束后记录 `lifecycle.artifacts.elapsed_ms`，调度器再按当前预算决定是否驱逐其他实例、加载进程和执行预热。业务请求全部离开后，已经开始的安装可完成并保存在磁盘；预热清单仍按部署方的显式要求执行。直连 Rust SDK 的 `Executor::load` 自动完成安装，应用也可用 `muxrt::prepare_release(&plan, catalog_root)` 提前准备磁盘制品。[同一 NPU 的冷安装与热请求](../replays/evidence/intel-npu/staged-activation.json)

### CUDA Graph 的显存额度和回收

Qwen 的词表投影支持按行数捕获。部署方可以在计划的 `options` 中同时设置 `"cuda_graph_buckets": [1, 4]` 和 `"cuda_graph_bucket_mib": {"1": 3, "4": 24}`。数值是为每个桶留出的常驻 MiB，按目标卡和实际权重校准。显式分配的合计必须放得进该计划在权重额度和缓存池额度之外的 GPU 常驻空间。只配置桶列表的旧计划仍可运行。

显式额度为零、缺少该桶额度或输入输出张量的最低成本已超额时，执行器直接用普通投影。首次捕获还会量出静态输入和图私有池实际占用；若超出该桶额度，就释放这次捕获并继续普通计算。首次探测仍需要工作区预算。用请求的 `trace` 查看 `cuda_graph_buckets` 中的行数、重放次数、捕获耗时、私有池和合计字节数。图使用的常驻权重单独计费。

另一个模型争用 GPU 时，设备插件可以在安全点回收图，保留词表权重和会话。调度器按实例确认返还的整 MiB 记账。设置了每桶额度的实例，在同一形状再次至少两次需要投影、且距回收已超过该桶上次捕获耗时后，可以申请恢复。调度器为当前步和重新授予的额度计账，还会预留同额度的空闲余量，并检查相关交互请求的时间预算。容量不足时继续普通投影。旧计划只有桶列表时，回收后在下次装载时恢复图。[初次回收](acceptance.md#cuda-图桶与同卡模型的显存借用) · [原实例重新授额实测](acceptance.md#运行中恢复可选常驻对象)

## 接收外部制品

部署清单引用已经产出的模型权重、算子及执行计划。引擎校验制品、选择兼容后端、调度资源并运行推理。质量约束使用制品发布方提供的测量记录。加载 Qwen 本地变体时可向 `src/products/muxrt/tools/catalog.py` 传入 `--variant 制品目录`。同一份外部制品可以反复加载和比较运行时性能。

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

## 通用模型包

原生 HTTP 和离线 SDK 通过 JSON 传递模型数据。有限的双精度浮点数可以精确往返。Python 模型应把输出张量转换成任务约定的 JSON 值。若某条结果包含 NaN、无穷大或原始张量，驱动按请求返回 `model_output_error`。原生 HTTP 返回 500，Rust 调用方可向下转换为 `muxrt::RequestFailure` 并匹配 `ModelOutput`。同批的其他请求可继续完成。[真机验证与解析成本](acceptance.md#模型输出的精度与逐请求错误隔离)

模型作者可在 `muxrt_model.py` 中声明字典 `MUXRT_MODEL` 和装载函数 `load_model`，也可在包根目录提供独立清单 `muxrt_model.json`，指向已有 Python 模块的装载函数或随包提供的原生工作进程。两种形式均声明 ABI、任务、随包文件及各目标设备的内存预算。目录生成器读取声明、计算文件摘要，从设备插件返回的队列选择目标。代码在获准启动的实例进程中执行。多个模型可以有相同任务名，调用方可固定计划或按模型与设备路由。调度器无需登记新架构或量化方法。以扩散模型为例，包内可以完成整次采样，只交付一次前向结果；需要和其他任务交错运行时，同一算法可以在每个去噪步结束后交回执行权。两种接法都由模型代码解释相同的压缩权重。[SDK 与服务的输出对照](../replays/evidence/small-gpu/manifest-model.json)

交互策略从满足任务、版本、质量和设备条件的计划中选路。用 `{"instances":true}` 查询每个计划的 `artifact_availability`。取值 `installed` 表示版本已安装，`local` 表示可以从本机文件或缓存对象组装，`download` 表示还需要下载，`unavailable` 表示本地来源缺失或摘要无效，`unmanaged` 表示没有引擎托管的制品。探测只读取文件系统元数据，安装负责校验。冷计划可在设备目标声明 `fetch_ms`，表示取得缺失制品预计需要的毫秒数。交互策略将它计入装载和执行耗时。耗时未知时优先考虑可在本机准备的计划。兼容计划正在准备制品时，服务也会检查排队请求的替代计划，能发现外部 SDK 新写入的共享缓存。

### 交付 C++ 模型与权重

在 `files` 列出二进制和权重，在相应设备目标声明 `"native_worker": "bin/project"`。目录生成器将该程序标为可执行制品。共享服务或离线 SDK 在实例获准启动后校验并安装文件，启动版本目录内的程序。制品服务可以是 HTTP，设备上的驱动和算子库须与程序兼容。可执行文件和权重分别按摘要缓存。构建部署清单需要 Python。已生成计划的模型前向在原生进程中执行。共享服务的设备探针仍按清单使用各自的可执行程序和依赖。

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

```sh
pkg=$(mktemp -d)
mkdir -p "$pkg/bin"
cp src/products/muxrt/examples/native_projection/muxrt_model.json src/products/muxrt/examples/native_projection/weights.json "$pkg/"
c++ -std=c++17 -O2 -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include -I"$CUDA_HOME/include" \
    src/products/muxrt/examples/native_projection/model.cpp -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" \
    -lcublas -lcudart -o "$pkg/bin/project"
python3 src/products/muxrt/tools/catalog.py "$pkg" --legacy-elastic --gpu-only > "$pkg/catalog.json"
echo '{"id":"r1","model":"packed-projection","task":"project","input":[2,70,3,5]}' | target/release/muxrt run "$pkg/catalog.json"
```

示例保留两个输入列，将四位权重解包成 FP32 矩阵，调用 cuBLAS 计算，预期输出为 `[-4,10]`。同一程序也提供 `project-series`，可以在等待下次采样时将设备交给其他请求。[模型代码](../src/products/muxrt/examples/native_projection/model.cpp) · [GPU 回放](../replays/evidence/small-gpu/native-model-package.json) · [NPU 原生单图包](../replays/evidence/intel-npu/packaged-native-worker.json)

### 模型包插件的启动验证

设备目标可用 `"plugin_warmups": {"dflash": {"case_file": "warmup-case.json"}}` 声明启用插件的启动用例。将用例加入目标的 `files`，Python 模型返回的对象或前向函数在 `plugin_warmups` 字典中注册同名回调。注册项必须与计划一致。实例管理先执行模型预热，再按 ID 调用各插件回调，最后核对固定池回执。每个插件完成设备同步并检查真实执行结果后返回 `{"ready": true, ...}`。服务与直接 SDK 共用此流程，插件回执可在 `load_report.plugin_warmups` 查询。原生 worker 可处理同一条 `warmup_plugin` 命令（包含 `plugin`、`config`）。旧包内部自行调用的隐式插件需要包作者显式注册后才能获得这一检查。

本机 4B 的 DFlash 适配器将原实现与权重绑定到一个插件对象，启动探针和业务请求调用同一个生成方法。测试输入和预期 token 来自已归档的独立预热用例。GPU 私有池与原分配器使用各自的部署计划。[真机回执](../replays/evidence/4b/dflash-readiness.json)

### Target-only DFlash prefill

The optional Python DFlash adapter uses the target for both the first token and a final single prediction. A package's per-session verifier may implement `prefill_token(prompt_ids)` for output caps of one or two. It must return the same greedy token tensor (shape `[1, 1]`, on the target device) and establish the same prompt KV state as `prefill(prompt_ids)`. The two-token path continues from that state. Packages can keep their existing `prefill` implementation. A target-only request needs no draft KV cache. On a longer request that stops at prefill, the adapter discards the returned target features. This contract is local to the decoding plugin and its model worker.


### 交付 Python 模型与权重

例如，下列独立清单把三步去噪模型部署到 CUDA。目录生成器静态读取清单，实例启动时才从已安装的包中导入 `network.api` 并调用 `build(context)`。该函数可以返回一次前向，也可以返回支持逐步调度的模型对象。

```json
{
  "abi": 1,
  "model": "latent-denoiser",
  "tasks": ["sample-latent"],
  "entrypoint": "network.api:build",
  "files": ["network/api/__init__.py", "network/sampler.py", "weights.bin"],
  "targets": {
    "cuda": {
      "resident_mib": {"$device": 384, "cpu:0": 768},
      "session_mib": {"$device": 1},
      "work_mib": {"$device": 32}
    }
  }
}
```

独立清单与 `muxrt_model.py` 同时存在时，通用目录生成器使用独立清单。清单自身自动参与内容版本计算，入口模块、辅助源码与权重均列入 `files`。选择目标专属文件子集时，使用 Python 入口的目标也须包含入口模块和它的依赖。包内模块使用 Python 相对导入（例如 `from ..sampler import load_model`），第三方依赖由目标解释器提供。若现有代码通过包根目录的 `__init__.py` 导出模型或注册自定义算子，将该文件列入目标文件后，工作进程会先执行包初始化，再加载入口模块。包作者可用薄适配函数把现有构造方法和输入输出映射到下面的约定。[GPU 验收](../replays/evidence/small-gpu/manifest-model.json)

使用通用 Python 工作进程时，设备目标或具名计划可以填写自己的 `entrypoint`。例如包级入口为 `network.api:build`，某个 CUDA 计划可指定 `network.sampler:load_model` 并在自己的 `files` 中列入 `network/sampler.py` 和权重。省略时继承独立清单的包级入口，单文件声明则沿用 `muxrt_model.py` 的 `load_model`。这样，同一版本的不同计划可以各自绑定普通前向、逐步执行或专用算子实现。执行入口随计划选择，模型作者可以按计划交付所需文件。原生工作进程和设备插件直接执行的制品使用各自的启动入口。

| 包作者提供的内容 | 调用约定 |
|---|---|
| 代码与权重 | `files` 列出相对包目录的权重分片、辅助模块、配置或算子库。入口文件自动纳入版本。辅助 Python 文件支持相对导入。系统解释器、算子库及驱动按部署环境提供 |
| 目标与预算 | `targets` 以设备插件 ID 为键，可声明所需能力。分别填写 `resident_mib`、`session_mib`、`work_mib`，可额外填写冷启动的 `load_work_mib`。以物理域计费；CUDA 独显可用 `$device` 代表所选卡，主存用 `cpu:0` |
| 装载 | `load_model(context)` 接收已安装的包目录 `root`、物理计算设备 ID `device`、内容版本 `revision` 和计划 `plan`。自行读取权重和配置，构造能够在该设备执行的模型。CUDA 工作进程只暴露所分配的 GPU |
| 可选预热 | 在设备目标或具名计划中声明 `warmup`。模型对象或单次前向函数提供 `warmup(config)`，完成设备工作后返回回执。未声明预热时可直接执行前向。单图 Intel NPU 目标接受与推理输入相同的 `{"tensors":{...}}` 配置 |
| 单次调用 | 返回可调用对象 `predict(task, input)`，它可包装现有模型前向，返回可用 JSON 表示的非空值。输入和输出字段由任务定义 |
| 多步调用 | 返回具有 `open(task, input)` 和 `step(state)` 的对象，`state` 可以是字典、张量或自定义对象。结束或取消时驱动释放会话引用，有 `close()` 时调用一次。每步交回阶段、工作单位及数量，最后一步用 `output` 交付结果。需要等待输入时返回 `input_boundary`，状态用 `append(chunk)` 接收追加输入。设备工作在所报告的安全点应已完成 |

有些限制需要解码输入后才能判断。协作模型包可以在 `open(task, input)` 内完成检查。若当前计划无法处理该输入，在创建会话或提交计算前抛出 `runtime.extension.PlanInputMismatch(reason)`。工作进程在 `open` 回执中返回 `{"error":"…","error_kind":"plan_input_mismatch"}`。服务仅为当前请求排除该计划，保留原有任务、模型、版本、设备、质量、优先级和截止时间约束。存在合适的备选计划时重新派发。固定计划或候选全部拒绝时，调用方收到具体原因，开启 `trace` 可查看每次 `open_declined`。运行中的该会话也会避开此前拒绝其输入的迁移目标。直连 SDK 返回所选计划的诊断。

这个回执只适用于首次打开会话。普通输入错误直接返回给调用方，已开始的前向、批次和续算沿用各自的错误处理。整次调用只有一个 `predict` 入口的模型包可以用清单约束，或提供 `open/step` 在计算前做额外检查。[外部包回放](../tests/scheduler/package_open_routing.py)

当输入本身适合当前计划，但另一个活动会话正在占用必要资源，协作模型包可在创建会话前抛出 `runtime.extension.SessionBusy("具体原因")`。驱动从本实例的已打开会话中填入占用者 ID，知道具体持有者的插件也可显式传入 `owner=id`。原生工作进程使用 `{"error":"具体原因","error_kind":"session_busy","owner":"活动会话 ID"}` 回执。共享服务释放这次尝试的会话和工作区额度，保留原请求的排队顺序和截止时间。其他兼容实例可立即接手。若需要等待，原实例在有会话完成、取消、迁出或实例退出后重新参与选择。追踪中可查看 `open_wait` 和占用者。直连 Rust SDK 的 `Executor::start` 返回可向下转换的 `muxrt::SessionBusy`，调用方可以推进或取消持有者，然后用原请求 ID 重试。主存快照在调度器发起的恢复遇到相同占用时保留，追踪记为 `restore_wait`。[SDK 回归](../src/products/muxrt/tests/sdk_session_busy.rs)

Qwen 分页插件在接纳第二个及以后的会话时，用各分页层的实际字节数估算所有会话可能同时保留的页，按前缀共享和草稿验证能力预留可能需要的复制空间。已经共同持有的完整前缀页按物理对象去重。这里使用页池上限做准入估算，设备按实际工作步申请和使用额度。生成很早结束时，这种估算可能让原本能并行的请求等待。直接访问单个实例的应用可据此区分临时占用与固定的输入限制。[1 MiB 页池回放](../replays/scheduler/page_pool_peers.py)

普通文本预填充和解码可直接写入独占尾页的空位。前缀索引及命中前缀的会话各持有独立的页表视图，共享的尾页分支写入时复制。达到额度上限时，插件可淘汰前缀快照后重新核算尾页空间。页池的 `tail_extensions` 和 `tail_copies` 分别记录按层原地续写与复制次数。扩散等其他模型包按自身需要管理状态。[分页回放](../replays/runtime/private_page_tail.py)

### 执行计划与会话能力

同一设备提供多种实现时，把 `targets[设备插件 ID]` 写成列表。每项是一份完整的设备目标，加上在该列表中唯一的 `profile` 名称。例如单图和双图目标分别声明 `input_equals` 为 `{"/tensors/Input3/shape":[1,1,28,28]}` 和 `{"/tensors/Input3/shape":[2,1,28,28]}`。目标中的可选 `files` 从顶层清单选取其权重、代码依赖或编译图，声明文件始终随计划安装。省略时安装整包。生成目录时用整包所有文件计算共同版本，运行时只取所选计划的文件。已有的单目标字典写法继续生成原来的计划 ID。共享服务的 `{"models":true}` 或 Rust 客户端 `Client::models()` 可在启动实例前查询 `plans`，其中按计划 ID 列出模型、版本、具名计划、任务、计算设备及输入条件。

通用工作进程中，具名计划的可迁移会话状态默认限于原计划。模型实现了快照编解码后，可在模型对象上设置非空字符串 `checkpoint_compatibility`。仅当模型名、内容版本、快照协议、`checkpoint_format` 和兼容标识全部匹配时，两个显式声明的计划才可交换快照。标识表示续算语义兼容，包括中间张量布局、单位和步进位置；由模型作者定义。自有设备工作进程通过装载报告中的快照协议和分组表达同一约束。[CUDA 去噪会话迁移回放](../replays/runtime/profile_checkpoints.py)

For an indexed native release, the native planner derives the checkpoint group from the selected plan before starting the worker. Declaring a checkpoint format does not require an installed Python interpreter. The package owns state serialization and confirms the codec it can restore when it loads.

An unnamed Python target with selected stage providers includes its compute queues and stage-to-provider bindings in its default checkpoint group. Equivalent replicas on the same queue can resume each other's sessions. A change of queue or provider requires an explicit shared `checkpoint_compatibility` value for cross-plan resume. Declare the same value in the target manifest and on the live model to allow cold recovery. [Snapshot compatibility tests](../tests/runtime/package_checkpoint_codec.py)

会话私有状态会随输入或步数增长时，在目标的 `lazy_session_domains` 列出相应的 `session_mib` 内存域，例如 `["$device","cpu:0"]`。从开始到释放，每个会话都保有该域的完整逻辑额度。模型可在每次安全点用 `telemetry.session_allocated_bytes` 返回这个会话已实际持有的私有存储字节数，键为解析后的物理域 ID。只报告可以确认的下界，重复的张量视图只计一次。共享页、前缀快照和权重分别由它们的持有者记账。批量执行按行报告，恢复完成时设备工作进程也可以在恢复报告中填同一字段。报告缺失或超过声明额度时，该域按零已确认字节计算。

共享服务在新的物理余量样本覆盖该会话的稳定分配后，才抵扣这部分已经被样本反映的存储。剩余额度从可用量中扣除，按物理域向上取整到 MiB；逻辑账本另外约束总额。查询 `resources` 时，会话行的 `reserved_mib` 是额度，`session_allocated_bytes` 是最近报告，`sampled_session_bytes` 是目前可以抵扣的部分。原先在打开时一次分配的域可保留原声明。[流式 ASR 与 embedding 的准入对照](../replays/evidence/small-gpu/private-session-pressure.json)

对于 Qwen 文本插件生成的单 CUDA 分页计划，会话预算从实际层结构计算。私有递归状态、可能由卷积尾部保留的输入窗口和决策头需跨步保存的隐向量计入会话；共享 KV 页由实例的页池承担。修改剪枝结构、上下文或块长后重新生成目录即可得到相应预算。离线 SDK 和共享服务继续读取计划内的额度。[满上下文实测](../replays/evidence/small-gpu/paged-session-bounds.json)

Qwen 和 Kev 按底层存储区分三类状态。连续 KV、递归状态和决策头保留的张量，在只被一个会话持有时计入该会话。页数据及页内量化比例因子计入物理页池；Radix 索引另外保留的递归张量计入实例的前缀预算。实例的 `resident_pool_bytes` 按域合计两种预算与实际分配。移除索引后，如果两个会话仍共同持有一块存储，实例用 `shared_session_bytes` 上报它的绝对字节数，每块计一次。该字段用于观察；授额时仍分别保护每个活动会话的预留。只剩一个持有者后，工作进程在该会话下一个安全点报告独占字节。

会话迁移成功时，直连 SDK 和调度服务都返回目标的 `destination` 与源的 `source_release`。文本插件在目标的 `placement` 中分别报告 `private_destination_bytes` 和 `pooled_destination_bytes`。分配私有张量前校验会话额度，恢复完整 KV 页时使用目标已经获准的池容量。[真机回放](../replays/evidence/small-gpu/text-storage-owners.json) · [迁移回执](../replays/evidence/small-gpu/text-storage-transfer.json)

批量工作进程可在 ABI 1 回复中同时返回行数组 `ok` 和独立的 `batch_report`。例如 `"batch_report":{"resident_pool_bytes":{"cpu:0":{"quota":1048576,"allocated":16384}}}`。应在设备工作完成并释放本批终结或失败的会话后取样。C++ 模型可实现 `resident_pool_bytes() const`，Python 模型使用同名钩子，驱动会生成回执。任何一行失败时，调度器撤销从行内观察得到的物理占用抵扣与可出借额度，再使用整批回执更新已报告的内存域。实际授额仍受逻辑预算和新的设备余量样本约束。未提供整批回执的旧工作进程继续使用原有行数组。

使用按需分配的常驻池时，包可在模型对象或单次前向函数上提供 `resident_pool_bytes()`。它按物理内存域返回绝对字节数，例如 `{"cpu:0":{"quota":8388608,"allocated":1048576}}`。`quota` 是已计入该实例常驻预算的总池额度，`allocated` 是池实际持有的底层存储，包含仍占内存的空闲块。多个池按域合计，共享引用的底层存储只计一次。普通固定内存模型可省略这个方法。设备插件也可在装载和步骤遥测中提供相同字段。池容量的增加需经过资源准入。

主存可访问的模型状态可以使用 `runtime.buffer_prefix.BufferPrefixPool(budget_bytes, share_scope)`。每个加载实例创建自己的池，把初始容量计入计划的 `resident_mib["cpu:0"]`。模型在一个已完成的边界调用 `publish(scope, keys, buffers)`，把所有状态组一起保存。键的每个元素对应一步，必须包含影响该步计算的输入、条件和选择。快照按模型指定顺序保存连续缓冲区的原始字节，布局归模型所有。池按操作系统页计入映射大小；Python 前缀索引等进程开销计入实例的其他常驻预算。

新请求在自己的会话缓冲区上调用 `restore_into(scope, keys, buffers, limit=最大可恢复步数)`。变长状态可用 `factory(position, byte_lengths)` 提供目标缓冲区。返回值区分 `matched_units`、`restored_units`、快照物理驻留字节和实际复制字节。模型从完整恢复位置继续派发。池提供现有协议的 `resident_pool_bytes`、`resident_demand`、`revoke_pool`、`grow_cache` 和 `trim_memory`；拥有多个池的插件须按物理域汇总回报，并将额度操作分派给对应池。共享域由可信调用方确定。

离线 SDK 示例可以用 `stream_input CATALOG PLAN --reuse` 在一次装载后按顺序读入多条请求 JSONL。增量请求的分块仍紧随该请求；开启 `trace` 可观察每一步的前缀命中和预算。[NPU 模型包与服务、SDK 真机回放](acceptance.md#npu-模型包跨请求恢复多块递归状态)

可出借的池在同一条域记录中增加 `revocable_mib`，填写模型允许收回的整 MiB 数。调度器同时按 `floor((quota − allocated) / 1048576)` 限制这个值。出现竞争时，在实例安全点调用 `revoke_pool(domain, mib) -> int`。模型原子降低上限并返回实际撤回量，已分配的缓存、权重、图和活动会话继续保留。执行器随回执提供更新后的绝对额度及底层字节数，调度器据此减少常驻承诺；设备观测余量沿用采样器读数。部分确认可以继续处理剩余缺额，拒绝或不一致的回执保留原账，随后沿用既有回收与卸载路径。

计划可选填写 `state_spec` 按层声明状态形态：`groups` 中每组写 `kind`（`paged_kv`、`recurrent` 或 `sliding`）、`layers`、`dtype`、`format`，分页 KV 加 `page_tokens` 与 `bytes_per_token`，滑窗加 `window` 与 `bytes_per_token`，递归快照写 `bytes_per_seq`，可选 `domain`。加载前校验声明；平台用 `runtime.state_spec.state_mib(plan, tokens, seqs)` 换算各域 MiB，规格摘要并入会话快照的 `snapshot_group`，不同状态格式的快照互不导入。未声明的计划沿用自报的 `session_mib` 与 `cache_growth_mib`，快照分组不变。类型定义见 `contracts::StateSpec`。

声明了 `state_spec` 的设备目标还可以填 `program_source`，请宿主在本机生成或复用原生步进程序，例如 `{"format":"muxrt.step.cuda-so","graph":"source_graph","buckets":[1,8],"budget":{"seconds":600,"memory_mib":2048}}`。`format` 选设备插件中的构建器；`graph` 是目标 release 中的文件角色，绑定时换成 `@release/<角色>` 并记下该文件的 sha256；`buckets` 是非空的正 uint32 列表；`budget` 的两项都须为正整数。Python 与 Rust 两套规划器按同一规则校验。工作进程启动前，宿主从选项中取出这段声明，worker 收不到它；随后在部署根下 `cache/programs` 的 `ProgramCache` 中查找程序，命中时由 `choose_program` 核对清单并选用。未命中时本次启动使用通用 worker，宿主在后台按 `budget` 的时间和显存额度逐桶构建，下一次启动该计划时选用程序；worker 实例释放时撤回额度。没有该域的设备插件、没有对应构建器或清单不符时，沿用通用 worker 且不构建。选择结果、缓存回执和后台构建进度（`background`）记入装载报告的 `program_cache`。

缓存命中并绑定程序后，worker 必须在加载回执中确认选定的程序清单。宿主在预热前核对格式、构建器及版本、设备指纹、源图和状态摘要、分桶与文件列表。缺失或不匹配时本次启动失败。通用回退路径无需返回缓存程序清单。

原生步进程序的加载回执在 `program.memory` 中报告 `grant_bytes` 和 `high_water_bytes`。宿主按物理域核对额度，扣除 `outside_pool_mib`，并检查 `fixed_ready` 返回的可选 `pool_limit_bytes`。固定池计划使用池所在域，无池且仅有一个正额度域时自动推断。其他无池计划必须在 `program.memory.domain` 指明实际使用的物理域。跨域相加、与固定池冲突或超额的回执均拒绝加载。

多步模型需要取回额度时，在安全点报告 `telemetry.cache_wait_domain` 和 `cache_debt_target_mib`。后者表示本次增长后距池上限还差多少 MiB，填 0 表示需要恢复到上限。设备目标可用 `cache_growth_mib` 指明冷启动时尚未获授的额度；后续撤额也会增加该差额。共享调度器同时预留增长额度和等待会话下一步的工作区。实例在同一个派发轮次内先执行 `grow_cache(domain, mib)`，随即推进该会话一次，到达安全点后才能出借闲置额度。`last_cache_grant.grant_and_step_ms` 记录这两项操作的总耗时，工作进程日志单独记录授额耗时。独立 SDK 对应 `Executor::revoke_pool` 和 `Executor::grant_cache`。单 GPU 的 Qwen 分页插件采用这套协议。包只提供存储统计时，原有执行流程照常使用。[仓库外模型包续算回放](../replays/evidence/package-pool-lending.json) · [SDK 示例](../src/products/muxrt/examples/cache_budget.rs)

如果扩容只影响后续状态的复用效率，插件可随一次正常步进返回 `telemetry.optional_cache_growth`，例如 `{"domain":"cpu:0","debt_target_mib":0}`。调度器先为下一步检查工作区，再检查该域能否同时容纳整笔增量。可以满足时一次派发包含还款和步进，余量不足时照常推进。插件可在后续安全点根据当时的需求重新报告。相同协议可用于模型包自定义的状态池。

对于能按预算缩短的步骤，模型先用已获授的容量推进。当最小工作单位也放不下时，可在同一条 `cache_wait` 中报告必要额度和同域的 `optional_cache_growth`。两个目标都相对于池的上限。调度器先为必要额度与下一步工作区准入，再用账本和设备实测共同允许的余量补足期望额度。例如，下一步至少需要 1 MiB、理想需要 3 MiB，实际还可授予 2 MiB 时，一次授予 2 MiB 并派发模型。插件按实得额度推进。直连 SDK 的宿主可只满足 `requested_cache_mib`。文本插件按实际 KV 布局、INT8 附带的缩放因子和尾页复制成本计算可写位置；其他模型可按自己的工作单位使用同一协议。[实机回放](../replays/scheduler/prefill_cache_budget.py)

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

输入长度或本会话状态会改变激活大小时，模型包可以在安全点的 `telemetry.next_work_mib` 中给出下一次单行前向所需工作区的上界。例如，Python 模型包可以将 `{"next_work_mib": {context["device"]: 2}}` 放入进度的 `telemetry`，申请该设备域的 2 MiB 工作区。键使用计划里的物理内存域名，映射必须覆盖单行工作区的全部域，各项取不超过单行部署上界的非负整数。包作者应计入下一步激活及临时分配的峰值。缺少有效报告时沿用阶段或计划额度。Python 多步包也可实现 `next_work_mib(state)`，在可继续前向的安全点和目标实例恢复后，由执行器调用该方法。步骤自行上报的值优先；等待追加输入时，包可以在处理新输入后重新计算。回调返回 `None` 或抛出异常时沿用部署额度。追加输入会清除之前的预测，跨实例恢复由目标重新报告。扩批仍以计划声明的整批峰值重新准入。查询 `resources` 时，已就绪且正在等额度的会话可以显示 `next_work_mib`，工作区实际获得的额度见派发轨迹的 `reserved_work_mib`。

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

同一包可同时提供 CUDA 前向和 Intel NPU 原生图。NPU 目标的 `provider_options` 声明 `blob`、`pci_ids`、`min_graph_version` 和 `ports`；图文件列入包的 `files`。各目标可填写 `load_ms` 与 `step_ms` 作为首次观测前的估时，也可提供该设备路径的 `quality` 记录。目标省略 `quality` 时继承包级记录，显式填 `null` 表示该目标没有记录。请求同时指定版本、质量门槛和设备时，计划须全部满足才可准入。[双设备包示例](../tests/fixtures/mnist12/muxrt_model.py) · [固定版本路由实测](../replays/evidence/intel-npu/same-model-routing.json)

### 离线 SDK 在输入边界保存与恢复

共享服务的请求可选填 `"stream_checkpoint_bytes": 4096`。每次模型返回输入边界时，服务先尝试保存，再发出含 `next_sequence` 和 `partial` 的回执。成功时另含 `"checkpoint": {"saved": true, "bytes": 279}`，其中 279 是示例的完整序列化目录字节数。给定上限分别约束目录和序列化后的部分输出，主存按二者实际字节数之和向上取整至 MiB 记账，可从资源查询的 `stream_checkpoint` 项核对。工作进程缺少编解码能力、额度不足或导出被拒时，回执含 `saved: false` 和 `reason`，调用方仍可按序提交下一块。

在下一个已发布的边界或终结结果前，服务保留已受理的分块。工作进程退出后，可用快照允许服务恢复一次，并自动重放尚未确认的分块。正等待新输入的会话等调用方提交下一块后才恢复。服务优先选择已有的空闲兼容实例，随后考虑按原计划重启。原计划无法恢复时，还可选择同一制品版本下声明了匹配快照协议和兼容组的冷计划。Python 模型可在目标清单声明与模型代码一致的 `checkpoint_format` 及可选的 `checkpoint_compatibility`；独立工作进程可直接声明 `input_snapshot_codec` 对象，含 `snapshot_protocol` 和 `snapshot_group` 两个字符串。冷目标获准加载后，执行器还会检查实际能力和已提交位置。恢复须满足请求固定的设备或计划、原时限、资源预算以及模型版本和快照协议。重放可能再次执行已在设备上完成的计算，包内有外部副作用时需要自行保证可重放。快照随本机调度服务进程退出而释放。[双设备故障回放](acceptance.md#共享服务从输入边界自动续算)

流式应用可在收到部分结果时调用 `Executor::save_input_boundary(id, next_sequence, &partial, staging_bytes)`，传入应用已提交的下一输入序号、该次部分结果和快照字节上限。首个输入边界的序号为 0。模型驱动核对两个值后导出状态，SDK 按完整目录实际大小检查上限，返回字节数，并在宿主主存中保存一份快照。每个会话只保留最新一份。新的执行进度成功返回后，旧快照失效。需要覆盖下一个输入边界时再次保存。

确认原模型子进程退出后，保留原 `Executor`，创建目标执行器，调用 `source.recover_input_boundary(id, &mut target, next_sequence, &partial)`。成功回执表明目标已经接管，应用可以从该序号追加尚未确认的输入。恢复核对模型版本、输入约束、快照协议、兼容组和输入边界。它只恢复模型进程内的推理状态。应用负责保留待确认的输入和输出位置，宿主进程退出会释放这份内存快照。

通用 Python 模型驱动为实现快照编解码的模型提供此能力。独立工作进程可在装载报告中声明 `verified_input_snapshot: true` 及兼容的快照协议与分组，并支持有额度的导出和导入。在 `export` 与 `restore` 命令收到 `expected_boundary` 时，应核对 `next_sequence` 和 `partial` 的 JSON 类型与值，恢复不匹配时在发布会话前拒绝。多设备续算的数值精度由兼容计划决定。[离线调用示例](../src/products/muxrt/examples/recover_input.rs) · [真机故障回放](acceptance.md#模型进程退出后的流式输入边界)

**工作进程命令超时。** 模型包可在各设备目标设置 `worker_timeout_ms`（正整数），目录生成器将它写入对应计划的 `options.worker_timeout_ms`。默认值为 300000 毫秒。每次命令从开始写入请求到收到一行完整回复共用一次计时，适用于模型装载、预热、推理和快照传输命令。超时后执行器结束并回收该工作进程，共享服务结算该实例的请求与资源，直连 SDK 调用方可重新装载实例。模型通过协议主动返回输入错误时，工作进程可以继续服务。业务请求的端到端时限另由调度器管理。[同一 NPU 队列上的故障回放](../replays/evidence/intel-npu/worker-timeout.json)

**Intel NPU 的独立请求合批。** 当模型提供方确认样本相互独立，且输入和输出的首维都表示样本时，可在同一设备目标声明 `batch: {"任务名": 2}`。主图接受单样本，`provider_options.batch_graphs["2"]` 填入双样本图的完整设备描述。每种宽度的图均列入制品文件。所有图的端口名称、方向、类型和后续维度必须对应。宽度上限为 N 时提供 2 至 N 的每张图。调用方继续按单样本形状提交，调度器依据队列和各宽度的 `batch_work_mib` 选择本次宽度。同一实例同时装载这些图，`resident_mib` 需覆盖全部图及端口。图之间共享输入或依赖跨样本统计量的模型可使用模型包自定义批处理。已有整批张量接口也可继续按独立计划部署。[可运行的测试包与调用示例](../replays/plugins/npu_batch.py)

下例在已安装本项目 release 二进制及 CUDA 版 PyTorch 的 Python 环境中运行双文件去噪器。SDK 示例可用同一份清单和清单内的计划 ID 运行。

```sh
python src/products/muxrt/tools/catalog.py src/products/muxrt/examples/latent_denoiser --gpu-only > /tmp/muxrt-denoiser.json
echo '{"id":"s1","task":"sample-latent","input":{"noise":[0.5,-0.25]},"trace":true}' | target/release/muxrt run /tmp/muxrt-denoiser.json
```

示例在模型进程中把 3 bit 权重展开为 FP32，然后按实际保留的通道数执行三步 DDIM 更新。扩散时间表、噪声预测器和每次调用的 latent 均归模型所有。该回归覆盖小型数值图与通用调度协议，完整文生图流水线、图像质量和设备原生低比特加速需各自验收。[模型实现](../src/products/muxrt/examples/latent_denoiser/muxrt_model.py) · [GPU 验收数据](../replays/evidence/small-gpu/model-packages.json)

### 外部模型包的可选常驻对象

模型可以把能重新构建的表、投影图等对象借给同一物理内存域上的其他实例。对象名由模型包定义。服务保留同一常驻实例内按域、按对象的归还记录；新进程从自己的装载计划起步。

| 入口 | 包内实现和反馈 |
| --- | --- |
| `resident_demand()` | 可选。返回工作步的资源反馈，例如 `{"reclaimable_mib": {"cpu:0": 8}}`。需要重新使用对象时可返回 `{"optional_resident_object": {"domain": "cpu:0", "object": "buckets", "setup_ms": 3}}`。分步模型也可直接在进度的 `telemetry` 中填这些字段。 |
| `trim_memory(domain, mib, *, keep_page_quota)` | 在安全点实际释放后返回 `released_mib`，并用 `released_objects_mib` 给出可重新授予的子项，例如 `{"released_mib":8, "released_objects_mib":{"buckets":8}}`。分页归还的份额单列为 `page_released_mib`。各项共用本次确认释放量。 |
| `renew_resident(domain, object_id, mib)` | 检查对象和完整额度后接纳，成功可以返回 `None`。若要保留普通计算路径，可以保持原状态并返回 `False`。服务收到明确拒绝后撤回本次预留。 |
| `resident_pool_bytes()` | 按域报告包括所有可选对象在内的总额度和实际物理存储。没有池报告时，调度器把已授予且尚未确认归还的对象额度保守地视为未兑现承诺。 |

实时服务按步处理恢复，单次前向还可给同实例的下一个同任务请求留下需求。存在相关时限时，调度器结合重建估时和已有执行成本判断能否准入。直连 SDK 由宿主预留容量后调用 `Executor::renew_resident`。见[离线调用示例](../src/products/muxrt/examples/renew_resident.rs)和[外部单次前向包示例](../replays/scheduler/package_resident_grant.py)。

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

Contract name, version and all attributes must match. A provider must support each selected compute queue by family or exact ID. An optional slot may omit its provider. The release owns the implementation identified by each provider ID. Include implementation files in the release so a changed implementation gets a new revision and memory profile identity. For Python adapters selected with `source: installed`, the built-in profiling probe fingerprints the resolved entry module and its parent package initializers in the worker interpreter. A source change invalidates the cached measurement even when the model release and distribution versions stay fixed. An unresolved adapter disables persistent reuse for that launch. A package using separately installed Python implementation modules can also list their dotted import names in `memory_profile.python_modules`, for example `["installed_projection.storage"]`. The built-in worker probe fingerprints these modules without importing them. Changing a declared module invalidates the measurement even when its adapter entrypoint is unchanged. A missing fingerprint makes the profile private to the current launch. A custom identity probe receives installed adapter names in `MUXRT_PROFILE_ADAPTERS` and declared helper names in `MUXRT_PROFILE_MODULES`. Return each requested name and its source fingerprints under `python_modules` to enable persistent reuse. A version-only probe can still run the model and measure each launch. The cache key includes the location and SHA-256 of an external worker executable, resolved using the worker's PATH. Regular files passed as separate worker arguments are also identified by path and content. Large immutable arguments such as weight files can use `@release/...` paths to reuse the verified package identity. A regular file that cannot be fingerprinted requires a new measurement. Providers with independently updated native libraries can also report their revisions through their launcher's `profile_identity_args`. [Same-release CUDA recalibration](../replays/evidence/stage-composition/installed-provider-profile.json)

An independently installed plugin can ship `muxrt-profile.json` beside its Python module, including inside a ZIP installation. For example, if `installed_projection.runner` allocates buffers through a sibling module, the plugin author can ship the following declaration alongside `runner.py`.

```json
{"runner": ["installed_projection.storage"]}
```

Keys are local module names. Use `__init__` for the package initializer. Values are absolute import names of helpers whose implementation affects the measurement. The probe follows declarations from selected modules and their initializers recursively, once per module, without executing plugin code. A missing helper or an unreadable selected declaration disables persistent reuse for that launch. A model author can still name deployment-specific helpers in `memory_profile.python_modules`. The probe reads this metadata during startup profiling. It adds no work to a model step.

ABI 1 packages that import the host-visible verification helpers through `runtime.speculation` or `runtime.linear_speculation` can declare that public name in `memory_profile.python_modules`. The built-in Python probe fingerprints the implementation behind the declared import and the cooperative turn code it uses. A change to those files invalidates the grant measurement even when the package files and public import path stay the same. Declare additional site-specific helper modules in the same profile. [Worker environment probe](../src/platform/python/runtime/python_identity.py)

For a source-backed installed adapter or declared helper, the built-in probe identifies both the source bytes and the code selected by the worker interpreter. Timestamp-valid bytecode can survive a same-size source update. Removing that bytecode can change the allocation made by the same deployment. A CUDA fixture that removed only the old bytecode measured a new 64 MiB allocation and reused it on the following launch. [Four activation receipts](../replays/evidence/stage-composition/plugin-boundaries/graph-prediction/installed-code-profile.json)

For a fixed CUDA deployment, the launcher's identity probe, memory calibration worker and inference worker receive the plan's GPU UUID and the same asynchronous allocator configuration. A custom launcher can use those settings to identify its selected implementation. The persistent fixed-GPU profile key includes the effective launch environment. On upgrade, the first fixed launch recalibrates profiles recorded before that identity was included. [Measured launcher environments](../replays/evidence/stage-composition/fixed-worker-environment.json) The managed Python worker also fingerprints its session driver and CUDA peak sampler. Replacing the sampler invalidates its cached peak even if the release, placement and command are identical. A package-owned ABI worker can declare its own sampling helpers in `memory_profile.python_modules`. The identity probe follows nested namespace packages without importing their initializers.

If a device plugin supplies an external Python `package_context`, the CUDA memory profiler includes the context entry file's content in the profile identity. The worker loads that source even if a timestamp-based Python bytecode cache exists. In a fixed-grant service test the context changed its resident allocation from one byte to 64 MiB while preserving its path, size and modification time. The next launch measured 64 MiB and the following launch reused that measurement. Release-local contexts use the release artifacts' digests. Independently installed helper modules can be named in `memory_profile.python_modules`. [Measured launches](../replays/evidence/stage-composition/plugin-boundaries/device-context-profile.json)

The service publishes its Unix socket after it has resolved the catalog, validated the stage contracts and initialized admission. A rejected catalog leaves the requested endpoint available for a corrected launch. To check whether an individual model can execute, inspect its instance state. A ready instance has passed its own load and warm-up checks under its resource grant.

The `models` response describes the selected executable plan on an available queue. Its workspace shape tiers remain visible when the scheduler folds their peak into a fixed grant. If the plan selects a result encoder, its `result_encoder` field names the callable before loading. After startup, `instances.load_report` confirms the encoder and stage bindings for that activation. The host reserves `result_encoder` and `stage_bindings` in the load report for these selections. An opaque package can publish its own diagnostics under other names.

A provider can declare an optional `warmup` configuration, for example `{"offers": ..., "devices": ["cuda"], "warmup": {}}`. When any slot selects that provider, the worker receives one startup probe keyed by the provider ID. Multiple stages sharing the same provider reuse the probe. Unselected providers add no startup calls. Python stages register their callback under the provider ID, and native workers handle the same `warmup_plugin` command. Target-level `plugin_warmups` still declares unconditional probes. If both declarations name one probe, their configurations must agree.

A target can exercise additional shapes or input representations before publishing readiness. Set `plugin_warmup_cases` to a mapping from probe ID to an ordered, nonempty list of ordinary probe inputs. Each ID must have a base probe, either in `plugin_warmups` or in a stage provider's `warmup`. Only activated probes run. For each one, the host sends the base input followed by its extra inputs, using the existing `warmup_plugin` operation. The base receipt remains in `load_report.plugin_warmups`; the ordered extra receipts appear in `load_report.plugin_warmup_cases`. The host publishes these two fields from the probes it ran for this instance. It publishes the fixed-memory receipt after the device confirms backing. Package diagnostics can use their own fields in the load report. A failed case stops startup and identifies its plugin and one-based position. The logical plan and its profiling identity include the case list. A release that requires these extra checks needs a host that supports this field.

For example, a projection plugin that accepts a row count can exercise two additional batch sizes while a separate decoder keeps its own input format.

```json
{
  "plugin_warmups": {"projection": {"rows": 1}},
  "plugin_warmup_cases": {"projection": [{"rows": 4}, {"rows": 16}]}
}
```


The worker receives only the selected stage map in the existing LOAD request. A Python package may normalize its private copy of the configuration. The worker validates the activated runner against the original plan and imports the resolved adapters even when model code edits its copy. A Python package implements `bind_stages(selected)` on its runner, installs the local callables and returns the map it actually installed. A native worker reports the same map in its LOAD receipt. For the example the receipt is `{"stage_bindings":{"decode":{"verify":"packed-verifier"}}}`. MuxRT checks it before warmup. Compare the plan's `stage_bindings` in the models response with the worker's `load_report.stage_bindings` in the instances response. By default the outermost runner receives the binding map once. It can delegate individual slots to the objects that own them. A task or speculative decoder adapter that captures a selected operator, graph or verifier can declare `bind.requires_bound_target = True` on its entrypoint. With a nonempty selection, the input to the first such adapter receives the stage map. Once it confirms the binding, the worker attaches that adapter and all remaining adapters in their original order. For example, a projection task can capture its bound encoder operator, while a verifier-based decoder can capture a bound task runner. Both paths install bindings once at startup. Binding may install the selected warmup, batching and telemetry hooks. The worker adapts and validates the resulting runner before executing any warmup. The stage slots add no commands to an inference step. The package continues to define its own yield boundaries.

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
PyTorch. Optionally append a local hf-ember-1-preview directory to the Python
command for a first-layer safetensors fixture. Only the test uses PyTorch.
Set `MUXRT_PROFILE_EXPERTS=1` for CUDA event timings of the default router,
prepared router, direct experts, dispatched experts and combined graph.
The three dispatch cases also time the default and device-bound plans in
both orders and require identical BF16 output. Each value is the median of
seven 100-replay batches divided by 100 after ten warmup replays.

```sh
c=src/plugins/devices/cuda/native
d=$(mktemp -d)
nvcc -O3 -std=c++17 --default-stream per-thread -arch=native -I"$c/include" \
    -shared -Xcompiler=-fPIC "$c/tests/bf16_experts.cu" -o "$d/experts.so"
python "$c/tests/bf16_experts.py" "$d/experts.so"
```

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
same directory to the CUDA include path. No Python package is loaded at runtime.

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

#### Python stage implementations

A release can export an operation that chooses among its resident graphs. The BGE example declares an optional `encode.shapes` slot, its dependency on `encode.forward` and an entrypoint for the selected provider. At activation the provider captures the declared shapes and returns a callable to the encoder. One implementation picks the smallest compatible padded shape. Another keeps the original padding envelope and uses additional graphs only on an exact input shape. The worker executes the callable locally and retains the release's eager implementation for uncovered inputs. These policies apply only to packages that expose this contract. [Release builder](../replays/benchmarks/stage_composition/embedding_package.py) · [Shape implementations](../replays/benchmarks/stage_composition/embedding_shape_graphs.py)

A Python package target can map selected provider IDs to callable entrypoints with `stage_entrypoints`. This field sits beside `stage_composition` on the target. For example:

```json
"stage_entrypoints": {"packed-verifier": "kernels.verify:prepare"}
```

Include the package-local modules selected by this target in its release files. A target can omit a module used only by another profile. Catalog construction checks every declared provider ID and entrypoint syntax, then verifies that each selected package-local module is present in the target's files. At LOAD the managed Python worker imports the selected entrypoints in the same release namespace as the model. Its factory receives the callables as `context["stage_providers"][stage][slot]`. The signature belongs to the stage contract. For example, a denoiser can call a graph factory with its instance during `bind_stages`, save the returned forward function and invoke it directly at each step. The runner acknowledges the IDs it installed through the existing load receipt. Slots implemented internally can use the same receipt and omit an entrypoint. Native packages continue to bind their own implementations. [Image denoiser package](../replays/benchmarks/stage_composition/image_diffusion/replay.py) · [Service and SDK regression](../tests/plugins/stage_entrypoints.py)

To share a separately installed Python operator across releases, declare its import path on the provider:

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

The worker loads the library with `tvm_ffi.load_module` and delivers the function through the same stage slot. Tensors cross by DLPack without a copy. Loading happens only in the worker process. A plugin exception arrives as a Python error. A plugin crash ends that worker and the platform recovers it like any other worker exit. Catalog construction rejects an absolute path, a `..` segment and a library missing from the target files. The worker interpreter needs the `tvm_ffi` package, and the plugin must build against the same tvm-ffi version. [Regression](../tests/plugins/tvm_ffi_stage.py)

Install the module in the selected **worker interpreter**. Catalog discovery validates the declaration without importing it. The worker resolves only selected provider IDs at startup. A release module shadowing the installed import fails activation. Both forms deliver a callable through the same stage slot. The model decides when to invoke it and owns any borrowed buffers across a yield. An installed stage adds no per-request lookup or process hop. A memory profile fingerprints the selected installed module and its Python package initializers, including source and bytecode supplied by Python’s ZIP importer. The worker interpreter must already expose the archive on its import path. Declare separately changing implementation helpers in `memory_profile.python_modules`. Fused releases can keep their existing native or package-local entrypoints. [Service and SDK tests](../tests/plugins/stage_entrypoints.py)

During a LOAD, slots selecting the same exported provider ID receive the same callable. This also applies when the module constructs a handle on attribute access. A later activation resolves its own set of exports. The package controls any state captured by its callables.

Packages with an embedded `load_model` entry keep their original factory import when their stage exports are dormant or supplied entirely by installed modules. Selecting a release-local stage or runner adapter loads its factory in the same package namespace, so both see the same Python types. An explicit manifest module always uses the declared namespace. [Activation loader](../src/platform/python/runtime/release_modules.py) · [Worker regression](../tests/plugins/stage_entrypoints.py)

For a package-owned Python worker, use `serve(stage_loader(load))` from `runtime.task_worker` and `runtime.release_modules`. The catalog supplies the installed release directory independently of the worker script's location. The SDK resolves selected exports once and calls `load(plan, stage_providers)`, where providers are indexed by stage and slot. The package constructs its model, installs the callables and confirms the selected provider IDs through `bind_stages`. When targeting older catalogs, pass the release directory as the second argument to `stage_loader`. Existing ABI workers can continue using `serve(load)` and owning the full binding operation. [Nested worker through service and SDK](../tests/plugins/stage_entrypoints.py) · [Speech worker](../replays/benchmarks/stage_composition/whisper_stage_worker.py)

The generic Python package worker resolves callable exports for the model, selected stage providers and both whole-runner adapters before invoking the model factory. For a task or speculative decoding adapter with `source: installed`, the worker validates the module and its parents against the materialized release directory. A name collision fails activation before the model factory runs. Activation attaches adapters in plan order. It asks the current runner to confirm its stage bindings before the first adapter marked `requires_bound_target`, or after the last adapter if none needs a bound target. The worker checks the final runner's advertised operations and startup probes before serving requests. [Activation](../src/platform/python/runtime/activation.py) · [Adapter ordering and failure tests](../tests/plugins/task_runner.py) When a target with Python plugin entrypoints requests memory profiling, the generated plan includes the engine's activation, release-loader and extension modules alongside package-declared Python dependencies. Changing one of those modules invalidates reuse of that profile. Regenerate an older static catalog to include these dependencies. A Python worker with open sessions rejects another `load` before calling the new factory. After the last session finishes or is cancelled, the worker can activate another plan.

A worker can reuse graph-owned output buffers within a synchronous turn. The package consumes borrowed tensors before their producer replays. A resumable session must own or pin every tensor it will need after returning to the scheduler, including views such as the pending token anchor. Direct single-round entry points have the same lifetime boundary. For example, an MTP package consumes verified hidden states in the next draft round and copies only the last live prefix before yielding. Both the captured graph and its persistent input buffers belong to the worker instance. [Interleaved MTP validation](../replays/evidence/stage-composition/whole-release/mtp-turn-ownership/README.md)

A DSpark release can expose a request-local draft cache in its proposal stage. The package installs the factory as `target.new_dspark_draft_cache(capacity)` before attaching the decoder. The adapter checks the tokenized input length plus requested output against the plan context at open, and passes that length plus the proposal width as the capacity. Each session owns its allocation and truncates speculative rows to the committed prefix. The default DSpark path uses the draft model's dynamic cache. The fixed grant must cover all admitted sessions. [Decoder](../src/plugins/llm/decoding/dspark.py) · [Draft storage](../src/plugins/llm/decoding/draft_cache.py)

A dense tree verifier can keep a device pointer table for its resident KV columns. The configured graph owns the table and the tensors it addresses. On an accepted sibling path, the model package copies the selected columns before publishing the committed prefix. The dispatcher sees the same verified progress and fixed grant. The DSpark release prepares the position-independent CUDA operator during startup. [Short and long timing](../replays/evidence/stage-composition/whole-release/tree-column-storage/long/README.md) · [Session ownership and admission](../replays/evidence/stage-composition/whole-release/tree-column-storage/sessions.md)

#### Repeating work inside one dispatch

A Python package can bind `runtime.cooperation:bind_turn` as an installed stage provider. Its version 1 contract is `muxrt.committed-turn`. During activation the package passes the provider its own single-step callable, phase name and maximum steps per dispatch.

```python
bind = context["stage_providers"]["denoise"]["turn"]
turn = bind(model.committed_step, phase="denoise", max_steps=4)
model.step = model.step_with_budget = turn
```

Each repeated step must fit the current workspace grant and commit its device work before returning progress. If the next step needs a new grant, return its resource report at that boundary. A plain same-phase work report allows another iteration. The worker checks the elapsed budget and the instance's yield signal between iterations. An output, new phase announcement, input boundary, resource report or other additional fields return control to the host. The final report includes all work completed in that turn. Model tensors and caches stay with the session. The time allowance is soft because one device step must finish before the model can yield. A single-step or opaque package can use its existing worker entrypoint.

#### Retaining a device buffer across a yield

A Python release may select the installed factory `plugins.common.memory.deferred_snapshot:DeferredSnapshot` for a stage with the version 1 contract `muxrt.stage-buffer-snapshot`. A stage that replays into reusable storage can keep a suspended value in place until the next write. Bind one handle per physical buffer in each worker activation. The release supplies allocation and copy operations for its device.

```python
snapshot = factory(buffer, reserve=allocate_like, copy=copy_into)
# Before each operation that can overwrite this storage, including graph replay:
snapshot.before_write()
forward_into(buffer)
if should_yield():
    with snapshot.hold() as reservation:
        yield progress(reserved_bytes=storage_bytes(reservation))
consume(buffer)
```

The package serializes all writers and orders device work on the same stream or by equivalent fences. Every write to an alias must obey the same handle. `hold()` reserves independent scratch within the fixed grant immediately. The yielded reservation reports capacity. Read the result from the original buffer after resumption. Closing the suspended generator drops its reservation and leaves the current writer's value intact. Profile both a spill and a restore during warmup. A package with independent session buffers can keep its existing ownership scheme.

The split speech example requires an encoder that declares `snapshot="before-write"` on its forward contract. The resolver checks this dependency before running release code. The worker binds the factory at load. Graph replay, preservation and restoration stay in the worker. [Package declaration](../replays/benchmarks/stage_composition/whisper_package.py) · [Memory provider](../src/plugins/common/memory/deferred_snapshot.py)

#### Configuration and live handles during activation

| Python hook | What it receives | What it returns or owns |
| --- | --- | --- |
| Device provider `load_context(plan)` | A private copy of the resolved configuration. The provider may consume fields as it creates device resources. | Live handles for this worker, available to the factory under `context["provider"]`. The worker snapshots the device's fixed-memory receipt. |
| Model factory `load_model(context)` | The package's configuration, the live device handles and any resolved stage callables. | The resident model and its task state. |
| Runner `bind_stages(selected)` | A fresh copy of the selected stage and provider IDs. | The IDs actually installed. Activation checks this acknowledgement before the host can dispatch a request. |

Pass device objects through the provider context. Return binding IDs from the runner. An update to the device's private configuration reaches neither the factory nor the host's selection. Graphs, tensors and other live handles stay inside their worker. [Package worker](../src/platform/python/runtime/package_worker.py) · [Activation](../src/platform/python/runtime/activation.py) · [Binding regression](../tests/plugins/task_runner.py)

#### Choosing a stage boundary

Keep a fused AxonMill release intact when its weight layout, kernels and execution graph are qualified together. Expose a stage when the package has interchangeable implementations with the same observable contract. Describe state that crosses that boundary, including its layout, precision and ownership. This lets the same logical model select a different stage boundary on another device. For example, the DDIM sample binds a CUDA noise predictor on one target and an entire compiled step on Intel NPU. A portable checkpoint after the completed step allows a session to move between these two plans. [Device-specific package and transfer receipts](../replays/evidence/stage-composition/npu/ddim-transfer.json)

A binding boundary and a scheduling boundary serve different purposes. The worker can call multiple bound implementations inside one dispatch. It returns control when it has a consistent session state, such as a verified token prefix or a completed denoising step. Pick slice sizes using both a solo throughput panel and a mixed-arrival replay. [DFlash slice crossover](../replays/evidence/stage-composition/dflash/8b-tree-slices/summary.json) · [Shared-GPU latency measurements](../replays/evidence/stage-composition/embedding/mixed-summary.json)

The Whisper test release illustrates one package-owned scheduling choice. The optional decoder turn provider groups consecutive greedy steps up to its configured count and the service's time budget. It checks the worker's cooperative yield hint after each token. Encoding, an input boundary and the terminal result each return control to MuxRT. The dispatcher can therefore serve the stream alongside a generator or a denoiser without knowing its vocabulary, audio format or decoding loop. A fixed grant covers the same model and history in both configurations. [Test package builder](../replays/benchmarks/stage_composition/whisper_package.py) · [Matched comparisons](../replays/evidence/stage-composition/mixed/decoder-providers/README.md)

The hybrid Qwen MTP test release exposes an optional prefill forward. Its worker keeps the full prompt together and holds the intermediate hidden tensor and hybrid cache in the request. It checks for device contention between configured groups of layers. A real yield completes outstanding CUDA work before reporting progress. An uninterrupted prefill sends a single progress report. The existing verifier consumes the complete hidden sequence and cache after the final group. Shape, layer types, tensor layout and recurrent state are private to the package. [Package implementation](../replays/benchmarks/stage_composition/qwen_prefill_worker.py) · [Qualification and timing](../replays/evidence/stage-composition/mixed/prefill-turns/README.md)

A proposal head can occupy a separate decode slot. A qualified Qwen release offers its original INT8 profiles and two INT4 proposal widths together. The release binds a prepacked projection before warmup and the target verifies the proposed IDs. Throughput and output comparisons are tied to the named profile. [Builder and compatibility checks](../replays/benchmarks/stage_composition/qwen_draft_package.py) · [Timing and fidelity](../replays/evidence/stage-composition/mixed/draft-vocabulary/README.md)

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
[Package builder](../replays/benchmarks/stage_composition/embedding_package.py) ·
[Graph implementations](../replays/benchmarks/stage_composition/embedding_graph.py) ·
[CUDA measurements](../replays/evidence/stage-composition/plugin-boundaries/embedding-graph-io/README.md)

### Startup measurements for Python releases

The engine-managed Python worker includes its stage binding and activation
modules in the memory profile identity, including for a package with an
internal forward and no external adapter. A change to the loaded code triggers
a new measurement before a cached memory budget can be reused. The release
revision can remain the same across this change.

An ABI worker with its own entry script gets its own identity probe mode. The
package can name external code used by its memory profile in
`memory_profile.python_modules`. An older file-based Python probe with no
worker-mode argument also fingerprints the engine loader. An old inline probe
that cannot locate the module files falls back to measuring on startup.
[GPU regression](../replays/runtime/installed_stage_profile.py) ·
[Before and after receipts](../replays/evidence/stage-composition/plugin-boundaries/internal-stage-profile.json)

A graph provider should check the active allocator when compatibility depends on
it. One hybrid prefill provider reproduced the reference under PyTorch's native
allocator and failed during Triton capture under the fixed CUDA worker's async
allocator. A package-level binding check reported the mismatch before capture.
A second model continued serving under its own grant. The same release could
use a narrower capture that left recurrent attention eager. [CUDA qualification](../replays/evidence/stage-composition/plugin-boundaries/pinned-routing/README.md#cuda-graph-compatibility)

### Python worker result encoding

A Python target may set `"result_encoder": "plugins.common.transport.numeric_json:encode"`
in its manifest. The resolver records the selection in the execution plan. The standard package worker and package scripts using
`runtime.task_worker.serve` import the selected callable once, before accepting
inference requests. The host checks the selected encoder against the worker’s
load receipt before publishing the instance. The interpreter for that target must provide the module and its
dependencies. When generating a catalog for a package-supplied Python worker, the resolver passes the materialized release root. At activation the installed encoder uses the same source check as installed stage providers. A same-named module in the release fails that instance before model construction. Regenerate older Python worker catalogs to enable this check. A standalone worker implementing its own wire protocol owns its
own encoder and must confirm an explicit selection in its load receipt.

An encoder accepts one inference reply and returns one UTF-8 JSON string without
a trailing newline. Decoding it must preserve the standard ABI 1 value, including
finite binary64 values and signed zero. Raise `runtime.forward.ModelOutputError`
for invalid output so the session driver can isolate a failed batch member.
Control traffic and error recovery use the built-in encoder.

The bundled numeric encoder uses `pydantic-core` in the selected worker's
environment and suits dense arrays. Targets that omit the setting use the
standard library. The encoder declares its native implementation module
`pydantic_core._pydantic_core` in its installed profiling manifest. Selecting
the encoder includes that implementation in the memory measurement identity.

For a DSpark stage, a verifier that implements `verify_prefix(ids, graph_width)` can complete the last output token from the pending anchor. The verifier owns any padding, causal masking and fixed graph shape. The decoder records one target verification and zero proposals for that turn. A verifier exposing only `verify` keeps its existing proposal path. For a two-token request using this capability, the target can prefill without returning draft hidden states. The session yields after prefill and completes the second token without allocating a draft cache. For longer requests, the decoder keeps the pending token in the session's private draft input row across yields. The terminal output follows the normal worker step and the session releases its verifier through the usual close hook.

### Installed modules in a trimmed distribution

The SDK, service and profiling host check installed modules under `plugins.*` against the product composition and the owning unit’s public exports before starting a worker. The check covers runner adapters, selected stage entrypoints and result encoders. A dormant stage provider does not require installation. A missing unit rejects the affected launch even if an old copy of the module remains importable. External wheels in other namespaces keep interpreter lookup. Release-local code remains part of its verified package.

[Composition regression](../tests/plugins/trimmed_composition.py) runs the lookup decoder, removes its unit from a temporary product composition, then checks ordinary generation, failed activation and the original worker PID.

### Native autoregressive runner

The [generation plugin](../src/plugins/llm/execution/native/include/muxrt/generation.hpp) supplies ABI 1 sessions and resumed batches independently of optional speculation. Build with the platform and execution include directories. The model subclasses `muxrt::llm::Generation` with its vocabulary, context, concurrent session count, page size, prefill chunk and aggregate token limit. Match these values to the package plan. The model allocates backing for `Limits::pages()` blocks per layer within its grant.

A request supplies `input_ids`, `max_new_tokens`, optional `stop_ids` and sampling options. A forward receives one borrowed token span and page view per row, plus a shared time allowance in milliseconds (zero when unspecified). Read only the committed prefix and write the pending suffix. Complete device access before returning or throwing. Return one logits vector per row, optionally empty for intermediate prefill chunks. The runner validates widths, commits the input positions, samples and keeps the new token pending for the next step. Completion and cancellation release all logical pages. The device allocation stays in the instance.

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

The [logical table](../src/platform/native/include/muxrt/page_table.hpp) also supports a partial commit when a verifier accepts only a prefix. An uncommitted append rolls back on destruction. The table must outlive its append and the pool must outlive its tables. [Ownership tests](../tests/runtime/native_pages.py) · [Generation tests](../tests/plugins/native_generation.py)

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
