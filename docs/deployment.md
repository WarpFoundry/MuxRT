# 模型部署与设备内存配额

A deployment row may set `"profile": "plain"` (or another name declared in the device target list) to choose a single execution profile on its device. The same filter applies to local packages, cloud releases and explicit fallback packages. An unavailable profile fails resolution. Omitting the field retains automatic selection among ordinary profiles. Named speculative decoding profiles require explicit selection.

To run two profiles of one release at the same time, give each profile its own deployment row. For example, a speech package that declares both encoder profiles can use this configuration.

```json
{
  "models": [
    {"path": "models/speech", "device": "gpu", "profile": "padded", "max_sessions": 1},
    {"path": "models/speech", "device": "gpu", "profile": "compact", "max_sessions": 2}
  ]
}
```

For an indexed release, replace each `path` with the same `model` and `release_index`. Each row resolves to a distinct plan, with independent worker startup, fixed grants and session limits. Use the plan ID returned by `models` to address a specific profile. A repeated model, device selector and profile is a configuration error. Two selectors that resolve to the same plan ID are also rejected.

The optional top-level `scheduler` applies to the entire service. Allowed values
are `interactive`, `interactive-resident`, `interactive-measured` and `round-robin`.
Both `run` and `serve` read the field from the deployment or resolved catalog.
If set, `MUXRT_POLICY` takes precedence over `EDGE_POLICY`. A conflicting
override fails before the service starts. Without a binding or override the
default remains `interactive`. The single-plan `stream` command bypasses the
shared scheduler. A scheduler binding does not validate other deployment
constraints. Use `import --graph --select` to verify a measured graph policy.

Set `step_slice_ms` at the top level of a deployment to give each cooperative worker turn a soft budget in milliseconds. For example, `{"step_slice_ms": 42, "models": [{"path": "models/speech"}]}` works with both the service and the offline SDK. Local, indexed and fallback releases share the setting. The scheduler may shorten a turn for a waiting peer. Each package defines its safe yield points. Omitting the field leaves the deployment without a configured per-turn limit. An explicit `src/products/muxrt/tools/catalog.py --step-slice-ms` overrides the file when generating a catalog.

For hardware-specific cloud packages and the optional Transformers fallback, see [Deploying optimized releases](cloud-releases.md).

Model directories below refer to prepared packages. For raw reference checkpoints, register the external adapter as described in [External model packages](model-packages.md#external-model-packages).

## 在接收请求前准备模型文件

```sh
muxrt prepare deploy.json
muxrt run deploy.json
```

`prepare` 默认依次安装所有计划的文件，包括未设置 `prewarm` 的计划。
若只准备部分计划，可用 `muxrt resolve deploy.json` 查看 `plans[].id`，
再执行 `muxrt prepare deploy.json "$PLAN_ID"`。可给出多个 ID。重复 ID 只处理一次。
未知 ID 会在传输前报错。命令接受部署文件或已解析的 catalog。SDK 入口为
`prepare_catalog_releases(&catalog, root, &ids)`，其中 root 是配置文件所在目录。

安装器复用服务的制品目录。新对象按 SHA-256 校验，每个版本独立发布。
某项失败时命令退出，已安装的版本可以在重试时复用。远端对象可能需要下载。
本地包也需要足够磁盘空间保存独立副本。准备和启动时应使用相同的
`MUXRT_CACHE` 设置。命令返回各计划的 `plan`、`before` 和 `after` 字段。
`installed` 表示已发布到缓存，命中缓存时不会重新校验所有对象。
`unmanaged` 表示该计划没有托管文件。

准备阶段不启动推理实例，也不申请模型显存。解析部署时仍可能探测设备并读取源文件。
如需在本机固定解析结果，可把 `muxrt resolve deploy.json` 的输出保存为同目录下的
新文件，再将该文件传给 `prepare` 和 `run`。变更模型、设备或配置后应重新解析。
需要启动时驻留的计划仍需设置 `prewarm`。未执行准备命令时，服务照常按需安装。

### 直接引用可信的本地数据

默认 `MUXRT_LOCAL_STORAGE=copy`。如果本地模型目录可信且在整个使用期间保持只读，
可以在准备和运行时使用同一环境设置，减少磁盘占用。

```sh
export MUXRT_LOCAL_STORAGE=reference
muxrt prepare deploy.json
muxrt run deploy.json
```

引用模式适用于至少 16 MiB、未标为可执行的本地普通文件。首次创建引用时，
安装器读取完整文件并核对计划中的 SHA-256，随后在独立的版本目录中创建符号链接。
对象库不会写入指向外部权重的链接。远端下载、可执行文件和小文件沿用原来的安装流程。
原生聊天命令也可以引用本地检查点。SDK 的 `pin_local_release` 会保留临时包内
大文件链接的最终目标路径，因此目标必须持续可用。

引用目录的标识包含源路径、设备号、inode、长度、修改和状态变更时间。
服务探测和实例启动会检查这些信息。缓存命中时不会再次读取完整权重。
请保留原始文件和导入目录，避免在使用期间编辑、替换或移动它们。更新模型后重新解析
并重启服务。若原始文件可能被并发修改、存储元数据不可靠，或需离线脱离源目录，
请使用默认副本模式。元数据检查无法防御恶意并发写入，也不会监控驻留后的每次推理。

## 按模型选择设备和固定额度

固定额度按**模型实例、物理内存域**分别计算，单位为 MiB。启动时一次扣除，空闲时继续保留，卸载完成或实例退出后释放。同一用户的共享服务与独立 SDK 共用这份预约记录。重启使用新的计划时重新核算。

原生部署解析器先按各模型的任务、版本、配置和并发要求筛选候选，再按物理内存域合计固定峰值。
如果各自的首选方案超出总容量，解析器会在合格候选中寻找能同时驻留的组合。它先尽量减少缺少
`step_ms` 的方案数，再比较各模型声明的单步耗时之和、待下载字节数，最后按部署顺序比较原排名。
可以通过 `muxrt resolve` 输出中的 `plans[].options.muxrt_resolution.joint_selection`
查看被替换的首选方案，以及调整前后各内存域的基础峰值。可选常驻缓存另行分配。

默认规划覆盖预热和按需加载的模型。全体无法共存时，解析器会单独尝试让预热模型共存。
开启 `evict_idle_fixed` 后只对预热模型联合选型。若预热组合也不可行，仍保留各自的首选，
由调度器按现有容量规则决定能否加载。联合选型只检查设备清单的静态容量，启动仍需检查
实际余量和其他进程的预约。显式指定的版本和配置始终生效。

共享服务默认保留空闲实例。需要在单卡上轮换多个模型时，可在部署文件顶层开启
`evict_idle_fixed`。例如以下配置先预热对话模型，等收到多模态请求后再加载 Omni。

```json
{
  "evict_idle_fixed": true,
  "models": [
    {"path": "Qwen3-4B/package", "device": "gpu", "prewarm": true},
    {"path": "Qwen2.5-Omni-3B/package", "device": "gpu", "prewarm": false}
  ]
}
```

该选项作用于整个部署。请求遇到容量不足时，调度器可卸载没有绑定会话且没有执行或维护任务的实例。
排序优先考虑实例能补足多少缺口，补足量相同时沿用现有策略。多个内存域同时不足时，
如果首选实例再搭配任一空闲实例仍无法补足缺口，调度器会优先选择能与其他实例共同补足缺口的候选。
若没有这样的组合，沿用原排序。每次只卸载一个实例，收到卸载确认后才归还额度并重新计算缺口。
新实例仍须通过物理余量检查。预热本身不会触发驱逐。全部实例都在使用时，新请求可能需要等到
会话结束。需要固定延迟的服务应评估冷加载开销，尤其要注意长时间等待输入的会话。
使用 `{"instances":true}` 可查看各实例的 `state` 和加载回执。


例如，将以下内容保存为 `deployment.json`。路径可以相对于这份配置。第一项省略设备后使用 GPU，第二项指定 NPU。也可以用目录发现的具体设备 ID 选择某一块卡。

```json
{
  "models": [
    {"path": "models/bge-small-zh-v1.5", "max_sessions": 4},
    {"path": "models/mnist-12", "device": "npu", "prewarm": false}
  ]
}
```

```bash
python3 src/products/muxrt/tools/catalog.py --deployment deployment.json --python "$MODEL_PYTHON" > catalog.json
target/release/muxrt serve catalog.json /tmp/muxrt.sock
```

配置文件中的实例默认预启动。`prewarm: false` 表示按需启动，也可用 `muxrt start SOCKET PLAN_ID` 单独启动。直接把模型路径传给目录生成器时默认按需启动。多个模型的冷启动和标定依次执行，包括分别指定 GPU 和 NPU 的实例。已就绪的实例可以继续推理。`muxrt stop SOCKET PLAN_ID` 请求卸载空闲实例，返回 `stopping` 后可通过实例状态确认 `unloaded`。

每个域的额度 = 常驻内存 + 允许增长的缓存 + 可同时驻留的额外批量图 + max(加载临时内存，最大前向工作区 + 最大会话数 × 单会话内存)。常驻部分含权重和计划声明的常驻状态。最大批量、序列长度或输入形状决定实际需验证的执行范围。模型包通过资源声明及边界预热表达这些上限。配置 `memory_profile` 后还会用代表性输入测量并校准。启动时既检查已批额度，也重新读取支持探测的设备余量。任一域的额度不足，该实例启动失败。

The catalog records the CUDA memory usable by applications and the total memory of each host domain. An explicit domain budget can lower the limit. The live probes separately read free VRAM and Linux `MemAvailable`. Cold admission checks both the configured limit and available memory, including the device reserve. External allocations can delay a model load even when its fixed grant fits the device. Releasing external memory allows admission to recover within the running service. [GPU pressure replay](../replays/evidence/stage-composition/placement/README.md#discovery-while-another-process-holds-vram)

A device provider can register a queue with a name distinct from its physical memory domain. The CUDA worker prepares its fixed pool in the selected physical CUDA domain. Initial CUDA profiling measures that same domain and records it in the profile receipt. A worker that implements its own backing protocol confirms the allocation at startup.

The CUDA backend uses `cuda.bindings` and PyTorch's `cudaMallocAsync`. Before marking the instance ready, it measures the initialized context and backs a private pool inside the fixed grant. A release target may set `outside_pool_mib` for driver and library allocations, including CUDA Graph storage. An explicit deployment value takes precedence, including zero. The default for older targets is 192 MiB. Raising this value leaves less space in the private pool at the same total grant. The backend checks actual driver use after warmup. Plugins using separate allocators must budget those allocations. The native Intel NPU backend loads and warms graphs and port buffers against the shared host memory domain. Other applications and the OS also use that domain. [Hardware qualification](acceptance.md#固定额度与串行预启动)


### Python environments for local packages

A model row can set `worker_python` to its Python interpreter or executable worker wrapper. Relative paths start at the deployment file's directory. The catalog retains the virtual environment's interpreter symlink and resolves a separate worker command for that environment. For example, two packages on the same GPU can depend on different Transformers and kernel versions.

```json
{
  "models": [
    {"path": "packages/speech", "worker_python": "envs/speech/bin/python", "prewarm": false},
    {"path": "packages/text", "worker_python": "envs/text/bin/python", "prewarm": false}
  ]
}
```

Omitting `worker_python` preserves the catalog's default interpreter. Native workers use their package executable. On a release-index row, `worker_python` selects the Python environment of the optimized package. The separate `fallback_python` field selects the Transformers fallback interpreter.

## 在服务运行中单独启动模型，并按实测值分配显存

同一台机器上的多个应用可以共用一个调度服务。目录只注册模型，默认按需加载。要让某个计划提前就绪，可以在服务运行中执行 `muxrt start SOCKET PLAN_ID`。命令等待子进程完成加载及预热，显存不足时返回非零退出码。已经就绪的实例可继续使用。以下示例使用本机 BGE 权重与仓库内的小型扩散包，`MODELS` 是存放模型权重的目录，`MODEL_PYTHON` 指向能导入这两个模型依赖的 Python 解释器或启动脚本。

```bash
python3 src/products/muxrt/tools/catalog.py "$MODELS/bge-small-zh-v1.5" src/products/muxrt/examples/latent_denoiser \
    --python "$MODEL_PYTHON" --gpu-only --gpu-reserve-mib 128 \
    --memory-profiles src/products/muxrt/examples/profiling/two-gpu-models.json > catalog.json
target/release/muxrt serve catalog.json /tmp/muxrt.sock
```

启用实时探测时，服务收到显式启动请求后，对模型常驻和加载工作区涉及的每个可采样物理内存域重新取样。例如 Intel NPU 在独立队列提交计算，加载模型可能只占 `cpu:0` 的共享主存。多个域由不同插件采样时，每个域都要有请求发出后的读数。同一计划的首个普通请求也遵守这次启动检查。若容量缺口可能随另一执行队列的在途工作区释放而消失，实例保持 `pending`，`lifecycle.prewarm` 报告 `waiting_workspace` 和等待的域。`waiting_quota` 表示正在等待缓存池归还未分配的额度。旧版弹性计划可以向允许出借的空闲实例发起这项借用，前提是可借额度能覆盖所有不足的物理域，且实际空闲内存足够。调度器逐笔核对回执后重新准入。通过 `resources` 可查看池的 `revocation_pending_mib`。配置中的自动预热可以等待已发出的回收命令。其他实例已经开始卸载或回收常驻内存、预计返还量能覆盖缺口时，`waiting_release` 表示启动请求在等执行器回执。条件变化后，`waiting_sample` 表示正在复查实时余量。通过准入后继续启动；确定容量不足时返回 `skipped_capacity`，之后可以重试。

如果持有可借额度的实例正在另一设备队列上计算，`waiting_safe_point` 表示它在步末归还工作区并重新报告额度后，启动可能可行。交互策略允许在普通请求的续算前处理这次借用；已选中的限时请求或正优先级请求优先续算。缓存池按所有者实际回执扣减额度。

在另一终端从同一份清单选择完整计划 ID。SDK 调度客户端也可调用 `Client::start_model` 提交启动，并用 `Client::instances` 查询状态。

```bash
PLAN_ID=$(python3 -c 'import json; print(next(p["id"] for p in json.load(open("catalog.json"))["plans"] if p["model"] == "latent-denoiser"))')
target/release/muxrt start /tmp/muxrt.sock "$PLAN_ID"
```

Catalog overrides for CUDA memory profiles and execution tiers follow the physical CUDA pool reported for each queue. A provider may expose that pool through a site-specific queue name. Each matching single-queue plan receives the override. [Device inventory](../src/platform/python/runtime/device_plugins.py) · [Placement regression](../tests/plugins/device_plugins.py)

**模型作者提供代表性输入，设备后端测显存，调度器做准入。** 包作者可在 CUDA target 中直接声明 `memory_profile`。部署者可用 `--memory-profiles` 按计划 ID 或模型名覆盖。每个 case 的 `task` 和 `inputs` 使用该模型平时的输入协议。多个输入表示一个终结型 batch，单输入可用 `steps` 覆盖多个解码或去噪步骤。选取实际支持的长度、宽度和运行阶段。流式用例目前测到第一次等待追加输入为止。缺少代表用例的模型沿用清单预算。

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `margin_percent` | 15 | 按模型给实测常驻量、加载峰值和额外前向工作区留余量，支持 0–100 |
| `resident_floor_mib` | 0 MiB | 为样例未触发的常驻资源设置总量下限，例如延迟分配的 KV 池、图缓存或模型内查找表 |
| `gpu_reserve_mib` | 新生成清单 128 MiB，旧清单缺省 0 | 为系统和其他应用在每张 CUDA 卡上保留的空闲显存 |
| `runtime_revision` | 空 | 无不可变制品版本的本机模型必须指定。原地替换权重或自定义算子时更新此值 |

首次校准先以清单预算做准入，在临时子进程中真实加载、预热并执行给定输入。记录加载后进程占用、各前向步骤组前后的进程占用，以及同步后的 PyTorch 已分配和已保留显存峰值。临时子进程退出后才为正式实例重新准入。常驻额度取“最大阶段末常驻估算（含已报告的未分配池额度）加余量”与 `resident_floor_mib` 的较大值，向上取整到 MiB。加载及前向额外工作区按实测需要上调，同时保留清单里对更长输入、批量、会话和缓存的预算。短暂的第三方分配如果绕开 PyTorch 并在两次驱动采样之间释放，实测可能漏计。

`Client::instances` 返回各实例的有效预算和 `lifecycle.memory_profile`。其中 `source` 区分本次测量与命中缓存。在 Linux 上查询存活实例时，`host_cpu` 同时给出进程 PID、线程数及用户态、内核态累计 CPU ticks，单位可用 `getconf CLK_TCK` 查询。`Client::resources` 可查看按物理域统计的已预留、观测空闲和当前可授予 MiB。完整测量报告保存在 `$MUXRT_CACHE/memory-profiles/`，未指定时使用部署清单目录下的 `.muxrt-cache/memory-profiles/`。设备、驱动、计划和代表性用例参与缓存标识。自定义启动器可用插件字段 `profile_identity_args` 声明运行时版本探针。引擎以这组参数执行启动器，以返回的稳定 JSON 参与缓存标识。身份变化会触发重新校准。声明了探针但未取得有效身份时，本次按实测预算运行，跳过持久缓存读写。

正式实例的模型代码通过 `context["plan"]` 读取批准后的常驻、加载与前向工作区预算。对提供 `resident_pool_bytes` 的 CUDA worker，校准在加载后和每组前向结束时向设备插件读取池额度与已分配字节。常驻估算在每个阶段的驱动占用上加该阶段尚未分配的池额度，再取各阶段最大值、加余量并应用部署下限。驱动已计入的页保留一份计费。执行期间，调度器在确认页实际驻留后减少相应的未兑现预约。清单中的用例和余量仍可供包读取。没有池回执的延迟分配仍应配置 `resident_floor_mib`。[GPU 池校准验收](acceptance.md#校准额度进入模型执行器和延迟分配的设备池)

服务和离线 SDK 都在创建模型 worker 前复查所需物理域的余量。例如 Intel NPU 在 `cpu:0` 申请共享主存，CUDA 模型可以同时申请显存和主存。每个域须同时满足部署上限和设备探针的最新读数。CUDA 域另扣 `gpu_reserve_mib`。仅提供静态容量的外部设备按部署上限校验。首次 CUDA 校准也执行这项检查。

同一用户的引擎进程通过整机冷启动锁串行初始化，并按物理内存域核对预约。已有实例的热推理可继续执行。独立 SDK 各自管理运行后的请求，共享服务维护所有托管实例的预约。外部程序仍可在采样后占用内存。

启动复查发现容量不足时，单独启动返回 `skipped_capacity`；触发冷启动的请求返回 `error_kind=launch_capacity_denied` 和具体物理域，原生 HTTP 返回 503。实例记录可查 `lifecycle.last_launch_denial`，调用方可在余量恢复后重试。[共享主存真机验收](acceptance.md#离线-sdk-和服务在创建模型进程前复查共享主存)

### 按当前余量选择执行档位

共享调度服务支持为单卡 CUDA 的终结型前向配置 `execution_tiers`。模型包可以在 target 中声明，也可以生成清单时按模型或计划 ID 指定。每档包含任务、批量、每一行需要匹配的输入维度，以及工作区安全下限。下面的模型示例把一个请求中的文本数和第一个文本的 UTF-8 字节数作为维度，配置 batch 1 和 4。

```bash
python3 src/products/muxrt/tools/catalog.py "$MODELS/bge-small-zh-v1.5" "$MODELS/whisper-tiny" \
    --python "$MODEL_PYTHON" --gpu-only \
    --execution-tiers src/products/muxrt/examples/profiling/embedding-tiers.json > catalog.json
target/release/muxrt serve catalog.json /tmp/muxrt.sock
```

- `lengths` 的键是指向模型输入的 JSON Pointer，值是精确长度。数组取元素数，字符串取 UTF-8 字节数。同批每一行都必须匹配。模型作者负责选取确实影响计算的维度，例如音频帧数、张量元素数。字节数和 tokenizer 的 token 数是不同的量。
- 首次派发使用清单原有的工作区上界。请求到达且通过准入后，在正式 worker 的同一次前向上采样。若首次前向的实测工作区超过计划值且留下常驻显存，下一次匹配的普通请求可复测一次热工作区。复测成功前保留原估计，常驻占用超出已授额度时仍保留较高预算。只有整批成功且已交付终结输出才登记测量。未匹配形状继续使用原有预算。
- 后续 GPU 工作区取 `floor_mib` 和“本次进程峰值增量与张量峰值增量中较大者加余量”的最大值。默认加 15%，可随 `memory_profile.margin_percent` 调整。包作者用 `floor_mib` 覆盖同形状但依赖输入值的不同执行路径、权重流式搬运和采样器不可见的工作区。其他内存域沿用清单上界。常驻权重、图池和每会话资源另行记账。与基础显存校准同时使用时，默认保留原清单常驻下限，部署方也可显式设置覆盖所有延迟常驻对象的 `resident_floor_mib`。
- 调度器在符合优先级、时限与会话约束的请求中检查各宽度的可用量。中间宽度的显存或耗时估计超出预算时，继续检查更宽的档位。各档都须满足所含请求的时限、竞争任务的可等待时间和各内存域的可用量。首次耗时包含首次前向的初始化，随后成功请求更新热态耗时估计。档位测量属于当前实例，确认回收或重新授予相关资源，以及卸载重启后重新测量。暂时无法获取计数器时，仍可按声明预算执行。
- 调度器预测热实例的新请求时，优先使用匹配输入维度的单请求档位耗时。该耗时参与限时请求排序、同队列可借用的时间和兼容设备选择。续算与恢复使用相应阶段的估计。
- `Client::instances` 的 `execution_tiers` 给出各档的测量结果。请求启用 `trace` 后，每次派发可查 `execution_tier` 的入选宽度、可合并请求数和预算来源。`blocked_by_memory` 记录因内存不足放弃的宽度和差额，`blocked_by_time` 记录因时间限制放弃的宽度、估计耗时和可用时间窗（毫秒）。首次测量通过 `observation` 给出实际读数。

Intel NPU 的静态图适配器可为一个模型声明多个固定批量图。在包的 Intel NPU target 中设置 `"batch_resident_mib": "auto"` 时，启动只需基础图的常驻和加载额度。目录工具从每个宽批图的文件和输入输出端口计算字节数，分别向上取整到 MiB，写入该宽度的额外常驻预算。若需预留更多驱动开销，可显式指定，例如 `"batch_resident_mib": {"2": {"cpu:0": 3}}`。单行图始终须能放入 `resident_mib`。省略该配置时，能够以原常驻预算容纳所有图的包沿用原额度；仅能容纳基础图的包自动为宽批图推导增量。

共享服务首次派发该批量前，同时检查会话、工作区和宽批图所需的内存域。容量紧张时可以先派发较小批量。图加载成功后由实例持有，重复派发复用。其他请求需要主存时，NPU 执行器可单独销毁宽批图并回报释放量。再次使用该宽度会重新申请。可在请求 trace 的 `execution_tier.resident_grant_mib` 查看本次新增额度，在资源所有者的 `batch_resident_mib` 查看已持有的额度。不同任务使用同一宽度配置时，执行插件须能共用该宽度的对象。自动合批和跨实例额度调度由共享服务提供。[NPU 真机回放](acceptance.md#npu-宽批图的按需授额与回收)


### 用本机 Intel NPU 校准图的内存预算

在部署机器上生成清单时可以让设备插件在隔离子进程内逐个装载静态图，用全零输入完成一次真实前向。此选项支持本项目的原生图执行器及通过 `provider.graphs` 使用图的模型包。设备需要支持 Level Zero 图扩展 1.5 或以上的上下文内存查询。

```bash
python3 src/products/muxrt/tools/catalog.py /path/to/package --device npu:0000:00:0b.0 \
  --profile-device intel-npu --device-profile-margin-percent 15 > catalog.json
```

每个图的常驻估算包含引擎持有的图文件字节和驱动上下文 DDR 占用。端口已计入驱动上下文，取二者较大值。相同制品只测一次，同时驻留的多个上下文分别计费。生成器保留包声明的较高预算，将实测需要的额度分配到基础常驻、按需宽批常驻、加载或执行工作区。余量默认 15%，可用上述参数调整。完整阶段读数保存在计划的 `options.npu_memory_profile`。更换设备或驱动后应重新生成清单。[本机测量与验收](acceptance.md#intel-npu-上下文内存校准)

For an Intel NPU target with a packaged native graph worker, `--profile-device intel-npu` invokes that worker's `--profile-graph PCI_ADDRESS` operation. It receives the graph declaration on stdin and returns the same profiling receipt as the native graph worker. The catalog uses MuxRT's release installer to check digests and resolve executable, argument, environment and graph paths. Source executables may be read-only. Set `MUXRT_CACHE` to reuse prepared objects across invocations. Without a configured cache, this calibration uses temporary storage. The saved plan retains its release-relative roles and records the measured worker digest in `options.npu_memory_profile.worker_sha256`. A worker that declines calibration fails the explicit profiling request. [Packaged worker qualification](../replays/evidence/stage-composition/npu/README.md#profile-the-executable-shipped-with-a-graph)

### Host CPU placement for accelerator workers

A model deployment row may set `worker_cpus` to a list of logical Linux CPU IDs.
For example, `{"path":"./model","device":"gpu","worker_cpus":[2,3]}` starts that
model worker through util-linux `taskset` before it initializes the device driver.
The same placement applies during memory calibration. The service and other
model workers keep their own placement. An omitted or empty list inherits the
launcher's affinity. Select IDs from the CPUs available to the deployment host.
Inspect the resolved list in the models response and the worker PID in the
instances response to verify placement using `taskset -pc PID`.

On Linux, try `MUXRT_CPU_PLACEMENT=compact muxrt run deploy.json` for a
single stream of short accelerator turns. The shared service picks one CPU
from its inherited affinity mask with the highest reported maximum frequency.
It prefers the current CPU on ties or when frequency data is unavailable.
New transport threads and workers inherit that mask. Explicit `worker_cpus`
still overrides it for individual workers. The service restores its thread's
mask on exit. This leaves system settings and direct SDK calls unchanged.

Use `MUXRT_CPU_PLACEMENT=pair muxrt run deploy.json` to give the service
and its workers two physical cores. Linux selects the first CPU as in
`compact`, then the fastest allowed CPU on another physical core in the
same socket, using sysfs package and core IDs. If it cannot verify a partner
it keeps the inherited mask. The two CPUs are shared, with no exclusive
reservation or fixed assignment of threads to cores.

The default `inherit` keeps the original mask. Compare throughput and P99
token intervals per workload before enabling either mode. Multiple workers
can contend for the selected CPUs, and even a single stream may see higher
tail latency.

## Placement for external accelerator plugins

A device provider may advertise `device_class` as `"gpu"` or `"npu"` in
each compute queue's inventory record. For example, a queue named `tile:42`
with class `"npu"` and physical memory domain `cpu:0` is eligible for both
`"device": "npu"` and `"device": "tile:42"`. The existing `cuda:` and `npu:`
namespaces identify their class directly. Omitted placement still selects a GPU.
The catalog option `--gpu-only` selects ready GPU queues from this same inventory,
including GPUs backed by a shared host memory domain.

The class selects candidate queues. Stage contracts use the actual queue ID or
its family, and the provider supplies execution, physical memory domains and
fixed allocation receipts. Local manifests and indexed releases apply the same
session ceiling and memory reservation to the resulting plan.

CUDA execution tiers measure terminal forward workspace on the physical GPU
memory domain advertised by the queue. Use that domain for the workspace budget
even when the queue has a custom name. The first measurement and its warm
recheck charge the same domain. The queue name continues to select where to
dispatch work.
