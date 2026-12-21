# 运行模型

## 先运行一个 CPU 示例

在项目根目录执行。此例需要 Linux、Rust/Cargo 和 Python 3。锁文件在 Rust 1.88.0 上通过构建。

```bash
cargo build --release --locked
cargo test --workspace --locked
target/release/muxrt run tests/fixtures/linear/catalog.json < tests/fixtures/linear/requests.jsonl
python3 -m replays.integration.batch
python3 -m tests.plugins.registry
```

示例将两个输入向量投影并归一化，输出为 `[[1,0],[0,1]]`。每行请求和应答使用 JSON。并行调用用 `id` 关联应答。可用 `target/release/muxrt serve CATALOG /tmp/muxrt.sock` 启动 Unix socket 服务。Rust 应用使用 `muxrt::Client::submit/cancel`，单应用使用 `muxrt::Executor::load/start/step/cancel/relocate`。直连模式下调用方负责准入。共享服务默认使用交互优先，设置 `MUXRT_POLICY=round-robin` 可切换策略。

### Reducing cache exchanges under sustained pressure

Set `MUXRT_POLICY=interactive-resident` for independent jobs that can tolerate longer gaps between streamed tokens. When restoring live cache would exceed the memory budget, this policy can advance an equally ranked session on a different instance with reclaimable mapped cache in that domain. Both pools must report `restore_before_step`. The normal admission checks still apply. Aging breaks the tie and any scheduled deadline disables this preference. The default `interactive` policy keeps ticket order for this case.

```sh
MUXRT_POLICY=interactive-resident target/release/muxrt serve deployment.json /tmp/muxrt.sock
```

Embedded callers can use `dispatch::policy::ResidentInteractive`. The setting does not enable KV swapping by itself. See the [CUDA pool options](../extensions/dense-cuda/README.md#optional-live-kv-swap-on-cuda).

### Measured ordering for concurrent interactive requests

Set `MUXRT_POLICY=interactive-measured` on the shared service to prefer the shorter observed opening turn when several requests compete for one queue. This policy uses the same priorities, aging and deadline handling as `interactive`. Within an equal-rank group it compares new requests that arrived in the same scheduler turn interval. Each request must resolve to one eligible single-queue plan. Each queue keeps its original ticket positions. Within those positions the scheduler compares measured, idle instances. A cold or unmeasured plan on one device preserves arrival order on that queue while other devices can use their own samples. Equal estimates preserve ticket order. Later arrivals retain their own place behind the earlier group. Final dispatch still checks session and memory capacity.

```sh
MUXRT_POLICY=interactive-measured target/release/muxrt serve deployment.json /tmp/muxrt.sock
```

An application embedding the scheduler can pass `Box::new(dispatch::policy::MeasuredInteractive)` to `Dispatcher::new`. A custom policy can opt into this tie breaker with `Policy::orders_measured_opens`. The standalone model executor runs the plan its caller selects.

### 按需启动、预热与故障查询

共享服务默认随请求启动实例。若某些实例需要提前就绪，在清单顶层的 `prewarm` 数组中按顺序填写计划 ID。调度器逐个检查设备兼容性、常驻容量和启动工作区；已加载的实例可以复用。超出可用容量的预热项会报告 `skipped_capacity`，装载或预热出错会记录具体原因，服务继续处理其他实例。请求驱动的加载保持原有的回收与换出策略。

交互策略会优先处理正在准备本地文件的请求。在文件准备结束或请求取消前，共用同一计算队列的其他模型可以准备文件，但自动预热暂缓占用队列。此规则依据请求到达时观察到的本地来源或已安装状态，等待远程下载时不生效。自定义策略可用 `Policy::prioritize_preparation()` 选择需要优先处理的来源，默认不延迟预热。

交互策略在收到工作进程的请求回执后，给使用同一计算队列的客户端留出 8 毫秒提交后续请求。期间可以准备文件，清单里排队等待自动预热的其他模型暂缓占用该队列。请求持续到达会推迟后台模型就绪。已经开始的加载不能中断。如果需要立即加载某个模型，可以显式启动，按需请求也可以直接参与调度。独立队列和轮询策略不受此等待影响。

嵌入调度器时，自定义策略可用 `Policy::prewarm_gap()` 设置等待时间，默认为零。事件循环可取 `Dispatcher::next_prewarm_in()`、请求期限与原轮询间隔中的最小值作为等待上限。收到事件时应立即重新调度，无需等到计时结束。

每个计划可用 `load_work_mib` 声明各域的启动临时峰值。权重及捕获后留存的图计在 `resident_mib`。冷请求的装载与首步串行，按两者在每个域的较大临时峰值预留。预热名单不需要创建用户会话。若架构需要执行代表性计算，可在计划的 `warmup` 字段中给出该插件接受的配置。共享服务和 SDK 的冷加载均等到 `warmup(config)` 完成才就绪；省略配置则完成插件装载后就绪。例如 BGE 插件支持 `"warmup":{"texts":["预热编码器"]}`。其他架构可声明自己的输入或执行方式。

直接使用 Rust SDK 时，`Executor::warmup_report()` 返回当前实例的预热结果。共享服务的 `instances[计划 ID].warmup_report` 在按需加载与预先启动时都可查询，实例离开后返回 `null`。预热回执记录启动时的状态，当前资源归属查询 `resources`。例如预热缓冲在首个用户请求失败后仍可从历史回执核对，而调度器需等待后续模型报告才确认当前实际占用。

实例快照中的 `bound_sessions` 统计已绑定到该计划的请求，包含等待首个回执和等待取消确认的请求。
`acknowledged_sessions` 统计其中已收到首次确认的请求。两个值均不包含未绑定的排队请求。
迁移目标的预留也会占用准入额度，不能直接从这两个计数推算可用槽位。
[双图服务故障恢复](acceptance.md#双图服务故障恢复)展示了进程退出前后的计数变化。

Rust 的 `Client::instances()` 或本机服务请求 `{"instances":true}` 返回各计划的状态、最近加载耗时及预热结果。某个 worker 退出时，服务回收该进程及其设备额度。尚未绑定的请求可以选择其他兼容计划。清单顶层可配置 `"restart":{"backoff_ms":[250,500],"cooldown_ms":30000}`，这些也是默认值。连续前两次失败后分别等待 250 和 500 ms，之后每次失败进入 30 秒冷却；新请求在窗口结束后可以重新触发加载，成功完成一次推理即清除连续失败计数。带可用输入边界快照的请求可以自动续算。其余绑定到故障实例的请求收到故障回执。流式请求的故障回执含最后发布边界的下一块序号 `last_boundary_next_sequence`。已受理一个分块且尚未发布下一边界或终结结果时，另含 `unconfirmed_input_sequence`。分块可能已在设备执行。Rust 服务客户端可将此错误向下转换为 `muxrt::WorkerFailure`，读取完整 `response`。[单卡进程故障回放](acceptance.md#单卡预热实例退出与同卡会话隔离)

共享服务也监测等待输入或空闲驻留的工作进程。服务在命令间约每 250 毫秒非阻塞地检查进程状态，操作系统确认退出后释放该计划的会话与预算，原队列继续准入。流式调用已经收到输入边界时，下一次 `append_input` 可取回带 `error_kind: "worker_failure"`、计划标识和退出原因的回执。进程丢失与时限到期共用最近 256 条终止回执的容量。每条终止回执可读取一次。用同一请求 ID 成功开始新会话会清除旧回执。

### 查询整机内存额度

Rust 的 `Client::resources()` 和本机服务请求 `{"resources":true}` 读取同一时刻的调度账本。返回值中的 `domains` 按物理内存域给出配置上限、已预留和未预留 MiB。`observed_free_mib` 是最近一次设备探测的空闲量，`probe_age_ms` 给出样本年龄。`grantable_mib` 取未预留额度与扣除在途承诺和已授予但尚未体现在采样中的池额度后探测余量的较小值。未配置实时采样的域以账本剩余额度为准。已注册采样器的域在首次样本到达前或故障期间显示 `observed_free_mib=null` 和 `grantable_mib=0`。一次具体派发仍需同时满足其涉及的全部内存域和计算设备条件。

`owners` 列出实例常驻额度、当前执行步或预热的工作区、已绑定会话和在途迁移各自占用的额度。迁移行记录源与目标，源会话行一直保留到恢复确认。所有持有者在每域的预留量相加等于该域的 `reserved_mib`。这些字段可以在请求执行中查询，无需打开 `trace`。

## 运行本地语言或决策模型

The raw checkpoint examples below use the separate `muxrt-model-packages` source distribution. Set `MODEL_PACKAGES` to that checkout and register its adapters once in the shell. For prepared releases, pass the package directory directly.

```sh
export MUXRT_CATALOG_ADAPTERS="$MODEL_PACKAGES/encoders/adapter.py:$MODEL_PACKAGES/qwen/adapter.py"
export MUXRT_TEST_MODEL_PACKAGES="$MODEL_PACKAGES"
```

本机实测环境为 Python 3.12、PyTorch 2.8.0+cu128、Transformers 5.5.4、safetensors 0.8.0、C++17。CPU 和 CUDA 使用同一套前向。GPU 探测使用 nvidia-smi。将下例的模型目录换成本机路径。

```bash
export MODEL=/absolute/path/to/Qwen3.5-4B
mkdir -p runs
python "$MODEL_PACKAGES/tools/build_native.py"
python src/products/muxrt/tools/catalog.py "$MODEL" --context 2048 --chunk 32 > runs/catalog.json
echo '{"id":"q1","model":"Qwen3.5-4B","task":"chat","priority":5,"trace":true,"input":{"messages":[{"role":"user","content":"六乘七是多少？只写数字。"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":8}}' | target/release/muxrt run runs/catalog.json
```

`src/products/muxrt/tools/catalog.py` 接受多个目录。传 `--decode-batch N` 可让多个就绪的贪心会话一起解码，在保持各自状态的同时共享 MLP 和词表矩阵计算。传 `--gpu-layers N` 可以额外生成最后 N 层在 GPU 的计划。指定 `request.plan` 可复现一份计划，省略 `model` 可按任务能力路由。服务支持相对时限 `deadline_ms`、物理设备列表 `devices` 以及 `quality={"suite":"面板指纹","score":最低分}`。每次只在可暂停边界重新派发，清单中的常驻、会话和工作峰值均以 MiB 计。部署其他上下文长度或批量时，需要相应校准资源预算。

Kev-27B 从完整权重读取决策头，Kev-0.8B、Kev-4B 还需要适配器训练时的 Base。运行 `python "$MODEL_PACKAGES/tools/adapter_base.py" /path/to/kev-4b /path/to/bases` 可按决策头指定修订下载并核对分片。随后向 catalog 命令传入适配器目录及 `--bases /path/to/bases`。分类请求的 `input` 使用 `state`、`question`、`options`，应答给出从零起算的 `option_index` 和概率。

生成请求以原生 `messages` 和顶层工具表 `input.tools` 提交。插件自动应用该模型的 chat template。部署方也可用 `--chat-template FILE` 注册替代模板。历史的 assistant 调用、tool 返回和可见摘要应保留原始角色及字段。

## 启用分页 KV 与前缀复用

重建本项目原生算子后，用带 Triton 的 CUDA PyTorch 环境运行。下面从单个 Qwen3.5-0.8B GPU 部署生成分页计划，回归程序自动构造同权重、同分块的连续布局对照。

```bash
python "$MODEL_PACKAGES/tools/build_native.py"
python src/products/muxrt/tools/catalog.py ~/models/Qwen3.5-0.8B --gpu-only --kv-page-tokens 8 --kv-pool-mib 32 > runs/paged.json
python -m replays.plugins.paged_model runs/paged.json runs/paged-result.json
```

`--kv-pool-mib` 限制该实例分配的物理 KV 页。全注意力按页表读写 KV，线性注意力保存递归状态。若要跨请求复用，生成清单时另加 `--prefix-cache-mib 104 --prefix-share-scope local`，可信调用方在 `input.prefix_share_scope` 传相同值。该标签表达部署方的共享约定，调用方身份由接入层确认。索引限于单一实例，保留预算按快照引用的唯一底层张量计算。它与页池预算有重叠，静态准入保守预留两项额度。请求的 trace 可查看 `prefix_hit_tokens`、`prefix_snapshot_bytes` 和 `kv_pages`。此路径当前支持生成与 next-token 的前缀恢复。[分页实测](acceptance.md#rtx-5060-ti-上的分页与前缀复用)

纯 CUDA 分页计划可以加 `--prefix-host-mib 96`。清单给该实例增加 96 MiB 初始主存额度。快照按需分配，整机调度器可收回未用额度；主存仍紧张时，worker 在安全点淘汰最近最少使用的快照并解除对应映射。后续写回出现空间需求时，调度器可在有余量时按需归还。默认主存层关闭。启用后，默认只在显存驱逐时写回至少成功复用过一次的快照，`--prefix-host-min-hits 0` 允许写回全部候选快照。写回同步完成，下次同共享域请求按需恢复；有历史耗时样本时会比较恢复与重算开销。trace 中的 `prefix_lookup.source` 表示本次选用的层，`restored_bytes` 表示从主存恢复的数据量，`host_prefix_cache` 记录累计写回量与耗时。[三种策略的真机对照](acceptance.md#whisper-启动期间的分层前缀缓存) · [NPU 启动与主存归还](acceptance.md#npu-冷启动时回收另一个模型的主存前缀)

共享前缀可用 `--prefix-checkpoint-tokens N` 单独设置完整状态的保存间隔。默认值 0 表示在每个尚有后续输入的 prefill 步结束时尝试保存。正值按输入位置的整倍数保存；执行器可以为此缩短分块。KV 页宽仍由 `--kv-page-tokens` 控制。共享请求首个 prefill 步的 `resources.prefix_lookup` 提供以下字段。

| 字段 | 含义 |
| --- | --- |
| `matched_tokens` | 输入与前缀索引一致的 token 数，包含压缩边内部的部分匹配 |
| `restored_tokens` | 全部相关层均已保存、实际恢复的位置；计算末位输出时保留至少一个输入 token |
| `matched_tokens_to_replay` / `remaining_prefill_tokens` | 已匹配部分中仍需计算的 token 数，以及整条输入仍需计算的 token 总数 |
| `resident_bytes` | 这次恢复的快照按物理内存域统计的底层存储字节数。共享页已计入页池，汇总实例内存时须去重 |

`resources.kv_pages` 将已失去逻辑引用的页分为 `pending_device_bytes` 和 `releasable_bytes`。前者还有 GPU 操作在途，同一页池可在依赖事件后复用原址；后者可以从页池移除。调度器以实际归还回执更新设备额度。[分支回放与并发读者实测](acceptance.md#混合前缀的恢复边界与并发读者)

单 GPU 部署可用 `--kv-initial-mib` 单独设置启动时授予的 KV 额度。`--kv-pool-mib` 是该实例可申请的上限。例如下例允许从 0 开始，按下一步的实际层形状、数据类型和尾页占用申请容量。省略初始额度时沿用原先的整池预留行为。

```bash
python src/products/muxrt/tools/catalog.py ~/models/Qwen3.5-0.8B --gpu-only --context 768 --chunk 12 \
    --kv-page-tokens 8 --kv-pool-mib 512 --kv-initial-mib 0 > runs/elastic.json
python -m replays.runtime.cache_start runs/elastic.json runs/elastic-result.json
```

共享服务在调度账本和设备可用量都允许时授额。请求在 `cache_wait` 安全点可取消，此时已提交的 token 数保持不变。后台可以从空闲页让出容量，同一实例也可在显存紧张时减少可重载权重。直连 SDK 的宿主通过 `Executor::trim_memory` 读取确认归还量，通过 `Executor::grant_cache` 授予已预留的容量。遇到 `cache_wait` 时，所需增量位于 `telemetry.requested_cache_mib`，授额后再次调用 `step`。[SDK 示例](../src/products/muxrt/examples/cache_budget.rs) · [同卡调度与合批记录](../replays/evidence/small-gpu/elastic-cache.json)

## 在同一 GPU 运行中文嵌入与语音转写

用安装了 PyTorch、safetensors 和 Transformers 的 Python 生成清单，执行器会用同一 Python 启动插件。BGE 和 Whisper 的模型前向在本项目的任务插件中实现。分词、声学特征提取和张量算子使用基础库。

```bash
mkdir -p runs
python src/products/muxrt/tools/catalog.py ~/models/bge-small-zh-v1.5 ~/models/whisper-tiny --gpu-only > runs/tasks.json
echo '{"id":"e1","model":"bge-small-zh-v1.5","task":"embedding","input":{"texts":["如何查询快递？","可以通过运单号查询物流。"]}}' | target/release/muxrt run runs/tasks.json
```

嵌入请求接收 1 至 8 条文本，每条含特殊 token 最多 512 个位置，按输入顺序返回归一化的 512 维向量。Whisper 接收一个最长 30 秒的音频片段，输入为 16 kHz 单声道有符号小端 16 位 PCM 的 Base64 和已知语言代码。下面通过同一个引擎入口转写英文录音，中文录音使用 `zh`。

```bash
python - /path/to/16k-mono.wav <<'PYASR' | target/release/muxrt run runs/tasks.json
import base64, json, sys, wave
with wave.open(sys.argv[1]) as audio:
    assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
    pcm = base64.b64encode(audio.readframes(audio.getnframes())).decode()
print(json.dumps(dict(id="s1", task="asr", model="whisper-tiny", trace=True,
                      input=dict(language="en", sample_rate=16000, pcm_s16le=pcm))))
PYASR
```

每次解码一步后，执行器保留当前会话的自注意力 KV 和音频交叉注意力 KV，并将设备交还给调度器。清单可用 `phase_work_mib` 声明阶段工作区额度。执行器在安全点报告 `next_phase`，调度器在下一次派发前检查可用额度，轨迹的 `reserved_work_mib` 记录本步授额。单行续算可使用已声明的下一阶段额度。扩为多行时按整批宽度重新准入，缺少相应批宽声明时使用完整的 `work_mib`。整段 ASR 的安全点为编码结束及每次解码结束。

### 增量音频

使用含 `asr-stream` 能力的清单。请求 `{"id":"mic","task":"asr-stream","input":{"sample_rate":16000,"language":"en","preview_interval_ms":4000}}` 创建会话。服务返回 `await_input`、从零起的 `next_sequence` 和 `partial`。每次返回后可在下一次 socket 调用发送一块。

```json
{"append_input":"mic","chunk":{"sequence":0,"end":false,"data":{"start_sample":0,"pcm_s16le":"AAA="}}}
```

`start_sample` 是从会话起点累计的样本偏移，PCM 格式同整段接口。最后一块设置 `end: true`；也可用空数据结束已经接收过音频的会话。校验拒绝的块可按原序号更正后重发。等待期间可通过原有 `cancel` 操作释放会话。SDK 提供 `Client::append_input` 和 `Executor::append_input`。

共享服务的 `deadline_ms` 从提交开始计时，包括等待下一块输入。到期后调用 `append_input` 会收到 `error_kind: "deadline"`、原计划和耗时。若取消尚待确认，`release_pending` 为 `true`，会话继续占用原额度。清理完成后可以取回一次 `release_pending: false` 的终止回执。原生 HTTP 的 `/muxrt/v1/input` 返回 504 并保留这些字段。规则同样适用于等待输入的外部模型包。[麦克风回放](../replays/evidence/small-gpu/stream-deadline.json)

当前 Whisper Tiny 插件每个会话接收最长 30 秒的语句。达到预览间隔时用已接收音频重新编码，返回的 `text` 替换上一版。结果带 `accepted_samples` 与 `transcribed_samples`，调用方可看到文本覆盖到哪个位置。最终文本按完整语句计算。其他架构可在自己的状态内增量更新声学特征、编码器状态或解码器状态。[真实音频回放](../replays/integration/audio_input.py)

## 运行中回收 GPU 权重

文本插件在安全点报告各内存域可重新装入的权重 MiB。调度器发现同卡准入有缺额时，可以请求持有者收缩驻留集，保留其会话状态。Qwen 与 Kev 按命名张量缓存已完成解包、反量化或适配的参数。执行器按缺口选择可独立重载的存储，保护活动 CUDA 图使用的地址。下次访问该层时仅从模型制品重读缺失的参数。需要成组重建的插件仍可将多个张量登记为一个回收单位。

在 `trace` 中可从 `resources.retained_weight_bytes` 和 `resources.transfers` 查看驻留字节与累计搬运。实例的 `last_weight_trim` 或 `last_memory_trim` 包含回收回执。若张量已释放但 CUDA 原生分配器仍保留显存段，执行器会查找活动块全部属于可重载权重的普通段。`segment_weight_bytes` 是为释放这些段而追加移出的权重字节，已包含在 `removed_weight_bytes` 中。调度器以回执确认的整 MiB 数授额。[同卡持续推理实测](acceptance.md#按权重张量回收与持续推理)

直连 SDK 的 `relocate_with_staging_limit` 接受主机快照张量的字节上限，目标执行器分别核对 CPU/GPU 会话额度后恢复状态。目标确认恢复时，会话归属即转移。目标已有同 ID 会话时，调用方会在导出前收到错误。恢复后若源进程无法确认释放，SDK 回收源进程，返回成功的迁移回执；其中 `retired_source.reason` 给出故障原因，`retired_source.lost_sessions` 列出该源实例上另外失效的会话。迁移的会话可在目标继续步进。

**显存压力解除后的权重恢复。** Qwen 与 Kev 通过运行时的 `WeightRenewal` 登记实际归还的权重额度。两个不同执行步都重读了同一对象时，插件在安全点报告恢复需求。共享调度器先为会话和工作区留出空间，逻辑预算与设备采样均有足够余量时才授额。压力持续时，请求沿原有流式路径完成。授额步从制品重建权重，后续访问可以直接命中 GPU 驻留集。在线请求可通过 `last_resident_grant` 查看对象和额度，离线 SDK 宿主可调用 `Executor::renew_resident`。

模型提供重建单个命名张量的回调。运行时跟踪归还额、重复访问以及已恢复的存储。对非整数 MiB 的权重，账本保留上次释放后仍由实例承担的字节；同批需要合并结算的参数可组成一个对象。逐项重建、核对布局大小并完成设备同步后整组发布。[通用权重恢复模块](../src/platform/python/runtime/weight_renewal.py) · [同卡循环回放与量化制品验收](acceptance.md#压力解除后恢复热权重)

### 多实例共同出借内存

内存域有缺额时，调度器先检查其他实例可撤回的空闲额度。需要释放物理存储时，它只考虑已经到达安全点、所在计算队列空闲的实例。对于一次派发涉及的各个缺额域，先核对可出借总量。交互策略优先保留被更早或同时到期的请求依赖且重建可能耗尽其时限的实例。等待外部输入或重建成本未知时也优先保留。在剩余可选实例中，单个实例能承担缺额就优先使用一个，否则分次向多个实例借。其余实例合计仍不足时，再向受保护实例借余量。收到每份回执后重新计算尚缺的额度，避免在其他队列重复发起同一笔回收。执行器可以在确认物理归还时附上该域新测得的可借量。连续到达的请求由此可以继续向同一个空闲实例借用。归还量为零时清除该域的可借量，等执行器在新的推理步重新报告。

执行插件可以随 `reclaimable_mib` 或 `reclaimable_weight_mib` 报告 `reclaim_reload_ms_per_mib`，按物理域给出每 MiB 可回收内容重建一遍的估计毫秒数。同组候选都提供估计时，交互策略优先向单位重建成本较低的实例借；已有策略可以通过 `Policy::reclaim_cost_key` 独立决定排序。缺少可比较估计时，保留优先使用其他实例以及同等额度按最近使用时间选取的规则。通过 `last_memory_trim` 或 `last_weight_trim` 可查看申请量、确认量和出借方报告的成本。

CUDA 命名权重缓存用装载可流式权重的耗时给出初值，成功恢复热权重后按重建字节数更新。包括包内重建代码、传输以及发布前的同步；访问频率和释放后的请求次数会影响最终代价。[三实例回放与量化格式对照](acceptance.md#多个实例共同满足同一次准入)

### 模型包使用 CUDA 权重缓存

Python 模型包可在 CUDA 目标中设置 `"provider_options": {"checkpoint_weights": {"cache_mib": 48, "stream_mib": 8}}`。前者是常驻预算中用于权重的部分，后者是每个执行阶段和批宽的工作区里预留给临时权重的部分。包仍须为激活、权重重建中的中间张量及算子保留足够的空间。

在 `load_model(context)` 中调用 `context["provider"]["checkpoint_weights"](sizes, materialize, max_live=2)`。其中 `sizes` 按参数名给出运行时 CUDA 存储的字节数，`materialize(name)` 按需从对应制品构造这个张量。一次装载可绑定一个权重缓存。包通过 `weights[name]` 访问权重，每个执行步开始时调用 `weights.begin_step()`，并将 `resident_pool_bytes`、`resident_demand`、`trim_memory` 和 `renew_resident` 接到自己的工作进程接口。包若还拥有其他可回收资源，应在这些接口中汇总各类资源的回执。[外部模型源码示例](../tests/fixtures/packed_lookup/muxrt_model.py)

`max_live` 是同一执行步内同时引用的临时权重数上界。模型跨步保存名称，在调用算子时获取张量，确保安全点没有继续引用可回收权重的视图或图实例。运行时将流式窗口按这个上界均分，较大的权重须能常驻，其他权重可随用随取。语音和嵌入的内置 CUDA 计划采用 8 MiB 窗口。以前生成的清单继续按原常驻方式运行，重新生成清单即可启用。可用 `options.weight_cache_mib` 单独限制这两种插件的权重缓存。[真机验收](acceptance.md#跨架构权重驻留与有限缓存冷启动)
