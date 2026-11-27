# Edge Runtime v0.1.0

这是面向 Linux PC 的端侧推理引擎，由 10 个运行时职责模块组成。离线优化与 RSI 评测归独立项目，引擎通过制品清单接收其产物。Rust 调度器接受多个应用和 Agent 的请求，决定由哪个模型实例在什么设备上执行、等待、复用或换出。执行器绑定一个模型版本和一份执行计划，逐步推进会话，在安全点交还设备。单应用也可以通过 Rust SDK 直接驱动执行器。

Qwen、Kev 的文本计算图、C++ 前向组织、会话缓存、模型内分层、派发和生命周期均在本仓库实现。张量计算调用 ATen / PyTorch 通用算子，权重读取使用 safetensors，分词与对话模板使用 Transformers 的本地 tokenizer。此版本的文本插件使用 Python 进程装载 C++ 算子及权重，因此部署该插件还需要 Python 和张量库。

- [固定产品需求与总架构图](docs/requirements.md) 涵盖生成、ASR、决策、embedding 和多种量化变体，定义整机调度与自研执行器的边界。
- [整体研发方案与阶段验收](docs/development-plan.md)
- [需求、模块、Git 提交及验收状态对照](docs/acceptance.md)
- [六模型与三路 4B 实测，含 KL 计时](docs/results.md)

## 接入不同架构

调度器只处理清单声明的任务、资源域、工作区和安全点。插件可以在一次调用返回结果，也可以反复请求输入、在不同阶段使用不同工作单位。执行器通过 `input_boundary.update` 返回可修订结果，通过 `output` 结束会话；`phase` 和 `work.unit` 的取值由插件决定。对存在输入上限或分块需求的模型，可声明 `context` 和 `chunk`。

仓库外的架构可用自己的 worker 程序实现 ABI，也可以复用 Python 会话驱动。下面的示例使用标量递归网络；输入是传感器观测值，输出是状态估计。可将整个示例目录移到仓库外运行。

```bash
mkdir -p runs
python tools/catalog.py examples/recurrent_sensor --catalog-adapter examples/recurrent_sensor/adapter.py > runs/sensor.json
cargo build --release --example stream_input --locked
target/release/examples/stream_input runs/sensor.json recurrent_sensor@cpu <<'JSONL'
{"id":"monitor","task":"filter","input":{"initial":0.2}}
{"sequence":0,"data":{"observations":[0.1,0.7]}}
{"sequence":1,"end":true,"data":{"observations":[-0.3]}}
JSONL
```

`--catalog-adapter` 可以重复提供。可信 Python 模块的 `describe(folder, options, devices, features, root)` 检查本架构所需的制品，识别成功时返回 worker 映射和候选计划列表，返回 `None` 则交给下一适配器。插件可用相对导入组织多个文件。采用公共会话驱动时，`load(plan)` 返回后端，`open(task, input)` 创建状态，`step(state)` 推进一步。需要增量输入的状态实现 `append(chunk)`，状态的 `close()` 释放资源。提交 `input_boundary` 后调度器保留会话额度，释放本步工作区，直到收到下一块输入、取消或超时。[外部架构示例](examples/recurrent_sensor/adapter.py) · [服务与 SDK 对照回归](tests/external_architecture.py)

支持连续合批的插件可在 `step_batch` 中按任务声明上限，在本步结果的 `batch_key` 中标明下一步兼容的形状或阶段。调度器只对同一实例、任务、优先级及兼容键的就绪会话组批。公共驱动将各会话状态交给后端的 `step_batch(states)`，按原顺序接收每条会话自己的结果。示例的 `filter-series` 以观测值更新递归状态，验证了不同长度序列可在同批中独立结束。已有文本插件可以继续使用 `decode_batch` 和 `decode_batch_ready`。

### 合批的内存与时间预算

计划可声明 `batch_work_mib` 数组，第 1 项对应一行，第 2 项对应两行，依次类推。每项包含与 `work_mib` 相同的全部物理内存域，给出该宽度下任何可执行步骤的临时工作区上限，单位 MiB。各域额度随宽度单调递增，未列出的宽度沿用 `work_mib`。例如某编码器计划在 GPU 上允许最多四行，四档工作区可分别填写 8、12、17、22 MiB。调度器保留各活跃会话的独立额度，同时为整批计一次工作区。每轮根据逻辑账本和探测到的可用内存决定能加入多少行。

交互策略会把批内请求最早的剩余时限用于选批。部署方也可在清单顶层设置可选的 `batch_slice_ms`，给单次合批设定软时间目标。执行记录按计划、任务、插件的下一阶段或兼容键及批宽分开，每次成功的热态派发采样一次。没有该宽度的样本时，先从较小宽度按行数估计，再回退到计划的 `step_ms`；没有可用估计时按资源额度选批。首行依然能够推进。轮转策略沿用自己的选批规则。启用 `trace` 可查看选定的 `batch_width`、`estimated_step_ms`、`batch_window_ms`、`reserved_work_mib` 和实际往返 `ms`。[单卡额度与重复回放](docs/acceptance.md#按显存额度阶段成本与时限选批)

## 先运行一个 CPU 示例

在项目根目录执行。此例需要 Linux、Rust/Cargo 和 Python 3。锁文件在 Rust 1.88.0 上通过构建。

```bash
cargo build --release --locked
cargo test --workspace --locked
target/release/edge run examples/linear/catalog.json < examples/linear/requests.jsonl
python3 tests/batch.py
python3 tests/registry.py
```

示例将两个输入向量投影并归一化，输出为 `[[1,0],[0,1]]`。每行请求和应答使用 JSON。并行调用用 `id` 关联应答。可用 `target/release/edge serve CATALOG /tmp/edge.sock` 启动 Unix socket 服务。Rust 应用使用 `edge::Client::submit/cancel`，单应用使用 `edge::Executor::load/start/step/cancel/relocate`。直连模式下调用方负责准入。共享服务默认使用交互优先，设置 `EDGE_POLICY=round-robin` 可切换策略。

### 按需启动、预热与故障查询

共享服务默认随请求启动实例。若某些实例需要提前就绪，在清单顶层的 `prewarm` 数组中按顺序填写计划 ID。调度器逐个检查设备兼容性、常驻容量和启动工作区；已加载的实例可以复用。超出可用容量的预热项会报告 `skipped_capacity`，装载或预热出错会记录具体原因，服务继续处理其他实例。请求驱动的加载保持原有的回收与换出策略。

每个计划可用 `load_work_mib` 声明各域的启动临时峰值。权重及捕获后留存的图计在 `resident_mib`。冷请求的装载与首步串行，按两者在每个域的较大临时峰值预留。预热名单不需要创建用户会话。若架构需要执行代表性计算，可在计划的 `warmup` 字段中给出该插件接受的配置。共享服务和 SDK 的冷加载均等到 `warmup(config)` 完成才就绪；省略配置则完成插件装载后就绪。例如 BGE 插件支持 `"warmup":{"texts":["预热编码器"]}`。其他架构可声明自己的输入或执行方式。

Rust 的 `Client::instances()` 或本机服务请求 `{"instances":true}` 返回各计划的状态、最近加载耗时及预热结果。某个 worker 退出时，服务回收进程、释放承诺资源，并向绑定到它的请求返回错误；尚未绑定的请求可选择其他兼容计划。清单顶层可配置 `"restart":{"backoff_ms":[250,500],"cooldown_ms":30000}`，这些也是默认值。连续前两次失败后分别等待 250 和 500 ms，之后每次失败进入 30 秒冷却；新请求在窗口结束后可以重新触发加载，成功完成一次推理即清除连续失败计数。输出已提交的旧会话需要可恢复的检查点才能继续，当前进程故障会结束受影响请求。[单卡进程故障回放](docs/acceptance.md#单卡预热实例退出与同卡会话隔离)

## 运行本地语言或决策模型

本机实测环境为 Python 3.12、PyTorch 2.8.0+cu128、Transformers 5.5.4、safetensors 0.8.0、C++17。CPU 和 CUDA 使用同一套前向。GPU 探测使用 nvidia-smi。将下例的模型目录换成本机路径。

```bash
export MODEL=/absolute/path/to/Qwen3.5-4B
mkdir -p runs
python tools/build_native.py
python tools/catalog.py "$MODEL" --context 2048 --chunk 32 > runs/catalog.json
echo '{"id":"q1","model":"Qwen3.5-4B","task":"chat","priority":5,"trace":true,"input":{"messages":[{"role":"user","content":"六乘七是多少？只写数字。"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":8}}' | target/release/edge run runs/catalog.json
```

`tools/catalog.py` 接受多个目录。传 `--decode-batch N` 可让多个就绪的贪心会话一起解码，在保持各自状态的同时共享 MLP 和词表矩阵计算。传 `--gpu-layers N` 可以额外生成最后 N 层在 GPU 的计划。指定 `request.plan` 可复现一份计划，省略 `model` 可按任务能力路由。服务支持相对时限 `deadline_ms`、物理设备列表 `devices` 以及 `quality={"suite":"面板指纹","score":最低分}`。每次只在可暂停边界重新派发，清单中的常驻、会话和工作峰值均以 MiB 计。部署其他上下文长度或批量时，需要相应校准资源预算。

Kev-27B 从完整权重读取决策头，Kev-0.8B、Kev-4B 还需要适配器训练时的 Base。运行 `python tools/adapter_base.py /path/to/kev-4b /path/to/bases` 可按决策头指定修订下载并核对分片。随后向 catalog 命令传入适配器目录及 `--bases /path/to/bases`。分类请求的 `input` 使用 `state`、`question`、`options`，应答给出从零起算的 `option_index` 和概率。

生成请求以原生 `messages` 和顶层工具表 `input.tools` 提交。插件自动应用该模型的 chat template。部署方也可用 `--chat-template FILE` 注册替代模板。历史的 assistant 调用、tool 返回和可见摘要应保留原始角色及字段。

## 启用分页 KV 与前缀复用

重建本项目原生算子后，用带 Triton 的 CUDA PyTorch 环境运行。下面从单个 Qwen3.5-0.8B GPU 部署生成分页计划，回归程序自动构造同权重、同分块的连续布局对照。

```bash
python tools/build_native.py
python tools/catalog.py ~/models/Qwen3.5-0.8B --gpu-only --kv-page-tokens 8 --kv-pool-mib 32 > runs/paged.json
python tests/paged_model.py runs/paged.json runs/paged-result.json
```

`--kv-pool-mib` 限制该实例分配的物理 KV 页。全注意力按页表读写 KV，线性注意力保存递归状态。若要跨请求复用，生成清单时另加 `--prefix-cache-mib 104 --prefix-share-scope local`，可信调用方在 `input.prefix_share_scope` 传相同值。该标签表达部署方的共享约定，调用方身份由接入层确认。索引限于单一实例，保留预算按快照引用的唯一底层张量计算。它与页池预算有重叠，静态准入保守预留两项额度。请求的 trace 可查看 `prefix_hit_tokens`、`prefix_snapshot_bytes` 和 `kv_pages`。此路径当前支持生成与 next-token 的前缀恢复。[分页实测](docs/acceptance.md#rtx-5060-ti-上的分页与前缀复用)

单 GPU 部署可用 `--kv-initial-mib` 单独设置启动时授予的 KV 额度。`--kv-pool-mib` 是该实例可申请的上限。例如下例允许从 0 开始，按下一步的实际层形状、数据类型和尾页占用申请容量。省略初始额度时沿用原先的整池预留行为。

```bash
python tools/catalog.py ~/models/Qwen3.5-0.8B --gpu-only --context 768 --chunk 12 \
    --kv-page-tokens 8 --kv-pool-mib 512 --kv-initial-mib 0 > runs/elastic.json
python tests/cache_start.py runs/elastic.json runs/elastic-result.json
```

共享服务在调度账本和设备可用量都允许时授额。请求在 `cache_wait` 安全点可取消，此时已提交的 token 数保持不变。后台可以从空闲页让出容量，同一实例也可在显存紧张时减少可重载权重。直连 SDK 的宿主通过 `Executor::trim_memory` 读取确认归还量，通过 `Executor::grant_cache` 授予已预留的容量。遇到 `cache_wait` 时，所需增量位于 `telemetry.requested_cache_mib`，授额后再次调用 `step`。[SDK 示例](crates/edge/examples/cache_budget.rs) · [同卡调度与合批记录](evidence/small-gpu/elastic-cache.json)

## 在同一 GPU 运行中文嵌入与语音转写

用安装了 PyTorch、safetensors 和 Transformers 的 Python 生成清单，执行器会用同一 Python 启动插件。BGE 和 Whisper 的模型前向在本项目的任务插件中实现。分词、声学特征提取和张量算子使用基础库。

```bash
mkdir -p runs
python tools/catalog.py ~/models/bge-small-zh-v1.5 ~/models/whisper-tiny --gpu-only > runs/tasks.json
echo '{"id":"e1","model":"bge-small-zh-v1.5","task":"embedding","input":{"texts":["如何查询快递？","可以通过运单号查询物流。"]}}' | target/release/edge run runs/tasks.json
```

嵌入请求接收 1 至 8 条文本，每条含特殊 token 最多 512 个位置，按输入顺序返回归一化的 512 维向量。Whisper 接收一个最长 30 秒的音频片段，输入为 16 kHz 单声道有符号小端 16 位 PCM 的 Base64 和已知语言代码。下面通过同一个引擎入口转写英文录音，中文录音使用 `zh`。

```bash
python - /path/to/16k-mono.wav <<'PYASR' | target/release/edge run runs/tasks.json
import base64, json, sys, wave
with wave.open(sys.argv[1]) as audio:
    assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
    pcm = base64.b64encode(audio.readframes(audio.getnframes())).decode()
print(json.dumps(dict(id="s1", task="asr", model="whisper-tiny", trace=True,
                      input=dict(language="en", sample_rate=16000, pcm_s16le=pcm))))
PYASR
```

每次解码一步后，执行器保留当前会话的自注意力 KV 和音频交叉注意力 KV，并将设备交还给调度器。清单可用 `phase_work_mib` 声明阶段工作区额度。执行器在安全点报告 `next_phase`，调度器在下一次派发前检查可用额度，轨迹的 `reserved_work_mib` 记录本步授额。批量计划按批宽预留，缺少批宽声明的计划继续预留完整的 `work_mib`。整段 ASR 的安全点为编码结束及每次解码结束。

### 增量音频

使用含 `asr-stream` 能力的清单。请求 `{"id":"mic","task":"asr-stream","input":{"sample_rate":16000,"language":"en","preview_interval_ms":4000}}` 创建会话。服务返回 `await_input`、从零起的 `next_sequence` 和 `partial`。每次返回后可在下一次 socket 调用发送一块。

```json
{"append_input":"mic","chunk":{"sequence":0,"end":false,"data":{"start_sample":0,"pcm_s16le":"AAA="}}}
```

`start_sample` 是从会话起点累计的样本偏移，PCM 格式同整段接口。最后一块设置 `end: true`；也可用空数据结束已经接收过音频的会话。校验拒绝的块可按原序号更正后重发。等待期间可通过原有 `cancel` 操作释放会话。SDK 提供 `Client::append_input` 和 `Executor::append_input`。

当前 Whisper Tiny 插件每个会话接收最长 30 秒的语句。达到预览间隔时用已接收音频重新编码，返回的 `text` 替换上一版。结果带 `accepted_samples` 与 `transcribed_samples`，调用方可看到文本覆盖到哪个位置。最终文本按完整语句计算。其他架构可在自己的状态内增量更新声学特征、编码器状态或解码器状态。[真实音频回放](tests/audio_input.py)

## 运行中回收 GPU 权重

文本插件在安全点报告各内存域可重新装入的权重 MiB。调度器发现同卡准入有缺额时，可以请求持有者收缩驻留集，保留其会话状态。执行器同步设备、释放权重并尝试把分配器空闲空间归还驱动；整机额度只减少实际确认量。活动投影图引用的存储在后续重放期间保持有效。被移出的层在后续计算时按需搬运。

在 `trace` 中通过 `resources.retained_weight_bytes`、`resources.transfers` 和 `instance_lifecycle[计划ID].last_weight_trim` 查看权重字节、累计搬运和回收确认。直连 SDK 的 `relocate_with_staging_limit` 接受主机快照张量的字节上限；目标执行器分别核对 CPU/GPU 会话额度后恢复状态。

## 插件与分发

| 入口 | 接口和状态 |
|---|---|
| `crates/contracts`、`crates/dispatch` | 模型计划、任务能力和硬件约束；队列、物理资源账本与可替换调度策略 |
| `crates/edge` | 嵌入式 Rust SDK、本机服务、实例生命周期、独立 worker 通信、按摘要缓存的制品 |
| `native/block.cpp`、`plugins/qwen` | 自研混合注意力与递归前向、按层驻留与传输、每会话的状态、语言／决策头 |
| `plugins/drafts` | 可选草稿模块。计划中 `options.draft.path` 指向插件文件，目标端验证并提交接受的前缀 |
| `plugins/devices` | 实例本地 CUDA 图缓存。用 `options.cuda_graph_buckets=[1,2,4]` 开启常驻词表投影的捕获与重放 |
| `plugins/memory` | 可选 n-gram 记忆。模型须提供 `edge-ngram-gate-v1` 描述、词表映射、表和学习投影。由 `options.engram` 指定 |
| `tools/variant.py`、`fidelity.py`、`iterate.py` | 离线候选生成、固定教师观测、每轮测量与验收判定 |

worker 的 ABI 1 以 JSONL 提供 `hello/load/open/tick/cancel/unload`。支持批终结任务的插件可在计划中声明 `batch` 并实现 `batch` 操作。支持连续解码的实例还提供 `tick_batch`。支持迁移的插件还提供 `export/restore`。同一实例共享模型权重，不同会话分别持有 KV 与递归状态。设备后端的 ABI、驱动和架构能力由清单的 `features/requires` 匹配。CLI 可只加载 CPU 示例插件。

`tools/publish.py OBJECT_DIR URL ROLE=FILE ...` 为权重、tokenizer、运行时或算子分别生成 SHA-256 对象。将返回的映射放进可信计划的 `release`，通过 `@release/相对路径` 引用各角色。首次使用从源拉取并校验，完整版本原子就绪，实例绑定该版本。相同对象可复用，切回旧清单可回退。缓存位置由 `EDGE_CACHE` 指定。仓库的分发测试使用本机 HTTP 服务，并验证了断网重启与摘要错误。

## 外部离线评测的历史复现方法

独立数据仓库 prefill-bank-v2 包含 47,042 条普通参考输出、1,534 条 Agent 轨迹和 21,304 个决策位置。以下假设两个项目相邻，先用目标部署模板渲染一次。每次更换 tokenizer、模板或模板参数，都要重新渲染并建立对应的教师分布。

```bash
export BANK="$(realpath ../prefill-bank-v2)"
mkdir -p runs/panel
python "$BANK/render.py" --tokenizer "$MODEL" --template-kwargs '{"enable_thinking":false}' --output runs/panel/flat.jsonl
python "$BANK/agentic/replay.py" --tokenizer "$MODEL" --panel "$BANK/agentic/quick.json" --template-kwargs '{"enable_thinking":false}' --output runs/panel/agent.jsonl
python tools/select_gate.py runs/panel/flat.jsonl runs/panel/agent.jsonl runs/gate
python tools/fidelity.py "$MODEL" "$BANK" runs/gate/flat.jsonl runs/gate/agent.jsonl runs/teacher
python tools/iterate.py "$MODEL" "$BANK" runs/gate/flat.jsonl runs/gate/agent.jsonl runs/teacher/teacher.jsonl.gz runs/teacher/report.json runs/int8 --int8 --min-score 95 --max-prefill-ratio 1.2
```

快筛默认按输入长度从每个普通领域和 Agent 来源各取一条，当前共 22 条。`--paired` 保留所选 Agent 决策的不同历史视图。完整 quick 为 96 条普通输入和 24 个 Agent 输入，另外有 confirmation、holdout 和 long 面板。每个候选共用同一教师缓存。上例的 95 分和耗时比 1.2 是演示门槛，调用方应设定自己的质量与性能目标。

在每个目标 token 前一位置读取教师的 Top-128 个 ID，再从候选完整词表读取这些 ID 的概率，其余词合为第 129 桶。逐位置计算 `KL(P教师 || Q候选) = Σ p × ln(p/q)`。普通题按题目、领域聚合；Agent 按历史视图、事件、episode、来源聚合。两组 KL 各占 50%，保真度为 **100 × exp(−综合 KL)**。参考答案 PPL 用参考 token 的平均负对数概率取指数。纯 KL 算术、概率提取、协议校验评分、模型前向和墙钟时间分别保存。基于同一模型教师的 100 分是自比较基准。自由生成答案正确率及 Agent 闭环成功率由 `tools/task_eval.py` 另记。

候选可独立使用 `--keep 0.875`、`--int8` 或两者组合。生成器同步裁剪 gate/up 行和 down 列，量化按输出行保存 INT8 与 scale，当前在载入时解量化为 BF16 计算。通过门槛后，`tools/register.py CATALOG PLAN CANDIDATE OBJECTS URL NEW_CATALOG` 将候选、质量标签和证据注册成新版本。只安装推理组件的设备无需携带测评题库或离线工具。
