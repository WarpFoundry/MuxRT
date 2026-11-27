# 需求、实现与提交对照

仓库从 `ca3880c` 独立建立。下表按桌面定稿的需求组织，提交号可以直接用于 `git show <提交号>`。完整顺序用 `git log --reverse --oneline` 查看。源码、真机结果和硬件协议测试分别保留，以便后续迭代单独复测发生变化的模块。

| 需求项 | 模块与验证 | 对应提交 |
|---|---|---|
| 独立项目、架构图、组件职责与四项主协议 | `docs/requirements.md` 固定原需求；Rust 类型描述请求、模型能力、资源及进度 | `ca3880c`、`2a53389` |
| 两个可独立使用的核心 | `dispatch` 管理整机；`edge::Executor` 直接驱动模型；`Client` 可通过服务提交与取消 | `a40bdac`、`e9a43ff`、`445f98d` |
| 多应用、多 Agent、多模型并发 | 每个运行实例独立进程；跨物理设备并行、同一计算设备按安全点交还；真实 CPU 分类与 GPU 生成并行 | `68639d6`、`6f4e7ae`、`db556fe` |
| 模型、能力、设备、版本、质量路由 | 清单任务类型、物理设备标签、质量分套件、版本化计划，允许请求固定具体版本 | `2a53389`、`804c545`、`d1a6775` |
| 优先级、公平性、取消与时限 | 优先级和等待轮数共同排序，轮转策略可替换；排队超时和运行中安全点取消分开处理 | `b65c2b5`、`804c545` |
| 按能力合批与会话隔离 | 终结型任务可声明最大批量，embedding 支持跨请求合批、独立错误与返回；普通贪心生成支持对就绪会话连续合批，KV 与递归状态分别保存，三条不同长度请求经真机核对 | `544cff7`、`e1bc095`、`f237b2f`、`56d3f4c` |
| 整机资源准入、驻留、反馈 | CPU 与 GPU UUID 各自计账；区分常驻、会话、临时峰值；反馈包括执行器 RSS、CUDA 峰值、首次派发及在途区间 | `7b920a9`、`1817360`、`b66d0b4`、`94fc921` |
| 换入换出、故障释放 | 策略可权衡重载成本与最近使用；子进程退出确认后返还预算。通过冷加载、卸载、重载及超时故障实测 | `be85164`、`c6a0059`、`fed659d` |
| 真机调度指标 | 保留前台等待／响应 P95、后台完成量、调度轨迹、执行器峰值和策略比较。整机预算与执行器峰值使用不同口径 | `f05709d`、`5b6b4da`、`db556fe` |
| 模型前向、KV 与递归状态 | C++ 自研混合注意力、递归、MLP；支持分块续算、映射权重、按预算留存与分层流式加载 | `332e093`、`1d4c8bf`、`544cff7` |
| 任务头与输入格式 | Qwen 生成、Kev 指针头，CPU embedding 示例；可使用模型原生模板或单独分发的 Jinja 模板 | `6e8caef`、`fae426f`、`4f44a29`、`aa3da77` |
| 模型内异构、状态迁移 | 固定计划逐层 CPU/GPU 放置；直连 SDK 可在安全点迁移状态，核对目标模型版本、导入成本及原序列结果。共享调度服务默认绑定会话到原实例 | `8f6c7ec`、`5d575ec`、`41b794e` |
| 可独立替换算子 | 支持指定层的 MLP 算子替换，其余层沿用原计划。示例仅替换最后一层，BF16 输出逐元素一致。入口为 `options.mlp_operator={path,layers}` | `e8e93a5`、`2b4847c` |
| 单独投机解码插件 | 可部署独立草稿文件。n-gram 实现依剩余内存、活动会话、接受率、实测草稿和验证时间调整预算；目标端批量验证并保留已确认状态。EAGLE 类学习草稿可按此接口扩展 | `d8232a5`、`fb68c4c`、`4e94065` |
| CUDA Graph 与 Engram 类扩展 | 常驻词表投影的形状分桶、捕获、重放及计时经 GPU 验证；模型专用词表映射、表、投影、预取、缓存及同步经 CPU/GPU 固定测试表验证 | `d96aff8`、`b49bc5b`、`fb68c4c`、`0b01707` |
| 设备探测与兼容性 | CPU/GPU/分层执行有真机结果。Intel NPU 有原生图执行和共享主存实测，TPU 有调度协议测试 | `4bcbfca`、`d1a6775`、`1ee507a` |
| 云端按需交付 | 可信清单可分别引用权重、算子、运行时、执行计划和证据；内容寻址、完整性校验、版本隔离、离线复用和回退 | `ea83c54`、`9389282`、`9d5c378`、`0883201` |
| 六模型与两套 27B | 三个语言模型执行生成，三个 Kev 模型按决策任务测试。每个模型独立进程记录 setup、各执行步耗时、峰值 RSS 和显存 | `a9033ee`、`fae426f`、`097bdb4` |

## 首版 GPU 与 NPU 验收矩阵

| 要求 | 当前证据 | 状态 |
|---|---|---|
| 纯 GPU 执行 | RTX 5060 Ti 已运行 Qwen、Kev、Whisper 和 BGE。模型输出、资源额度和混合回放见下文。 | 已有真机证据 |
| NPU 发现与访问 | 本机 Core Ultra 7 265K，PCI `0000:00:0b.0`、`8086:ad1d`，驱动 `intel_vpu`，节点 `/dev/accel/accel0`。临时节点 ACL 下实际取得图扩展 1.14；撤权后重新打开返回 `EACCES`。 | 实机访问与恢复均已验证 |
| 插件注册、禁用与共享域准入 | 仓库外协议插件给同一递归模型追加第二份计划，经 SDK 与服务实际执行协议样例；探测失败的兄弟插件单独报告。Rust 调度回归验证两个计算队列共用主存，容量为 109 / 110 MiB 时，同一负载分别等待 / 并行。运行在 CPU 上的协议样例单独记录。[证据](../evidence/device-plugins.json) | 插件与调度协议已验证 |
| 纯 NPU 模型推理 | MNIST-12 的 SDK 与共享服务输出一致，10 项分值的最大绝对误差为 0.05233。 | 固定形状 FP32 I/O 通过。[数值与驱动证据](../evidence/intel-npu/gpu-npu.json) |
| 同机跨设备调度 | GPU 生成期间执行 16 次 NPU 分类；核对无指派时匹配 NPU、固定设备、主存不足排队、取消及双向进程故障隔离。 | 两设备两模型并发以及同一版本按显存额度、质量条件择设备均已验证。[并发准入](../evidence/intel-npu/admission.json) · [同版本择设备](../evidence/intel-npu/same-model-routing.json) |

## 2026-11-27 补充需求的验收状态

| 目标 | 当前证据与待验证范围 |
|---|---|
| ASR 与决策、生成共享整机资源 | 已有 Qwen 生成、Kev 决策和 CPU embedding 的执行记录。单 GPU Whisper 片段转写与 BGE 交错运行已验证，证据见下文。四类任务在同一服务、同一 GPU 的短混合回放已通过。增量音频已同整段转写逐 token 核对，实时到达的四任务回放见下文。长时间稳定性仍待验收。 |
| 跨任务选择多种量化变体 | 已有 Qwen 4B MLP 逐行 INT8 的数值和运行记录。更多格式、设备与任务的兼容性、实际算子路径、质量约束和选择结果须按组合验证。 |
| 优化变体的缓存计划与隔离 | 已有 4B MLP 剪枝与权重量化的质量及耗时记录。Qwen 0.8B 已通过同变体分页与连续对照。验收需分别覆盖仅改权重精度、仅裁 MLP、改变 KV 头结构、改变 KV 精度，并覆盖组合变体。以该变体独立冷算核对跨页续算和快照恢复，再与原始模型比较质量退化。检查切换变体后相同前缀不会错误命中，并核对页池实际分配与调度估算。 |
| 多模型并发缓存上限与共享页生命周期 | 已有同设备多实例资源账本。独立页池、Radix 索引与 PagedAttention 共用物理 KV 页已通过 Qwen 0.8B 验证。待验收多模型持续压力。固定设备预算，持续交错创建、分叉、取消并结束多模型会话；验证命中后共享页只计一次、尾页写入隔离、在途页安全、其他模型无错误命中，并分别核对池内空闲和实际归还设备的字节。 |
| CPU、GPU 与混合放置的缓存 | 已有逐层 CPU/GPU 放置和 SDK 安全点迁移记录。统一驻留和搬运统计已接入四类回归负载。分域页池与权重、会话状态并发迁移待验证。在同机并行提交三类计划，分别限制主存与显存，对照每域实际峰值、边界传输量、前缀冷热命中后的恢复时间与输出。触发主存不足、迁移取消和重试，验证在途双份占用、无提前归还和恢复一致性。 |
| 多模型阶段峰值与弹性额度 | 单 GPU 已验证按阶段授额、活动会话的权重回收以及跨模型释放空闲前缀快照。长期动态压力与静态策略的对照仍待验收。用同一到达轨迹对照静态分额与动态分配，交错 ASR 周期输入、决策突发、长 prefill、decode、图捕获及权重预取；分别施加主存、显存和外部占用压力。记录超预算次数、估算与实测峰值、前台超时率、后台完成量、归还延迟及换入换出次数。核对释放后重试、图失效和连续会话输出。 |
| 按需启动与进程故障隔离 | CPU 示例经服务 socket 验证无请求时没有模型进程、指定单实例拉起、另一实例在推理中退出后健康实例继续返回相同结果且无需重载。[隔离回归](../tests/instance_isolation.py)；[启动超时回归](../tests/failure.py)验证故障子进程回收后排队实例可运行。已用单 GPU 验证预热名单、独立失败退避和同卡流式会话继续执行。[真机隔离记录](#单卡预热实例退出与同卡会话隔离) |

## 本版的验收边界

共享服务支持终结任务合批及普通贪心 decode 的连续合批。当前跨会话共享 MLP 和词表计算，每条序列的注意力与递归仍按其历史单独推进，prefill 按单会话分块。投机解码实测使用提示词查找草稿，尚无学习型 EAGLE 草稿权重实测。CUDA Graph 当前覆盖词表投影。Engram 使用本项目定义的表和门控投影协议，真实训练权重仍需模型方提供。Intel NPU 已验证固定形状的完整分类图。动态形状、跨后端状态迁移与 TPU 真机执行仍待验证。可独立运行的 Rust SDK 和调度服务已完成；Qwen/Kev 文本插件部署仍需要 Python、ATen/PyTorch 和 tokenizer 依赖。

面板分数用于固定输入回归。任务成功率试验由三道算术题和两个真实工具闭环组成，适合验证调用路径。跨机器性能外推、生产负载稳定性以及大规模自由生成准确率还需要对应评测。

## 外部优化与评测的历史联调记录

以下提交用于追溯变体和质量数据的来源。引擎产品验收覆盖已发布变体的装载、执行和路由。

| 外部工作 | 历史证据 | 对应提交 |
|---|---|---|
| 离线模型与硬件候选 | 全宽融合、结构化 MLP 剪枝、逐行 INT8、CPU/GPU 分区。保留候选布局、参数、底座权重摘要与真实资源测量 | `e8e93a5`、`b52dcad`、`8f6c7ec`、`383bc85` |
| 每轮剪枝或量化快速反馈 | 生成候选、固定教师快筛、调用方指定门槛、记录判定，只有验收通过才能走候选发布。单独量化与单独剪枝分别实测 | `122dcad`、`6382d5c`、`c6589bd`、`ff95aa9`、`6a62908` |
| 独立多领域、Agent 轨迹及模板评测 | 复用同级 prefill-bank-v2 的独立 Git 历史及快测／确认／保留／长上下文面板；冻结模型对应的可见历史、工具、目标区间和教师缓存 | 评测仓库 `cc2ef49`；本仓库 `122dcad`、`57820c8` |
| 三路 4B 数值、计时和准确率 | 120 条／4,749 位置，保存 KL、PPL、模型前向、观测、算术与协议评分时间。另测普通生成冷／热态、精确匹配与工具闭环 | `22e063a`、`0a6221e`、`c54d86e`、`a54fafd`、`053b400`、`ab2d17d`、`4614fc1`、`f5259f6`、`a99013f` |

## 单 GPU 小模型首轮记录

下载的多语种 Whisper Tiny 与中文 BGE-small-zh-v1.5 均使用 safetensors，保存在本机模型目录。逐文件校验上游固定修订；权重 SHA-256、修订和单次推理结果见[离线参考记录](../evidence/small-gpu/reference.json)。[Whisper 模型卡](https://huggingface.co/openai/whisper-tiny) · [BGE 模型卡](https://huggingface.co/BAAI/bge-small-zh-v1.5)

参考程序在 CUDA 上运行 Transformers 的已发布模型，用于后续自研插件核对。Whisper 使用 16 kHz 单声道整段录音，BGE 使用中文查询、相关和无关候选，以 CLS 池化后归一化。计时包含 GPU 同步，排除装载和输入预处理。此参考记录只涵盖独立参考路径。引擎插件的后续结果见下文。[音频样本](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav)

```bash
HF_HUB_OFFLINE=1 python tests/reference_small_models.py ~/models /path/to/jfk.wav /tmp/reference.json
```

自研服务用 Qwen 0.8B 和 Kev 0.8B 在同一块 RTX 5060 Ti 上回放。正常预算下，前台决策在后台生成的两步之间完成，生成续跑结果与独占参考逐 token 一致。受限预算取两份计划各自单独运行所需额度的较大值 2572 MiB。两实例的常驻承诺之和超过此值；后台取消后，服务卸载生成实例、归还其 1712 MiB 显存承诺并完成前台决策。归还值来自调度账本。两次决策耗时均为单次端到端观测，受限场景包含等待和模型换入。[同卡交错轨迹](../evidence/small-gpu/coexist.json) · [受限额度轨迹](../evidence/small-gpu/limited.json)

复现时使用装有张量依赖的 Python、匹配 Kev 修订的 Base，以及 README 中的本地构建。两个回放依次执行。

```bash
python tools/catalog.py ~/models/Qwen3.5-0.8B ~/models/kev-0.8b --bases /path/to/bases --gpu-only --chunk 12 > /tmp/small-gpu.json
python tests/gpu_replay.py /tmp/small-gpu.json /tmp/coexist.json
python tests/gpu_replay.py /tmp/small-gpu.json /tmp/limited.json --limited
```

### 自研任务插件与阶段准入

在 RTX 5060 Ti 上通过共享调度服务运行 BGE-small-zh-v1.5 和 Whisper Tiny。三条变长中文文本输出形状为 3 × 512，与独立参考逐元素最大绝对误差为 0。11 秒英文录音的最终转写与参考文本一致。两个实例都已预热，本次轨迹中 ASR 在第 27 轮编码，在第 52 轮结束；优先级较高的嵌入请求在第 31 轮执行。编码工作区额度为 256 MiB，解码每步为 64 MiB，两者是计划承诺值。Rust 调度回归另覆盖可用容量低于下一步所需额度时等待、恢复后派发。[自研引擎原始轨迹与参考核对](../evidence/small-gpu/task-plugins.json)

复现时先按 README 生成两个模型的 GPU 清单，再执行 `python tests/small_gpu_tasks.py ~/models runs/tasks.json /path/to/jfk.wav /tmp/task-plugins.json`。这组数据覆盖短片段、已知语言、贪心解码和批内不同文本长度。

### 调度器的四类真实工作负载回归

使用一个服务进程和一份 GPU 清单，先串行取得四项输出，再提交后台自回归请求，100 ms 后并发提交 ASR、嵌入和决策请求。三个前台请求均在后台生成开始与结束之间执行完毕；四项结果逐项等于同服务单独派发时的输出。另核对 ASR 参考文本、嵌入维度与相似度、Kev 选项及自回归 token 序列。此处记录预热后的单轮功能回归。[完整派发轨迹与输出摘要](../evidence/small-gpu/four-tasks.json)

调度服务对实时余量携带采样开始时间。在新请求及按阶段授额的工作项准入时，扣除尚在执行的工作区，以及采样时尚未确认的常驻和会话预留；终结任务合批时每个新增会话都计入。这个机制按内存域计算，使用计划授额的 MiB 数。独立 Rust 用例覆盖不同计算设备共用主存、加载期间采样滞后和后续采样恢复准入。

复现时使用 README 指定的模型运行环境和与 Kev 适配器修订匹配的 Base。

```bash
mkdir -p runs
python tools/catalog.py ~/models/{whisper-tiny,bge-small-zh-v1.5,kev-0.8b,Qwen3.5-0.8B} --bases /path/to/bases --gpu-only --chunk 12 > runs/four.json
python tests/four_gpu_tasks.py runs/four.json /path/to/jfk.wav runs/four-result.json
```

### 在不中断会话的情况下归还设备容量

Qwen/Kev 共享的文本执行器可在安全点释放可重载的 CUDA 权重。整机调度器按相同内存域的缺额选择实例，通过执行器确认更新额度。确认量取移除的去重权重存储字节和 CUDA 分配器实际归还字节两者的较小值，向下取整到 MiB。投影图持有的权重按底层存储保护，同实例的其他可重载权重仍可释放。低于所需额度的确认只能释放实际确认部分；没有足够权重可回收时仍可执行原有卸载策略。

本机 4348 MiB 显存预算下，保留后台会话给前台决策准入还差 96 MiB。一次回收移除 122927296 字节权重，CUDA 分配器归还 157286400 字节，整机账本确认 117 MiB。后台继续运行后，权重驻留从 996229824 字节降至 873302528 字节，48 个输出 token 与独立运行相同。该路径按需从权重文件重新装入，累计传输量也随执行轨迹记录。[原始结果](../evidence/small-gpu/weight-trim.json)

复现使用仅含两个 0.8B 模型的单 GPU 清单，执行 `python tests/weight_trim.py CATALOG /tmp/weight-trim.json`。Rust 准入用例覆盖等待回收确认、部分确认和零确认。

SDK 的 `relocate_with_staging_limit` 可为快照张量指定主机暂存字节上限。导出先计算所有稠密目标张量的总量，再逐项复制；导入按实际层放置检查目的实例每会话各域预算。源和目标在恢复确认前同时保留有效资源。额度记录覆盖张量负载，文件元数据和序列化库内部开销另计。使用两个绑定同一 GPU 的执行器和同一请求，0 字节暂存额度被拒绝，随后用 128 MiB 重试同一源会话，实际暂存及恢复均为 19685376 字节，后续输出与独立执行一致。[SDK 迁移结果](../evidence/small-gpu/bounded-relocate.json)；复现命令为 `cargo run --release --example relocate -- CATALOG SOURCE_PLAN TARGET_PLAN REQUEST_JSON --check-staging`。


对照 MNN 的父子分配、vLLM 的块引用和 llama.cpp 的设备完成边界后，将 CUDA Graph 保护范围从整个实例缩小到已捕获图引用的权重。视图指向同一底层存储时一并保护。启用投影图的同卡回放中，前后保持 508559360 字节受保护权重，其余权重释放后账本确认 117 MiB。图重放累计从 48 增至 96 次，累计捕获耗时保持不变，恢复输出与独立执行一致。[带图回收记录](../evidence/small-gpu/weight-trim-graph.json) · [上游源码与采用条件](development-plan.md#按问题选参考实现)

## RTX 5060 Ti 上的分页与前缀复用

- Qwen3.5-0.8B 混合层以 8 token 为一页、12 token 为一个 prefill 步。59 token 的分支与种子请求前 53 个 token 相同，能恢复的最近完整快照在第 48 个位置。剩余 11 个 token 在一步内算完，独立重算需要五步。两条分页路径的 8 个指定词元 log 概率完全一致。与 BF16 连续路径比较，最大差为 0.06663 nat，回归阈值为 0.125 nat。这组输入测量了数值和执行步数，未测吞吐收益。
- SDK 连续转分页、分页转连续都保留贪心结果 `42`。0 字节导出额度被拒绝后可从原会话重试。该位置的可序列化张量占 19,685,376 字节，包含尾页的目标分页状态占 19,734,528 字节。三条不同长度会话连续解码的最大实际 batch 为 3，各自返回的 24 个 token 均与逐条执行一致。[真机记录](../evidence/small-gpu/paged-kv.json)
- 页池测试覆盖跨流交接、尾页写时复制、容量不足与回收。Radix 测试覆盖分裂、压缩、底层张量去重和活动引用保护。一个两页池发生第三次分配时，即使活动会话所在前缀先被逐出，其物理页仍受保护，只有已无会话持有的页被复用。[页池回归](../tests/kv_pages.py) · [驱逐回归](../tests/prefix_cache.py)

### 前台决策从后台生成的前缀缓存取得额度

在 RTX 5060 Ti 上为调度器设定 4,644 MiB GPU 预算。先用 Qwen3.5-0.8B 生成可复用快照，再让它执行 48 token 的后台生成。前台 Kev-0.8B 请求到达时还缺 32 MiB。执行器在安全点逐出两个快照，减少 39,075,840 字节的活动分配，降低同等数量的前缀预算，CUDA 分配器归还 64 MiB。调度器按上述三者的下界计整 MiB，确认 37 MiB。此次回收的权重为 0 字节。Kev 选中 Marie，后台生成在原实例续跑，48 个 token 与独立执行逐个一致。[服务回放](../tests/weight_trim.py) · [回放结果](../evidence/small-gpu/prefix-trim.json)

该行为通过 `python tests/weight_trim.py GPU_CATALOG RESULT --prefix` 复现，清单需包含上面两个 GPU 计划。旧插件仍可单独上报权重。前缀回收目前限于单 GPU 文本实例，持有中的会话状态和留在页池中的物理 KV 页继续计入实例占用。跨实例物理 KV 页池缩放及重新授额的实测见下文。

### 物理 KV 页池的弹性额度

本轮按 vLLM 的引用释放边界、MLC 的一步 prefill 工作量和 MNN 的分配器归还机制核对设计。调度器在 `GrowCache` 发出前把额度记入设备账本，执行器确认后才开始下一步。计划的 `resident_mib` 已含初始额度；`cache_growth_mib` 表示还可申请的容量。单 GPU 文本执行器在冷启动时读取实际 K/V 投影的形状和元素大小，按下一步的 token 数、已占用页和尾页写时复制估计增量。线性注意力的递归状态计入其他会话占用。[固定上游源码与适用条件](development-plan.md#按问题选参考实现)

| RTX 5060 Ti 回放 | 观察结果 |
|---|---|
| 共享服务，Qwen 后台生成、Kev 前台决策 | 整机 GPU 预算 4,449 MiB。前台缺 3 MiB 时，Qwen 的页池额度从 8 MiB 降到 5 MiB。仅空闲物理页被释放，权重保持驻留。Kev 选中 Marie。后台生成随后按需恢复额度，48 个 token 与独立执行完全一致。 |
| 共享服务，冷启动和持续增长 | Qwen 的初始 KV 额度为 0，上限为 512 MiB。运行 610 token 的 next-token 请求共取得 8 MiB。仅给整机多留 1 MiB 时，缓存继续增长所需的容量来自同一实例可重载的权重。两次输出的三个指定词元 log 概率与剩余概率桶均与足额路径完全一致。首步连 1 MiB 都不能授予、实例也没有可回收对象时，请求返回具体的容量缺口。 |
| 连续解码，两个不同提示 | 两个 208 token 会话单独可走一步，合批超出 5 MiB 的页池。执行器拆批，未提交 token；单步推进和授额后恢复两行合批，各自 8 个输出 token 与独立生成相同。另用原始上限即为 5 MiB 的计划验证了两条 201 token 输入拆批后均可完成。 |
| 直连 SDK，宿主管理 | 在同一会话安全点连续两次调用 `step` 均返回零 token 的额度申请。宿主完成授额后继续执行。超过计划上限的授额请求被拒绝，原会话仍可继续。 |

[原始报告](../evidence/small-gpu/elastic-cache.json)收录服务轨迹、设备字节、SDK 与合批结果。使用 [README 的冷启动命令](../README.md#启用分页-kv-与前缀复用)复现。双模型场景运行 `python tests/weight_trim.py GPU_CATALOG RESULT --pages`。SDK 与合批示例使用单 GPU、8 token 页宽、12 token 分块、8 MiB 固定初始池、768 token 上下文的 Qwen3.5-0.8B 清单，分别运行 `cargo run --release --example cache_budget -- CATALOG`、`python tests/paged_batch_pressure.py CATALOG RESULT`。调度单元测试覆盖等待授额时取消和可用量恢复。真机数据来自短回放，长期多模型负载的 P95 与混合放置的弹性授额仍待验证。

## 架构插件与增量输入

- 调度器按 `input_boundary` 挂起会话，按 `output` 完成。模型自行命名阶段，定义工作单位、可追加的数据和输出含义。清单可通过外部适配器生成；未使用有界上下文或分块的模型可以省略这两项。多文件插件按相对路径导入自己的实现。[架构接入说明](../README.md#接入不同架构)
- 测试把标量递归网络和多文件入口复制到仓库外，在普通 Python 的 CPU 环境中运行。以 2、1、2 个观测值分三次输入，服务和离线 SDK 的每次估计均等于独立递推计算。12 条不同长度的离线序列按插件给出的下一步兼容键合批，最大实际 batch 为 4，每条最终估计均单独核对。这个示例验证插件边界；真机 CUDA 路径另以 Qwen 原 ABI 的连续合批和 Whisper 验证。[外部架构回归](../tests/external_architecture.py)
- 在 RTX 5060 Ti 上，Whisper Tiny 接收同一段 176,000 样本的录音，预览间隔设为 4 秒。在 64,000 和 128,000 个样本处产生可修订文本，最终转写与同模型整段执行逐 token 一致。等待第二块音频时，另一实例完成 BGE 嵌入。序号错误和样本偏移错误均未推进游标，偏移更正后可继续同一会话。SDK 也验证了发送空块结束已预览语句。Whisper 的本次实现会重新编码累计音频，各自的编码和解码阶段仍由插件声明。[原始结果](../evidence/small-gpu/architecture-and-streams.json) · [GPU 服务回放](../tests/audio_input.py)
- 本次参考 OpenAI Whisper v20250625 中按已到达的时间范围取音频窗口并填充后解码的实现。这里的预览修订协议和设备派发由本引擎实现，当前支持单句最长 30 秒。录音样本只有一条，质量证据限于该样本。[上游转写源码](https://github.com/openai/whisper/blob/v20250625/whisper/transcribe.py#L245-L270)

### 周期音频与三个同卡任务的混合回放

在 RTX 5060 Ti 上先预热四个实例，再按真实时间重放两次 11 秒录音，每 2 秒输入一块，累计 4 秒可产生一次预览。同时按固定到达时间提交 32 次 Kev 决策、20 次 BGE 嵌入和 15 次 Qwen 生成，每条生成上限为 48 token。两轮语音的最终 token 和所有其他请求的结果均与各自独立执行一致。三个配置串行，每个配置运行一次。服务时间线以预热后的同卡锚点与客户端计时对齐。

| 策略与生成合批上限 | 决策首次派发 P95 | 决策端到端 P95 | 嵌入端到端 P95 | 22 秒内生成步已提交 token | 窗口内已完成生成请求的 token | 最后一条生成完成于 |
|---|---:|---:|---:|---:|---:|---:|
| 交互优先，1 | 70.8 ms | 99.8 ms | 76.6 ms | 243 | 96 | 58.0 s |
| 轮转，1 | 75.8 ms | 116.6 ms | 80.2 ms | 242 | 96 | 59.3 s |
| 交互优先，4 | 88.8 ms | 136.9 ms | 83.3 ms | 600 | 528 | 26.2 s |

同一交互策略扩大合批上限后，实际出现了 4 行生成批次。该次回放中，后台在到达窗口内完成了更多工作，前台决策 P95 增加约 37 ms。两段语音的首个包含文本的回复分别在录音起点后 4.11 秒和 4.06 秒到达，末块到达至最终转写分别约 83 ms 和 68 ms。ASR 执行实时率分别为 0.0175 和 0.0115，按服务记录的累计执行时间除以 11 秒计算。整卡显存每 100 ms 采样，包含后台积压排空时段与设备上其他用途，三个配置的观测峰值分别为 3827、3827 和 3725 MiB。这组固定输入用于验证调度与测量取舍，尚需不同语料和重复回放评估波动。[各次请求、时序和原始测量](../evidence/small-gpu/paced-mixture.json)

复现命令为 `python tests/live_mixture.py FOUR_MODEL_CATALOG jfk.wav output.json --policy interactive`。将策略改为 `round-robin` 可重放相同到达序列。上限 4 的清单用相同模型、设备、12 token 分块及 `--decode-batch 4` 生成。四种模型与到达顺序均由回放程序给出，公共调度器通过清单和插件就绪信号执行。[回放程序](../tests/live_mixture.py)

### 按显存额度、阶段成本与时限选批

在同一张 RTX 5060 Ti 上，四条不同长度的 Qwen3.5-0.8B 请求各生成 24 个 token。清单允许批宽 4，给出的各批宽工作区上限分别为 700、1400、2100、2800 MiB。仅改变设备账本中的总额度，三轮的逐 token 结果都与同输入独立执行完全一致。表中工作区为调度预留值，整卡实际峰值在下一项混合回放中独立采样。

| 单卡逻辑额度 | 单行派发次数 | 两行派发次数 | 四行派发次数 |
|---|---:|---:|---:|
| 3052 MiB | 118 | 0 | 0 |
| 3752 MiB | 26 | 46 | 0 |
| 5152 MiB | 26 | 2 | 22 |

用包含该模型的单 GPU 清单、512 token 上下文、12 token 分块和 `--decode-batch 4` 运行 `python tests/batch_workspace.py CATALOG RESULT`。轨迹中的工作区逐步与清单核对。Rust 回归还覆盖不同主存余量下继续合批、终结批申请多个会话、稀缺内存域限制批宽，以及可合批阶段费用与开启会话费用不同的外部架构。[逐次派发计数和参考 token](../evidence/small-gpu/batch-workspace.json)

在相同四模型清单上按“无时间片、150 ms、150 ms、无时间片”的顺序串行重放。每轮重启服务、预热四个模型，22 秒内提供相同的两段音频、32 个决策、20 个嵌入和 15 个生成请求。批宽上限均为 4，所有输出均核对各自的独立运行。时间片是交互策略在尝试增加一行时使用的软目标，允许一个较慢的单步独立执行。

| 顺序 | 合批时间片 | 决策首次派发 P95 | 决策端到端 P95 | 窗口内已生成 token | 窗口内完成请求的生成 token | 整卡峰值 |
|---|---|---:|---:|---:|---:|---:|
| 1 | 无 | 84.1 ms | 113.5 ms | 610 | 528 | 3725 MiB |
| 2 | 150 ms | 82.9 ms | 112.2 ms | 608 | 528 | 3725 MiB |
| 3 | 150 ms | 94.4 ms | 124.4 ms | 543 | 384 | 3785 MiB |
| 4 | 无 | 81.0 ms | 111.8 ms | 608 | 528 | 3725 MiB |

150 ms 的两轮均达到过批宽 4。第二次启用时，纳入耗时统计的单行解码派发达 115 次，首次启用时为 52 次。尚未实测过的宽度会从较小批次按行数外推，早期样本会影响放宽批次的时机。这两轮没有显示稳定的前台延迟收益。时间片默认关闭，保留调度选择与实际耗时供部署方按目标设备校准。用上节四模型回放命令分别运行两份清单，在其中一份的顶层增加 `"batch_slice_ms":150` 即可复现。此回放统计的是工作进程往返时间。[各次请求、批宽估计与实际耗时](../evidence/small-gpu/batch-timing.json)

本次参考 MLC LLM 固定修订里对整次 prefill 动作计时并累计的边界。本项目按计划、任务、自定义阶段或兼容键、批宽估计一次设备派发的耗时。一次合批只更新一次估计，同一轮内每个请求仍有自己的完成结果和耗时记录。[MLC 源码](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/cpp/serve/engine_actions/new_request_prefill.cc#L256-L264)


### 单卡预热、实例退出与同卡会话隔离

共享服务使用 RTX 5060 Ti 按顺序预热三个计划。第一个 BGE 实例实际编码了一条文本、7 个 token，装载至就绪用时 1852 ms，插件报告进程内 CUDA 张量分配峰值 101.4 MiB，计划预留的临时工作区为 256 MiB。第二个 BGE 测试实例收到故意传入的空列表，在 1951 ms 后报告预热失败。第三个 Whisper Tiny 按计划完成装载，用时 1184 ms。Qwen3.5-0.8B 未在预热名单内，收到首条生成请求才创建进程。

Whisper 接收前 64,000 个样本并等待下一块时，测试向本次临时服务中正在生成的 Qwen 子进程发送 SIGKILL。生成请求收到执行步通信中断的错误。释放进程后，指定该计划的立即重试报告剩余退避时间。原 Whisper 会话接收剩余样本，176,000 个样本的最终输出与整段独立转写逐 token 相符；同卡 BGE 输出与故障前完全一致。两者均未重新加载。退避结束后，新的 Qwen 请求生成 48 个 token，与独立运行一致。此次使用 1500 ms 的测试退避窗口。整卡驱动重置和在其他实例上恢复已崩溃会话的已提交状态仍待验证。[各实例结果、耗时及返回错误](../evidence/small-gpu/instance-lifecycle.json)

运行 `python tests/gpu_instance_isolation.py FOUR_MODEL_CATALOG jfk.wav RESULT` 可复现。脚本使用自己的临时服务。单元回归另覆盖按清单顺序预热、启动期间主存竞争、复用已加载实例、连续失败后延长退避、保留已排队请求并选用同模型其他健康计划。旧清单和外部插件默认按需装载。[单卡回放程序](../tests/gpu_instance_isolation.py) · [准入与路由测试](../crates/dispatch/tests/admission.rs)

### 共享调度服务的显式会话迁移

单 GPU 上启动两个独立的 Qwen3.5-0.8B 执行实例，用同一个活动请求依次验证超出整机额度、插件拒绝零暂存额度、64 MiB 暂存额度迁移成功。第一个拒绝发生在调度准入，第二个发生在源实例导出前，第三次由目标实例恢复并完成请求。64 个生成 token ID 与单实例对照逐项一致。重放入口为 `python3 tests/service_relocation.py CATALOG REPORT`，结果见 [GPU 回放记录](../evidence/small-gpu/service-relocation.json)。本次覆盖同 GPU、常驻目标、主动发起的迁移。

### 准入压力下合并常驻副本

在一张 RTX 5060 Ti 上将调度额度设为显存 5500 MiB、主存 6500 MiB，预热两个 Qwen3.5-0.8B 实例。两条不同的生成请求并发执行，其中一条固定在第二个实例。在两者均已执行后提交更高优先级的 Kev 决策。按同一提交顺序分别关闭和开启自动合并，串行运行，每种配置各一次。

| 自动合并 | Kev 首次派发等待 | Kev 端到端 | 服务行为 |
|---|---:|---:|---|
| 关闭 | 11.73 秒 | 14.63 秒 | 一条后台生成结束后卸载空实例 |
| 开启 | 1.04 秒 | 3.93 秒 | 将可移动会话迁入另一个已有实例，两条后台会话仍活跃时完成决策 |

本次状态迁移耗时 25.7 ms，源进程卸载耗时 475.5 ms，确认归还的调度额度为主存 2560 MiB、显存 1712 MiB。两种配置下各自的两条 64-token 序列和决策输出均与独立执行相符。时间来自这一组回放，额度是调度账本中的数值。Rust 回归还覆盖同一实例两个活动会话逐一迁移、实际归还前禁止准入、固定计划、不同快照身份、搬运峰值超限及插件拒绝后保留源会话。[回放记录](../evidence/small-gpu/pressure-relocation.json) · [复现程序](../tests/pressure_relocation.py)

### 查询运行中的整机资源账本

在共享服务内完成 BGE 嵌入和 Whisper 整段转写后，两个实例的常驻额度合计主存 2048 MiB、显存 1280 MiB。打开 Whisper 流式会话并等待第一块录音时，服务分别报告 2064 和 1312 MiB，新增额度全部归属该会话，工作区已释放。176,000 个样本转写结束后两域均回到原额度，输出 token 与整段执行一致。三个时刻都逐域验证持有者明细之和等于总账。Rust 回归进一步在迁移期间和卸载确认前查询同一账本。[真机查询结果](../evidence/small-gpu/resource-snapshot.json) · [语音回放](../tests/audio_input.py)

### 单 GPU 的活动实例整组换出与恢复

将显存额度设为 3000 MiB、主存额度设为 4600 MiB。同一 Qwen3.5-0.8B 实例有两条固定计划的生成请求，随后到达 Kev 前台决策。开启换出时，两个快照各约 18.8 MiB，全部保存到服务进程主存并回收原模型进程后才派发 Kev；随后冷装载原计划，从各自提交位置继续生成。两条 40-token 序列和 Kev 输出均与独立执行一致。相同提交顺序，关闭与开启各回放一次，Kev 首次派发等待分别为 6.87 秒、0.59 秒，端到端分别为 9.89 秒、3.57 秒。

另一次运行在主存驻留期间取消第二条请求，另一条恢复并完成。使用 8-token 页、从零额度启动的 KV 池另行回放，恢复第一条会话时重新获得了 1 MiB 的页额度，两条序列均与各自分页计划独立运行相符。单元回归覆盖导出拒绝、主存不足、复制期间取消和恢复进程首次退出后保留快照重试。[真机数据](../evidence/small-gpu/host-park.json) · [复现程序](../tests/host_park.py)

服务持有不可变的序列化主存副本，复用执行插件的目录快照接口在暂存目录中导入导出。账本分别计入持久副本、搬运暂存与设备工作区，实际进程 RSS 还受文件系统页缓存、序列化器和分配器影响。参考 SGLang 的主机备份持有期及释放保护，在此实现中最后一个句柄释放时回收服务内的快照。[上游主机引用定义](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/mem_cache/radix_cache.py#L136-L163)

### Intel NPU 分类与 CUDA 生成并行

在 Core Ultra 7 265K 的 Intel AI Boost（PCI `8086:ad1d`）和 RTX 5060 Ti 上，SDK 和共享服务均用 Intel Level Zero 图扩展 1.14 完成了同一待分类样本。原始模型为 ONNX Model Zoo MNIST-12，共 10 个分类分值。离线转换工具将 ONNX 写成 IR，Intel VCL 7.4 编译出 109944 字节的原生图。运行期由本项目的独立进程绑定张量，记录命令并等待设备同步。试验所用驱动和编译器发布版本为 `v1.26.0.20251125-19665715237`，制品与官方测试向量摘要随回放保存。[原始模型与样本](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist) · [驱动版本](https://github.com/intel/linux-npu-driver/releases/tag/v1.26.0.20251125-19665715237)

| 负载 | 本机结果 |
|---|---|
| SDK 和共享服务各一次 | 两条路径的分值相同，与上游参考均预测数字 3。逐元素检验 `abs(actual-reference) <= 0.1 + 0.02 * abs(reference)`。两次运行前后内核 `npu_busy_time_us` 分别增加 1093、976 µs。 |
| GPU 生成 48 token 时串行提交 16 次 NPU 分类 | GPU token 与单独运行一致，NPU 每次返回相同分值。NPU 请求端到端 P95 为 2.52 ms，首次派发等待 P95 为 0.058 ms。两组服务派发区间累计重叠 28.86 ms，该窗口内 NPU 设备忙碌计数增加 10.37 ms。设备计数为整卡值；派发区间含主机端工作。 |
| 两侧进程分别退出 | 终止 NPU 工作者后在途 GPU 请求正常结束，再次提交的 NPU 请求经重载成功。反向终止 GPU 工作者时该请求收到错误，原 NPU 进程继续返回同一结果。 |
| 主存不足与取消 | 将共享主存额度设为 2655 MiB，比两个模型的合计常驻额度少 1 MiB。NPU 请求排队，其中一条可取消；另一条等到 GPU 结束并释放额度后才派发。 |
| 错误输入和制品 | 输入形状错误、制品摘要不符、图端口签名错误及不兼容的图接口版本都返回具体原因。恢复设备原 ACL 后，重新生成固定 NPU 目录报告 `EACCES`，直接加载此前目录也返回设备节点权限错误。 |

该回放覆盖一个官方样本和一次短并发窗口。16 次重放用于确认调度行为；后续分类器精度测试应另用独立样本。GPU 报告自身分配峰值约 1015 MiB，进程 RSS 峰值约 2209 MiB，NPU 进程逐请求报告 RSS 高水位。各资源域的准入额度与进程实测分开存档。[并发、数值与故障记录](../evidence/intel-npu/gpu-npu.json) · [主存准入与排队取消](../evidence/intel-npu/admission.json) · [本机复现方法](../README.md#部署-intel-npu-插件)

### 用实测冷装载时间选择实例

在 RTX 5060 Ti 的 2850 MiB 调度额度下注册两个 BGE-small-zh-v1.5 计划，第二个计划在装载时多做一次代表性输入预热。两计划使用相同权重，故意把清单装载估值分别写成 10000 和 1 ms。本机实测分别为 1800 和 1911 ms。两计划预热完成后提交 Kev 决策，调度器先卸载前者；Kev 的工作区仍需空间，随后卸载后者。下一条未指定计划的 embedding 冷请求选择实测装载较快的前者。512 维向量与分别固定两个计划时逐元素一致。另有调度回归验证，整机容量本身放不下的冷候选不会驱逐健康实例。[原始结果](../evidence/small-gpu/reload-cost.json) · [复现脚本](../tests/reload_cost.py)

### 后台自然结束与整组换出

将同一张 GPU 的额度设为 3000 MiB，主存设为 4600 MiB。先在独立请求中运行同一提示，再运行固定在该计划的 Qwen3.5-0.8B 生成，在首块 prefill 已派发时提交高优先级 Kev 决策。两个版本均将 prefill 块长设为 64，短提示在同一块完成。旧服务由提交 `8cce1e9` 单独构建，使用相同的模型执行插件及请求。三组回放串行进行，每组一次。

| 服务及后台 token 上限 | 调度动作 | 后台端到端 | Kev 首次派发等待 | Kev 端到端 |
|---|---|---:|---:|---:|
| 旧版，6 | 换出并恢复 | 7.73 s | 0.64 s | 3.62 s |
| 新版，6 | 后台自然结束后卸载 | 0.50 s | 1.00 s | 4.00 s |
| 新版，96 | 换出并恢复 | 16.29 s | 0.79 s | 4.28 s |

短请求避免了一次快照和冷恢复；前台在本次回放中多等待约 0.36 秒才获得派发。长请求的换出耗时 0.67 秒，恢复耗时 2.69 秒。各次生成的 token 和决策结果均与相同条件下的独立执行一致。可通过 `python3 tests/drain_cost.py CATALOG RESULT --baseline PREVIOUS_EDGE` 复现。每次是否等待都在安全点重新判断；估时只用于排序，实例额度仍在卸载确认后归还。[原始时间线与输出](../evidence/small-gpu/drain-cost.json) · [回放脚本](../tests/drain_cost.py)

### 本机 HTTP、模型模板与断线取消

用官方 Python 客户端 OpenAI 3.60.0、Anthropic 2.14.0 和 aiohttp 3.14.5 在 RTX 5060 Ti 上回放，网关与直接访问 Unix socket 的客户端共用一个 Rust 服务。启动后通过 HTTP 列出四个模型，同一时刻查询实例状态，四者均未加载。

| 任务 | 本机核对结果 |
|---|---|
| Qwen3.5-0.8B 多轮生成 | 两种客户端和原生请求返回相同文本。模板后的输入为 44 token，生成上限命中时交付 12 token；另一次自然结束时两个客户端分别报告 `stop` 和 `end_turn`。 |
| Qwen 工具历史 | OpenAI 历史函数调用与 Anthropic 的 tool_use、tool_result 块转为相同的角色序列。两边均计入 67 个输入 token，交付的 8 个 token 对应同一段回复，与规范化消息的原生执行相符。 |
| BGE 嵌入 | 三条输入共 62 个有效 token，浮点数组及 base64 结果解码为 float32 后，全部 3 × 512 项与原生结果相同。 |
| Whisper Tiny | 官方客户端上传 11 秒 WAV 得到参考转写；原生 HTTP 追加输入在 64000 个样本处产生预览，176000 个样本的最终文本及 token 与整段推理相同。错误偏移可使用原序号更正。 |
| Kev 决策 | 通过 HTTP 原生任务调用决策头，选项索引和两项概率与 Unix socket 结果一致。 |
| 取消与隔离 | 显式取消处于输入边界的音频会话。在确认服务已经持有另一个生成会话后断开 HTTP 连接，资源查询在 10.6 ms 后观测到会话额度释放。随后原服务正常完成同一多轮生成。 |

另用独立仓库外协议文件替换内置 ID，在只启用该协议的配置中调用真实服务，已禁用的路由返回 404。不可用的 Unix socket 返回协议格式的 503。参考 llama.cpp 将各协议处理器绑定到独立路由的设计，本项目通过可选择、可替换的适配器连接共享调度服务。[上游路由入口](https://github.com/ggml-org/llama.cpp/blob/abca6920035ed77c1d80eaf23d066e9d3a7c5b23/tools/server/server.cpp) · [实测输出](../evidence/small-gpu/http-access.json) · [复现与支持范围](../README.md#离线-sdk-与本机-http)

回放命令为 `python tests/http_api.py CATALOG JFK_WAV RESULT_JSON`，测试环境需要上述两个官方客户端、aiohttp 和本项目 release 可执行文件。测试以实际调度服务产生的会话额度为断线观测依据，单次时延只代表这次回放。

### SDK 与共享服务的运行日志

在 RTX 5060 Ti 上运行 Qwen3.5-0.8B 和 BGE-small-zh-v1.5。SDK 关闭日志、启用日志、日志目标不可写及共享服务的嵌入输出逐项一致。定向终止生成实例后，服务记录请求故障与进程回收；原 BGE 进程继续完成后续请求。服务本次写入 29 条，按配置采样略过 4 条，队列丢弃和写入失败均为 0。单独的磁盘错误、队列满和双写入者轮转由 Rust 测试覆盖。参考 llama.cpp 的后台日志线程，本实现让推理线程在队列满时计数并继续。复现命令为 `python3 tests/runtime_journal.py CATALOG RESULT_JSON`。[上游日志线程](https://github.com/ggml-org/llama.cpp/blob/abca6920035ed77c1d80eaf23d066e9d3a7c5b23/common/log.cpp#L312-L341) · [回放数据](../evidence/small-gpu/runtime-journal.json)

### 外部模型代码与权重组成的通用模型包

在 RTX 5060 Ti 上，从仓库外两个目录发现同一逻辑模型的两个变体。每个目录只放入口代码和权重，测试未指定专用目录适配器。模型实现使用二维 latent、带时间条件的噪声预测器和三步确定性 DDIM 更新。控制面未导入模型代码，包内通过 PyTorch 算子计算。单次前向入口另用宿主机上的标量评分函数校验，结果为 42。

| 去噪模型变体 | GPU 三步输出相对独立双精度计算的最大绝对误差 | 直连与服务 |
|---|---:|---|
| 4 通道、FP32 权重 | 8.08 × 10⁻⁸ 以内 | 输出逐项相同 |
| 物理保留 2 通道、3 bit 权重在装载时展开 | 9.14 × 10⁻⁸ 以内 | 输出逐项相同 |

两个会话在同一 GPU 实例执行去噪，各占用三个调度轮次，顺序为 1、3、5 和 2、4、6。两个不同的初始 latent 各自得到参考结果。修改入口代码或权重会改变计划 ID；将同一份包移到其他路径可保持 ID。构建目录后替换源权重会在全新缓存的首次装载时被拒绝；已安装的版本在源目录移除后仍能由 SDK 装载。这是小型扩散数值回归，测试模型承担装载、状态和前向。复现命令为 `python3 tests/packaged_models.py PYTHON_WITH_CUDA_TORCH RESULT_JSON`。[回放数据](../evidence/small-gpu/model-packages.json) · [回放脚本](../tests/packaged_models.py)

接口设计参考 Triton Python backend 对实例初始化、执行和设备 ID 的分工。本项目沿用自己的进程协议、制品校验、分域准入和步间调度。[上游实例接口](https://github.com/triton-inference-server/python_backend/blob/r25.06/README.md#initialize) · [DDIM 论文](https://arxiv.org/abs/2010.02502)

复测时，移除全部内置模型描述器，精简安装只保留目录工具、通用执行驱动与设备插件。CLI、独立 SDK 和共享服务对同一个压缩包的输出逐项相同。另以工作进程协议测试普通字典状态在单步完成、合批逐行结束及恢复后取消时的引用释放。有显式清理钩子的状态只调用一次。复测脚本分别为 `tests/packaged_models.py` 和 `tests/package_state.py`。[精简安装及数值结果](../evidence/small-gpu/model-package-batches.json)

### 通用模型包合批及单行阶段预算

四个会话加载同一个物理剪枝、3 bit 打包的 GPU 去噪器，各运行三个时间步。为同一块 RTX 5060 Ti 设置三档调度预算，记录每次实际派发的批宽、时间步和各域工作区。包在每次推进后报告下一步的兼容键，四行时由同一次 GPU 矩阵计算推进四个独立 latent。

| 配置的显存域预算 | 实际派发 | 四个结果相对独立参考的最大绝对误差 |
|---:|---|---:|
| 396 MiB | 12 次单行，开启时授予 8 MiB，后续单步授予 4 MiB | 9.14 × 10⁻⁸ 以内 |
| 404 MiB | 4 次单行开启，4 次双行去噪 | 9.14 × 10⁻⁸ 以内 |
| 420 MiB | 4 次单行开启，2 次四行去噪 | 9.14 × 10⁻⁸ 以内 |

预算是调度账本的配置值。扩批按全批宽度重新核对每个物理域，Rust 回归另覆盖主存与显存两者同时受限的情形。参考 MLC 将组好的输入、请求 ID 和行边界一起交给模型批计算的分工。本引擎用模型包提供的兼容键与资源预算决定是否组批。[MLC 批执行入口](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/cpp/serve/engine_actions/new_request_prefill.cc#L139-L146)

宿主机的单次前向模型包也通过终结合批验证。12 个请求中，一项返回输入错误，其余 11 项各自得到正确结果，最大批宽为 4。另在临时目录只放 Rust 可执行文件、目录工具、共享 Python 工作进程组件及 CUDA 和主存设备插件，使用同一算子环境装载外部去噪模型包，输出与完整安装逐项相同。复现命令为 `python3 tests/packaged_models.py PYTHON_WITH_CUDA_TORCH RESULT_JSON`。[回放数据](../evidence/small-gpu/model-package-batches.json) · [使用契约](../README.md#通用模型包)

### 通用模型包会话的换出与迁移

在同一块 RTX 5060 Ti 上运行有输入边界的确定性去噪器。程序按步自行保存两个 FP32 latent 坐标、步号和引导标志，共 10 字节。调度器仅使用兼容组、额度和执行器返回的安全点。

| 场景 | 实测结果 |
|---|---|
| 配置 425 MiB 显存预算，前台需装载另一版本 | 两个后台会话在第 2 步换出，前台在源实例释放后获准执行。保留会话的完整快照为 277 字节，每个快照按账本粒度暂占 1 MiB 主存。取消另一挂起会话后，其额度释放 |
| 在原输入边界恢复 | 错误输入被拒绝，修正后仍使用序号 1。最终坐标为 `[1.0691144466400146, 0.6552677154541016]`，与全程驻留结果逐项相同 |
| 配置 850 MiB 显存预算，同版本两个独立注册实例 | 调度器迁移可移动会话，固定计划的会话留在目标实例。释放源实例后前台获准执行；两个会话的最终坐标均与常驻对照相同 |
| SDK 暂存预算为零，或服务指定另一权重版本 | SDK 在模型写入前拒绝导出，增加额度后同一会话完成迁移。服务在复制前拒绝跨版本迁移，原会话可完成推理 |

显存预算来自调度配置。此次跨实例回放使用同一物理 GPU；GPU 与 NPU 互迁以及完整图像生成管线仍需各自的兼容模型包和设备回放。运行 `python3 tests/package_checkpoint_codec.py` 可单测额度、长短写和损坏的快照标识；运行 `python3 tests/package_checkpoints.py PYTHON_WITH_CUDA_TORCH RESULT_JSON` 可重现实机结果。[实机数据](../evidence/small-gpu/package-checkpoints.json) · [回放脚本](../tests/package_checkpoints.py) · [状态封装](../plugins/runtime/session_checkpoint.py)

### 同一模型版本在 GPU 和 NPU 间路由

同一份模型包声明两段前向路径。RTX 5060 Ti 使用从官方 MNIST-12 ONNX 提取的权重，在 CUDA 上执行两段卷积、池化和分类头；Intel AI Boost 使用此前由同一 ONNX 生成并校验摘要的原生图。通过 SDK 分别运行官方输入，均预测数字 3。10 个分类分值相对官方参考的最大绝对误差分别为 `2.29e-5` 和 `0.05233`。测试检查了制品摘要和实际 NPU 忙碌计数。

| 共享服务场景 | 预期及实测 |
|---|---|
| 请求固定原始包版本，允许两台设备 | GPU 实例已预热，服务先选 GPU。同一 GPU 上的去噪会话进入输入边界后，可授予显存由 417 MiB 减至 32 MiB，低于分类请求的 65 MiB，服务直接选择 NPU。NPU 忙碌计数增加 958 µs，原 GPU 会话继续完成 |
| 同名模型有两个版本 | 修改分类头的版本只在 GPU 上有兼容计划，预测数字 0；指定该版本和 NPU 被拒绝。原版本继续返回 3。模型清单接口返回两个版本。SDK 指定错误的请求版本也被拒绝 |
| 固定数值要求 | 外部测试记录官方单输入的 10 个分值中绝对误差在 `1e-3` 内的比例，GPU 为 10/10，NPU 为 0/10。要求 1.0 时服务选择 GPU；再指定 NPU 则拒绝。该比例仅验证按设备质量记录路由 |
| NPU 编译目标不兼容 | 更换包声明中的 PCI ID 后，目录保留 GPU 计划并单列 NPU 原因。共存的旧式独立清单不能绕过包目标的限制 |

回放将显存账本上限设为 801 MiB，NPU 冷启动估时设为 5000 ms，以固定无压力时的设备偏好。两个数均为实验输入。此次路由发生在新请求准入时；进行中的 GPU↔NPU 会话迁移仍待验证。令测试解释器可导入 ONNX、NumPy，并按 README 配置 NPU 驱动路径，运行 `python3 tests/package_device_routing.py MNIST_FIXTURE CUDA_PYTHON RESULT_JSON`。[回放脚本](../tests/package_device_routing.py) · [原始记录](../evidence/intel-npu/same-model-routing.json) · [包内声明](../tests/models/mnist12/edge_model.py)

### 设备插件实时采样与外部显存压力

在 RTX 5060 Ti 上，独立进程实际创建并写入 512 MiB 的 CUDA 张量。将去噪器的计划预留调高，使这次外部占用会跨过准入门槛。计划注入值仅用于制造可重复的竞争。实际执行三步去噪，核对 SDK 独立参考的全部输出。

| 场景 | 观测及调度结果 |
|---|---|
| 冷请求到达 | 整卡观测余量从 15609 降至 14937 MiB，低于注入的 15362 MiB 冷准入需求。连续两次低样本期间 GPU 实例保持未加载，另一 CPU 模型完成请求。外部进程释放后，排队请求自动完成 |
| 活动会话追加输入 | 两个去噪会话提交首步后等待输入。固定工作区门槛设为 14969 MiB；外部占用时整卡余量为 14748 MiB，一个会话暂缓追加并保留状态，另一个会话在低余量期间取消并释放额度。释放外部占用后，保留会话从原位置完成，结果与对照逐项相同 |
| 仓库外提供方故障 | 使用可控制输出的协议样例。采样器挂起后在 2 秒超时，主存域继续完成请求。恢复的样本漏报一个测试域时，兄弟域可执行；补齐后原排队请求完成。提供方返回的其他提供方域名不影响该域记录 |
| 分域授额 | Rust 回归在装载前后交错两个提供方的样本。显存采样不能提前解除主存的在途承诺。另覆盖缓存增长准入，既有常驻字节和已确认的增长分别计账 |

此处两个整卡读数的差额包含独立进程的 CUDA 上下文等设备开销。运行 `python3 tests/device_headroom.py CUDA_PYTHON RESULT_JSON` 可复现两轮外部占用。多个提供方从命令启动时分别计时，`resources` 的域级采样年龄可用于观察采样延迟。设备占用在相邻样本间仍可变化。[数值和逐域资源记录](../evidence/small-gpu/device-headroom.json) · [工作区及在途承诺实现](../crates/dispatch/src/queue/headroom.rs)

使用目录工具为 Whisper Tiny、BGE、Kev 0.8B 和 Qwen3.5-0.8B 重新生成清单，启用物理域插件采样和 `--decode-batch 4`，运行 `tests/live_mixture.py CATALOG JFK_WAV RESULT_JSON --clips 4`。44 秒到达窗口中执行了 4 段流式转写、30 个生成、63 个决策和 40 个嵌入请求；积压排空后，所有结果均与独立执行相符。实测决策、嵌入和生成请求的端到端 P95 分别为 132 ms、102 ms 和 6.07 秒，窗口内生成 1323 个后台 token。另行用 nvidia-smi 每 100 ms 取样，共 483 次，整卡峰值为 3687 MiB。这是一次固定到达顺序回归，未施加额外显存负载。[混合回放原始记录](../evidence/small-gpu/provider-live-mixture.json)

### 架构无关的接入和资源竞争

精简安装只包含通用包加载器、设备插件和执行入口。给它一个带 3 bit 权重及两个保留通道的模型包，CLI、独立 Rust SDK 和共享服务在 CUDA 上返回相同的三步 DDIM 结果。每个安全点的工作单位为 `noise_steps`。与包外独立标量参考相比，最大绝对误差为 9.14 × 10⁻⁸ 以内。另用四通道浮点版本检查同一任务名下不同制品的选择。覆盖范围为小型去噪图；完整文生图管线和该模型的 NPU 部署仍需单独实测。[模型包回放](../evidence/small-gpu/model-package-batches.json)

在基线提交 `e53c1c6`，同卡预热 Qwen3.5-0.8B，将测试采样器报告的显存余量设为 520 MiB。其页池已获 256 MiB、底层存储仍为 0，所以可继续授予 264 MiB。到达的扩散请求冷启动需要 393 MiB，调度器卸载空闲 Qwen 实例后才派发。恢复采样余量后，Qwen 再次装载并执行 next-token 请求，页池实际持有 786432 字节。两种前向均在 RTX 5060 Ti 上执行。520 MiB 是为复现准入边界注入的观测值。[测试脚本](../tests/pool_commitments.py) · [原始数值](../evidence/small-gpu/pool-commitments.json)

### 撤回未分配额度与保留模型驻留

在 RTX 5060 Ti 上交替运行两种调度器，每个条件各三次，每次重新启动服务。两者加载同一份 Qwen3.5-0.8B、相同的 256 MiB 页池、同一个三步去噪包。表中是服务端端到端耗时中位数。调度器使用测试指定的余量，以固定触发边界；计算、存储和进程装卸均在本机实际执行。

| 可见余量 | 调度方式 | 撤回的闲置额度 | 前台扩散 | 随后的 Qwen 推理 |
|---|---|---:|---:|---:|
| 520 MiB | 卸载实例基线 | — | 1385 ms | 3314 ms |
| 520 MiB | 撤额、权重驻留 | 129 MiB | 824 ms | 862 ms |
| 393 MiB | 卸载实例基线 | — | 1399 ms | 3374 ms |
| 393 MiB | 撤额、权重驻留 | 256 MiB | 809 ms | 927 ms |

撤回后 Qwen 进程保持就绪，原装载记录保持一致。393 MiB 条件下每次后续推理都实际取回 1 MiB。两种执行方式的 Qwen 选定词 log 概率及尾部概率逐项相同。所有去噪结果与包外参考的最大绝对误差小于 10⁻⁶。复现命令为 `python3 tests/pool_commitments.py QWEN_MODEL CUDA_PYTHON OUTPUT --baseline EDGE_AT_e53c1c6 --repeat 3`。[逐次时间与核算数据](../evidence/small-gpu/pool-revocation.json)

独立的仓库外模型包在主存池中实际保留 1048577 字节，打开会话并等待追加输入。39 MiB 的调度预算下，收回 14 MiB 让第二个模型完成；原会话仍持有完整存储和部分结果。追加输入触发 18 MiB 授额，其中 14 MiB 为本次撤回量，4 MiB 为原先计划的增长空间。会话最终输出 42，对端请求输出 14，期间原实例持续驻留。Rust 回归另验证部分回执、拒绝、绝对额度或底层字节不一致时的准入行为。[模型包回放](../tests/package_pool_lending.py) · [状态记录](../evidence/package-pool-lending.json)

### 同一台 GPU 上四类模型的持续到达和跨域压力

RTX 5060 Ti 上预热 Whisper-tiny、Kev-0.8B、BGE-small-zh 和 Qwen3.5-0.8B。两次串行回放使用同一引擎二进制、参考输出、音频、请求到达轨迹和整机逻辑预算（主存 7200 MiB、显存 7256 MiB）。固定组把每个计划限制为一个活动会话，动态组使用共享预算和就绪批宽偏好。模型和算子在真实 GPU 上运行。压力由采样包装器注入，每个 11 秒周期的第 3 至 6 秒将可见显存余量限制至 1024 MiB，第 7 至 9 秒将可见主存余量限制至 12 MiB。

88 秒到达窗口内，两组各接收 59 次生成、126 次常规决策、80 次嵌入及 8 段流式语音，另加 8 次取消和 8 个带 250 ms 时限的决策。常规请求均与该变体的预热输出一致，语音最终 token 与独立转写一致。末次快照只余常驻实例。每组回放一次。

| 指标 | 固定单会话 | 共享预算 |
|---|---:|---:|
| 常规请求和语音全部完成时刻（自轨迹起点起） | 252.04 s | 164.74 s |
| 到达窗口内模型已生成的 token | 940 | 1314 |
| 常规决策 / 嵌入的端到端 P95，自预定到达起计算 | 123 / 1137 ms | 368 / 1423 ms |
| 生成端到端 P95 | 162.33 s | 79.17 s |
| 语音首个非空转写最大延迟 / 末帧至最终转写最大延迟 | 4.154 / 0.223 s | 4.163 / 0.894 s |
| 最慢语音的执行实时率（执行耗时 / 音频时长） | 0.024 | 0.075 |
| 限时决策过期数 | 3 / 8 | 2 / 8 |
| 取消时已占会话数 / 取消至终止最大耗时 | 0 / 8，1.1 ms 以内 | 8 / 8，84.3 ms 以内 |
| 账本显存峰值 / 整卡实测显存峰值 | 6012 / 3567 MiB | 6940 / 3651 MiB |
| 服务进程组 PSS 峰值 | 4946 MiB | 4947 MiB |
| 账本快照数 / PSS 采样数 | 2185 / 219 | 1432 / 144 |

共享预算组完成整条轨迹更快，生成的 P95 下降，常规决策、嵌入及语音最终转写延迟上升。两组均在到达窗口内撤回一次 92 MiB 闲置池额度，均未卸载模型。共享组峰值含 5 个生成会话，取消请求具有更高优先级。该次生成实际批宽最高为 2。账本记录承诺，整卡采样包含桌面等其他进程，主存 PSS 取服务及同进程组工作进程。[固定组](../evidence/small-gpu/sustained-fixed.json) · [共享组](../evidence/small-gpu/sustained-dynamic.json)

早期版本曾在一秒内发出 4440 次授额、4439 次撤额，模型没有推进。共享调度器现为授额及等待会话的下一步共同预留资源。另一轮在持续到达时同时绑定了 35 个生成会话。经过约 574 秒只完成 12 个常规生成请求，该轮手动终止。交互策略现优先推进已经够一批的同优先级会话。两份中止记录用于复现问题。[额度活锁](../evidence/small-gpu/sustained-pool-livelock.json) · [会话积压](../evidence/small-gpu/sustained-before-ready-width.json)

复现时填写本机的模型解释器和底座目录，使用 `evidence/small-gpu/reference.json` 指定摘要的 JFK 音频。

```sh
python3 tools/catalog.py ~/models/{whisper-tiny,bge-small-zh-v1.5,kev-0.8b,Qwen3.5-0.8B} \
    --bases "$BASES" --python "$MODEL_PYTHON" --gpu-only --context 512 --chunk 32 \
    --decode-batch 4 --kv-page-tokens 8 --kv-pool-mib 128 > /tmp/four-models.json
for mode in dynamic fixed; do
    python3 tests/pressure_mixture.py /tmp/four-models.json "$JFK_WAV" "/tmp/sustained-$mode.json" --mode "$mode" --clips 8 || exit 1
done
```

### 同版本按设备任务和输入形状路由

在 Core Ultra 7 265K 的 Intel NPU 与 RTX 5060 Ti 上部署同一个 MNIST-12 模型包。GPU 目标支持单图、双图分类和特征提取，NPU 的固定图支持单图分类。测试把 NPU 的冷启动估时设为 1 ms、GPU 设为 5000 ms，以检验输入和任务约束能否优先于路由成本生效。图和权重沿用官方样本已核对过的版本。

| 初始请求 | 实际行为 |
|---|---|
| 自动选择设备，输入形状 `[1,1,28,28]` | NPU 分类完成。官方测试样本预测为 3。 |
| 自动选择设备，输入形状 `[2,1,28,28]` | GPU 一次返回两组 10 项分值。输入为官方图像的两份副本，相对参考的最大绝对误差为 0.00003052，执行期间 NPU 忙碌计数增量为零。 |
| 固定 NPU，输入双图 | 冷服务报告 `/tensors/Input3/shape` 应为 `[1,1,28,28]`，随后查询资源所有者为空。直连 SDK 的 `start` 同样拒绝。 |
| 自动选择设备，单图请求 `image-features` | GPU 返回 256 个特征，以模型分类头投影后，相对官方分类分值的最大绝对误差为 0.00002950。固定 NPU 时，服务报告该设备计划支持的任务。 |

独立 NPU 图清单也从输入端口导出相同的形状条件，已复测原单图分类、跨设备并发和故障隔离。测试结束后核对了设备节点恢复原权限。这次验证的 NPU 图只有一个输入形状。[模型包双设备结果](../evidence/intel-npu/input-routing.json) · [模型包回放脚本](../tests/package_device_routing.py) · [独立图回放脚本](../tests/intel_npu.py)

在三步 CUDA 去噪样例上，直连 SDK 可以迁入一个对原始输入有额外限制且条件匹配的执行计划；目标条件不匹配时在导出前拒绝，源会话续算至终点与独立运行输出相同。共享调度器对首次准入、首次合批和迁移使用同一计划匹配方法。[迁移回放](../evidence/small-gpu/package-checkpoints.json)

### 同设备多计划与会话兼容性

同一份 MNIST-12 包在 Intel NPU 上声明两份固定图，支持单图和双图输入。在启动任何实例之前，服务查询返回了各自的任务、设备、版本、计划 ID 和输入形状。输入三张图时，服务返回了两份计划的形状要求，此时没有资源所有者，也没有下载文件。

主存逻辑准入上限设为 113 MiB，每份计划声明常驻 96 MiB。发送原图、镜像图、两图合并、再次原图四个请求。每次只有所选图驻留，NPU 忙碌计数均有增长。两图合并的 20 个分值与两个单图请求逐项相等，原图对官方参考的最大绝对误差为 0.05233。HTTP 文件服务共收到三次 GET，分别对应公共入口和两份图。关闭文件服务后，直连 SDK 仍能从本地缓存复现双图结果。双图是一个请求中的两幅图，这项测试测量固定输入形状路由。[原始结果](../evidence/intel-npu/multiple-profiles.json) · [回放脚本](../tests/npu_profiles.py)

CUDA 另用三步 DDIM 去噪模型进行会话迁移测试。在默认隔离的两个具名计划之间，请求被拒绝后源会话继续运行，得到完整参考输出。在两个显式声明兼容的计划之间，迁移了 10 字节有效状态，目标续算输出与从头运行完全一致。稠密版与剪枝加自定义 3 位打包版另用独立公式逐项核对。此处验证的是模型包、执行和调度协议，扩散样例的输出为二维 latent。[会话结果](../evidence/small-gpu/profile-checkpoints.json) · [两种权重的数值对照](../evidence/small-gpu/model-packages.json)

复现 NPU 双图制品时，`FIXTURE` 指向单图验收用的 MNIST-12 目录，`OUT` 指向已创建的工作目录。`NPU_INCLUDE` 和 `NPU_LIB` 指向本机 Intel 编译器头文件与库。本次离线转换使用 OpenVINO 2026.4.1，产品运行时通过设备插件提交原生图。

```sh
python3 tests/models/mnist12/pair_fixture.py "$FIXTURE/mnist-12.onnx" "$OUT/pair.onnx"
python3 -c 'import openvino as ov, sys; ov.save_model(ov.convert_model(sys.argv[1]), sys.argv[2], compress_to_fp16=False)' "$OUT/pair.onnx" "$OUT/pair.xml"
g++ -std=c++17 -I"$NPU_INCLUDE" tests/models/mnist12/compile_fixture.cpp -L"$NPU_LIB" -lnpu_driver_compiler -o "$OUT/compile_fixture"
LD_LIBRARY_PATH="$NPU_LIB" "$OUT/compile_fixture" "$OUT/pair.xml" "$OUT/pair.bin" "$OUT/pair.blob"
python3 tests/npu_profiles.py "$FIXTURE" "$OUT/pair.blob" "$OUT/result.json"
```

### 流式 ASR 的私有状态和跨模型显存准入

在 RTX 5060 Ti 上，Whisper Tiny 的流式会话声明 32 MiB 显存和 16 MiB 主存。等待第一段语音时，已确认的私有音频和 KV 存储均为零。回放 11 秒 JFK 录音，分别在 4、8、11 秒触发转写。每次编码后，交叉注意力 KV 持有 18,432,000 字节显存；解码过程中，自注意力 KV 随输出增长，本次最高合计 18,751,488 字节。预览完成返回监听时，GPU 私有 KV 报告回到零。主存报告包含保留的 PCM 字节。最终 token 序列和一次性转写相同，文本与固定参考相同。[设备采样与语音结果](../evidence/small-gpu/private-session-asr.json)

在同一块卡上先预热 BGE 和 Whisper，再开启一个等待输入的 ASR 会话。BGE 的下一请求需要 32 MiB 会话额度和 256 MiB 工作区。为隔离准入算法，将 CUDA 可用显存探针固定为 304 MiB，两个模型均执行真实 GPU 前向。

| 会话记账方式 | 探针返回 | 服务可再授予 | BGE 完成时的语音会话 |
|---|---:|---:|---|
| 旧计划，按首次确认处理 | 304 MiB | 304 MiB | 仍在等音频 |
| 声明延迟分配的私有域 | 304 MiB | 272 MiB | 确认取消后 BGE 才执行 |

两次 BGE 输出均与该实例的预热参考逐项一致。304 MiB 是注入的调度输入。语音回放独立使用正常探针；会话报告只计算已确认私有的张量和音频存储，进程分配器保留空间由设备余量反映。Rust 回归另覆盖采样与增长交错、轮次内缩小、批量执行时其他会话的稳定存储、迁移换主以及主存恢复后重新确认。复现时使用包含这两个模型的新目录清单和上述参考音频。[准入记录](../evidence/small-gpu/private-session-pressure.json) · [准入回放](../tests/session_headroom.py) · [语音回放](../tests/audio_input.py)

### Qwen 和 Kev 的物理存储归属

在 RTX 5060 Ti 上运行 Qwen3.5-0.8B 和 Kev-0.8B，检查连续 KV、原生分页 KV、逐 token/头 INT8 KV 及前缀复用。回放从实际会话、Radix 节点和池中的退休页取得张量，按设备和底层存储地址独立去重，与工作进程的报告逐项比较。七组配置都执行了快照恢复，并与各自从头运行的输出核对。另用其中一组 CPU＋GPU 分层计划核对主存和显存，结论限于该布局。

| 场景 | 观测结果 |
|---|---|
| 12 个 token 的 Qwen 前缀由两个会话持有 | 原生页占 196,608 B，INT8 页含比例因子占 99,840 B。两个布局的递归状态均为 19,537,920 B。索引仍持有时计入实例前缀存储，移除索引后两个会话共用时计一次，取消其中一个后剩余会话可报告为独占。 |
| 两个不同长度的生成请求合批 | 独立枚举两行的状态地址，确认合批之后的非分页状态互相独立。共享服务另以三个请求对照独立推理，生成 token 逐项相同。 |
| Kev 决策 | 选项和决策标记保留的隐藏张量合计 6,144 B。两种 KV 布局都选择 Marie。 |
| 19 MiB 私有额度的 Qwen 恢复 | 目标需要 19,537,920 B 私有张量与 589,824 B KV 页。分别通过会话额度和页池额度后能恢复；目标池额度设为零时，在私有复制开始前拒绝，同一快照保留可用。 |
| 两个 GPU 工作者迁移 INT8 状态 | 两端分别回报源释放与目标恢复后的分配，64 个生成 token 与独立运行一致。 |

在仅支持出借 KV 空闲额度的版本 `d2f22db` 上，同卡竞争实验先预热 Qwen 与 Kev，再用 53 个 token 建立可复用的 Qwen 前缀。CUDA 余量探针固定返回 945 MiB，模型实际在 GPU 执行。扣除尚未分配的页与前缀额度后，服务可再授予 852 MiB，Kev 的请求需要 860 MiB。调度器撤回了 8 MiB 空闲页额度。撤回前后，池与索引实际持有的总量均为 79,036,416 B。Kev 完成决策后，Qwen 仍命中 48 个 token，下一 token 的所选 ID、对数概率及其余词表的总概率与第一次相同。[存储逐项对照](../evidence/small-gpu/text-storage-owners.json) · [合批输出](../evidence/small-gpu/text-storage-batch.json) · [迁移回执](../evidence/small-gpu/text-storage-transfer.json) · [额度竞争](../evidence/small-gpu/text-prefix-lending.json)

复现时，`MODELS` 是含上述两个模型的目录，`BASES` 是 Kev 所需的配套底座目录，`MODEL_PYTHON` 是能加载项目张量算子和模型依赖的解释器。

```sh
"$MODEL_PYTHON" tests/text_storage.py "$MODELS" "$BASES" /tmp/text-storage.json
python3 tests/prefix_commitments.py "$MODELS" "$BASES" "$MODEL_PYTHON" /tmp/text-prefix-lending.json
```


## 外部扩散包从同卡语言模型借用空闲额度

RTX 5060 Ti 上先让 Qwen3.5-0.8B 处理 53 个 token。前缀树和页池共持有 79,036,416 字节。随后在两个独立的服务进程中分别回放以下竞争场景，每次都先建立同一个前缀。探针返回受控的空闲显存值，模型在真实 CUDA 设备上运行。

| 前台请求 | 派发所需 / 当时可授予 | 从前缀 / 从页池撤回 | 输出对照 |
|---|---:|---:|---|
| 冷启动三步 DDIM 去噪包 | 393 / 364 MiB | 28 / 1 MiB | 两个 latent 坐标与独立参考计算的最大绝对误差为 9.14 × 10⁻⁸ 以内 |
| 已预热的 Kev-0.8B 决策 | 860 / 852 MiB | 8 / 0 MiB | 选择 Marie，概率约 0.97576 |

两次撤回都保留了全部已分配字节；服务没有卸载模型或要求分配器物理回收。重复原请求均命中 48 个 token，输出与第一次一致。释放压力后，151 个 token 的输入触发前缀扩容，剩余额度欠款归零，随后重放命中 144 个 token。[跨模型执行记录](../evidence/small-gpu/cross-architecture-cache.json)

将模型恢复到初始页额度为零的实例时，目标能把已授予前缀池的 1 MiB 空闲额度转给页池，整域额度不变。两个池都缺少额度时，同一快照在复制张量前被拒绝。Rust 调度测试另行验证了可选还款 10 MiB、下一步工作区 5 MiB 的场景：观测余量为 5 或 14 MiB 时直接步进，为 15 MiB 时还款与步进同时派发。[恢复回归](../tests/text_storage.py) · [准入回归](../crates/dispatch/tests/admission.rs)

扩散回放命令如下，省略 `--diffusion` 可运行 Kev 场景。

```sh
python3 tests/prefix_commitments.py "$MODELS" "$BASES" "$MODEL_PYTHON" /tmp/diffusion-cache.json --diffusion
```

## 同一扩散模型包在 GPU 与 NPU 间续算

一个模型版本提供 RTX 5060 Ti 的 CUDA 前向和 Intel Arrow Lake NPU 的三张原生图。两种制品来自同一份两通道、3 bit 打包权重。测试在离线构建时展开权重并编译 NPU 去噪图；GPU 路径沿用包内已有前向。NPU 上的噪声预测和 latent 更新都在图内执行，宿主负责选图、提交和保存会话状态。测试模型的输入是两个坐标，验收范围是多步模型执行和调度。

| 路径 | 实际完成三步的设备顺序 | 与独立参考计算的最大绝对误差 |
|---|---|---:|
| SDK 直接加载 GPU | GPU、GPU、GPU | 9.14 × 10⁻⁸ 以内 |
| SDK 直接加载 NPU | NPU、NPU、NPU | 0.000584 以内 |
| 服务迁移到 GPU | NPU、GPU、GPU | 0.000261 以内 |
| 服务迁移到 NPU | GPU、NPU、NPU | 0.000584 以内 |

表中使用相同起始噪声。两次迁移均在第一步完成且会话正等待追加输入时发起，传输 10 字节模型载荷，含协议元数据共 277 字节。目标从第二步继续计算。测试逐步核对实际计划与时间步，并检查硬件忙碌计数。另用三个不同输入，在同一 NPU 实例上交错运行独立会话，最大绝对误差为 0.001999 以内。

双方预热后，两个客户端分别向 GPU 和 NPU 提交 8 个请求，各执行 24 个去噪步。本次服务记录的跨设备派发区间合计重叠 3.352 ms，NPU 硬件忙碌计数增加 16.365 ms。派发时间包含进程通信、宿主代码与设备等待。此数值用于验收独立进展，硬件算子之间的重叠时间另需设备级追踪。

三张 NPU 图常驻的制品数据共 232,488 字节，绑定的输入输出端口共 48 字节。常驻主存预算为零的计划在创建图之前返回额度错误。驱动和运行时还有额外开销，计划按 128 MiB 常驻上限测试。原有 MNIST-12 的 NPU 单图与双样本图已重新通过路由回归。[实测数据](../evidence/intel-npu/cooperative-denoiser.json) · [双向迁移与并发回放](../tests/npu_model_steps.py)

复现时，构建解释器需要 NumPy 和 OpenVINO，模型工作进程需要可加载 CUDA 前向的 PyTorch 解释器以及可访问的 Intel NPU 节点。`OUT` 为工作目录，`NPU_INCLUDE` 和 `NPU_LIB` 分别含 Intel 离线编译器头文件与库。采用系统已安装的 Level Zero 依赖时可省略 `--sysroot`。运行时由设备插件直接提交图。

```sh
mkdir -p "$OUT"
python3 tools/build_intel_npu.py --sysroot "$NPU_SYSROOT"
g++ -std=c++17 -I"$NPU_INCLUDE" tests/models/mnist12/compile_fixture.cpp -L"$NPU_LIB" -Wl,-rpath-link,"$NPU_LIB" -lnpu_driver_compiler -o "$OUT/compile_fixture"
LD_LIBRARY_PATH="$NPU_LIB" "$BUILD_PYTHON" tests/models/npu_denoiser/build_fixture.py "$OUT/package" "$OUT/compile_fixture"
EDGE_INTEL_NPU_LIBRARY_PATH="$NPU_LIB" python3 tests/npu_model_steps.py "$OUT/package" "$MODEL_PYTHON" "$OUT/result.json"
```
