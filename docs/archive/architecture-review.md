# 首版架构审查 · 2026-11-30

本次按需求基线中的四层、十项职责核对代码。审查重点是同一个决定由谁做、状态由谁修改，以及 SDK 和共享服务能否从各自的正常入口复验。当前迭代优先整机调度。学习型草稿留在扩展接口之后。

## 已修复的边界问题

| 问题及可见后果 | 修改后的所有者与验证 |
|---|---|
| 离线 SDK 为一次普通推理构造带 `plan: 0` 的全局调度动作，编译 SDK 也会带入整机队列。 | 实例执行器接受本实例的会话和内存命令。共享服务适配层将整机动作转换成这些命令，处理合批、整组换出与恢复。SDK 可用 `cargo build -p muxrt --release --no-default-features --lib` 独立构建。已核对普通依赖树，并单独运行 SDK 测试。[实例命令](../../src/platform/crates/host/src/worker/command.rs) · [调度动作适配](../../src/platform/crates/host/src/worker/scheduled.rs) |
| 相同的计划在共享服务会被拒绝，直连 SDK 却能拉起 worker。复现计划声明单步工作区 1 MiB、其中一阶段 10 MiB。 | 共享契约负责部署资源的结构校验；设备在线状态和此刻可用容量分别由设备与准入模块处理。两种入口均在启动模型前返回相同的阶段预算错误。[计划契约](../../src/platform/crates/contracts/src/plan_validation.rs) · [双入口回归](../../src/products/muxrt/tests/sdk_plan_contract.rs) |
| 一轮调度同时完成就绪排序、选设备、额度检查和会话绑定，难以判断哪些步骤改变了状态。 | 路由只读，并返回候选次序。准入根据当前账本和在途回执选择动作；派发预约模块在命令发出前绑定会话并记账。三者沿用同一份整机状态和同一可替换策略。[路由](../../src/platform/crates/dispatch/src/queue/routing.rs) · [准入](../../src/platform/crates/dispatch/src/queue/admission.rs) · [预约](../../src/platform/crates/dispatch/src/queue/reservation.rs) |
| 服务要等事件队列取空才调度。在已排队的推理后加入 256 条观测查询，旧服务处理到最后一次资源查询时仍未派发模型。 | 每轮最多处理 64 个到达事件，随后检查时限、处理释放并派发，下一轮按原顺序继续消费。回归核对全部查询均应答，尾部资源查询已能看到推理预约。这是事件条数上限，单个慢事件仍可占用控制线程。[服务回归](../../src/platform/crates/host/src/service/tests.rs) |
| 调度器组批时能看到形状档位的实测时间，给单请求预测时限和排序时仍用任务阶段的平均值。密集短请求因此掩盖同模型长输入的耗时。 | 热实例新请求优先使用匹配形状的单请求测量，续算沿用自己的阶段估计。受控 CUDA 回放在模型代码中加入固定等待以区分两种输入。旧版 180 ms 过期，新版复验约 121 ms 完成，长请求也正常完成。[前后顺序及实测档位](../../replays/evidence/small-gpu/deadline-tiers/review-shape-order.json) |
| 调度回放在结束时对部署路径算摘要，期间重新构建会把结果归到另一份二进制。 | 回放改为对已启动进程的可执行文件算摘要。核对了替换磁盘路径后进程摘要仍对应原文件。有一次中途重建的回放已从版本对照剔除。[回放入口](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/live_mixture.py) |
| 连续组批在计算是否推迟开新会话时自行筛选计划，漏掉单会话容量约束。仅给目录增加一个无法装入设备的备选，就能改变另一个设备上的派发顺序。 | 路由模块统一持有候选资格、单会话容量可行性和就绪排序；截止时间模块消费候选，重启模块提供退避状态。复现用例先观察到失败，修复后已凑满的批次先推进，限时请求仍能优先派发。[路由](../../src/platform/crates/dispatch/src/queue/routing.rs) · [回归用例](../../src/platform/crates/dispatch/tests/admission.rs) |
| 物理余量观测同时负责找出借出方、执行回收策略和确认额度。它在比较成本之前就排除了所有不能单独填满缺口的实例。 | 独立回收模块负责挑选借出方和处理额度回执，物理余量模块跟踪采样及在途承诺。普通请求可使用多个单价更低且合计足额的实例，每次收到回执后重算。限时请求在有足额单实例时优先减少串行回执。缺少成本、回收不足和轮转策略均有回归覆盖。[回收](../../src/platform/crates/dispatch/src/queue/reclaim.rs) · [物理余量](../../src/platform/crates/dispatch/src/queue/headroom.rs) |
| SDK 启动时可能跳过旧目录中未登记的内存域；启动前的物理检查又归在 GPU 模型标定文件里，也被 NPU 的普通装载调用。 | 计划契约在选路及装载前核对物理域，旧目录仍可使用已登记的独立共享内存域。启动模块持有跨进程锁和当前余量检查，标定模块负责测量和生成预算。SDK 和服务共享启动入口，旧 SDK 导入路径仍可用。[计划兼容性](../../src/platform/crates/contracts/src/lib.rs) · [启动准入](../../src/platform/crates/host/src/launch.rs) · [双入口测试](../../src/products/muxrt/tests/sdk_plan_contract.rs) |

## 十项职责的审查结论

| 模块 | 当前边界与判断 |
|---|---|
| 全局调度核心 | 拥有队列、绑定、额度与派发时点。路由和预约已分开，准入内的回收、等待、换出仍有较强的顺序依赖。后续调整应同时回放普通、限时和资源不足的候选。 |
| 调度策略 | 调度核心通过策略接口取得排序、驻留和借用偏好；物理容量、设备完成和归还回执由核心强制执行。时间预测由调度器结合实测提供。[策略接口](../../src/platform/crates/dispatch/src/policy.rs) |
| 推理执行器 | SDK 和共享服务共用实例前向，调用方可以独立编译并直接使用 SDK。批次和迁移仍由服务适配层组织。 |
| 模型与任务插件 | 权重格式、任务输入、前向和可暂停边界归模型包。当前调度改动按任务、形状、时间和物理域工作。回归使用多种模型，调度核心未引入模型名称判断。[模型包](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/model_package.py) |
| 会话管理 | 共享服务拥有全局绑定，执行器和模型持有私有状态。流式输入通过序号、边界和快照确认续算位置。复验了 HTTP 追加输入、到期处理、SDK 会话恢复和故障隔离。[调度端输入](../../src/platform/crates/dispatch/src/queue/inputs.rs) · [SDK 恢复](../../src/platform/crates/host/src/recovery.rs) |
| 放置与传输 | 运行时跟踪张量存储与引用；调度侧按实际物理域预留迁移空间并结算。NPU 共享主存与 GPU 竞争的步间用例再次通过。[实例放置](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/placement.py) · [迁移](../../src/platform/crates/dispatch/src/queue/relocation.rs) |
| 运行时缓存管理 | 逻辑前缀、物理 KV 页与主存快照有独立所有者。调度器只消费额度、占用和可归还量。主存缓冲区前缀测试通过。[前缀索引](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/prefix_cache.py) · [物理页](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/kv_pages.py) |
| 设备后端与算子 | 图、设备命令、完成事件归具体后端。各设备队列可以共享物理域；内置余量探测与 CUDA 保留量仍有设备命名约定，接入具有新内存域的设备时需要复核。[设备插件](../../src/plugins/devices) · [余量计算](../../src/platform/crates/dispatch/src/queue/headroom.rs) |
| 可选解码与模型扩展 | 草稿提议与目标验证存在独立边界。此次审查沿用现有插件结果，工作量集中于调度。[草稿插件](https://github.com/WarpFoundry/MuxRT/tree/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/plugins/llm/decoding) |
| 设备发现、制品与实例管理 | 插件负责发现，制品准备和实例生命周期有独立入口。单实例故障与其他实例的行为需通过服务路径核对，单个模型前向成功只能证明模型可执行。[制品处理](../../src/platform/crates/host/src/install.rs) · [实例管理](../../src/platform/crates/host/src/service/actor.rs) |

接入层的 HTTP、Unix socket 和 SDK 分别承担协议适配、服务传输和应用调用。日志模块记录各状态所有者发布的事件。此次复验了外部 HTTP 适配器替换、SDK 日志和查询流量下的实际派发。[HTTP 接入](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/http_access.py) · [服务传输](../../src/platform/crates/host/src/service/transport.rs) · [日志](../../src/platform/crates/host/src/journal.rs)

## 真实负载与尚待解决的问题

RTX 5060 Ti，110 秒到达窗口。每轮 341 个常规请求，包含生成、决策、嵌入、流式转写，另有 10 个 250 ms 限时决策及 10 次取消。四组依次串行运行，核对了音频、参考输出、到达轨迹及逻辑设备上限。下表按配置配对展示，每个单元格来自一次回放。

| 配置 | 旧版 / 形状耗时修复后的限时命中 | 普通决策 P95，毫秒 | 窗口内生成 token |
|---|---|---|---|
| 原部署工作区 | 10/10、10/10 | 204.19、179.11 | 2175、2248 |
| 为本例 Kev 短输入启用单请求测量档位 | 9/10、9/10 | 603.64、676.27 | 2060、2025 |

第二组两版均在首次限时请求排队时超时，均出现 Qwen 及 Kev 常驻内存回收。形状耗时修复后，该组余下九个限时请求都使用 128 MiB 档位。实验没有单独控制权重回收，所以仍需分离其影响。这个部署档位仅作为对照保存。下一项调度工作应复现首个限时请求与权重回收的时间线，核对收回的容量、随后重建的成本，以及可供选择的其他动作。[四组数据及摘要](../../replays/evidence/small-gpu/deadline-tiers) · [回放脚本](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/pressure_mixture.py)

完成调度职责拆分、服务事件轮次和 SDK 独立编译后，使用原部署工作区再次回放。341 个常规请求通过参考对照，250 ms 限时请求命中 9/10，普通决策 P95 为 244.18 ms，窗口内生成 2248 token，排空用时 160.39 秒。与上表对照，限时稳定性仍是交付缺口。[本次完整回放](../../replays/evidence/small-gpu/deadline-tiers/review-final.json.gz)

### 构建和运行验证

- 默认特性下，`cargo test --offline --locked --workspace` 通过 137 项。关闭调度服务特性后，`cargo test --offline --locked -p muxrt --no-default-features` 通过 11 项，两组有重叠。Release SDK 独立构建成功，`cargo tree -p muxrt --no-default-features -e normal` 的普通依赖树不含 `dispatch`。
- Intel NPU 的模型有 112 MiB 启动需求。共享主存读数为 111 MiB 时，服务和 SDK 都拒绝新增实例，原实例继续工作；读数增至 112 MiB 后 SDK 输出与参考一致。服务重试也通过。已核对临时设备授权恢复。[两入口准入](../../replays/evidence/intel-npu/review-sdk-admission.json) · [跨设备安全点与主存借用](../../replays/evidence/intel-npu/review-start-safe-point.json)
- 另外运行了 HTTP 适配器替换、流式输入边界、CPU 工作进程超时隔离和主存前缀测试。完整产品验收仍以需求基线和各硬件路径的独立记录为准。

## 回收与路由修复后的复验

在 RTX 5060 Ti 上让同一个扩散请求产生 4 MiB 缺口，同时保持三个模型实例常驻。基线为 `1c84ea3`，新策略使用 `ca1a1f5`。两轮均确认归还 4 MiB。基线回收一个压缩表，下一次访问的权重重建用时 1.404 ms；新策略分别回收两个 2 MiB 稠密表，两次重建为 0.268 和 0.201 ms。扩散结果和三个实例恢复后的打分均通过参考对照。这里的时间仅覆盖该轮实际权重重建。原有双实例用例的交互策略、轮转策略及部分归还路径也通过。[设备回执](../../replays/evidence/small-gpu/partial-reclaim-donors.json) · [可复现对照](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/scheduler/reclaim_donors.py)

在同一卡上，用 `dc229c2` 和此前相同的短输入档位再跑四模型，输入到达、音频、参考输出摘要及设备限额一致。341 个普通请求完成。首个 250 ms 决策请求排队到期，其余九个命中。普通决策从计划到达至完成的 P95 从上一轮的 676.27 ms 变为 696.69 ms，窗口内生成从 2025 变为 1954 token。首个限时请求的三次队列快照分别显示 GPU 可授额 23、59、59 MiB，Kev 仍常驻，且从未派发该请求。Qwen 与 Kev 在整轮分别归还 638 和 670 MiB。汇总计数无法给出这两次归还相对超时的准确时点。定位该缺口需要在同一请求时间线上关联等待原因、派发决定与回收回执。[修复后回放](../../replays/evidence/small-gpu/deadline-tiers/review-routing-reclaim.json.gz) · [同档位上轮回放](../../replays/evidence/small-gpu/deadline-tiers/after-profiled.json.gz)

启动准入拆分后，全工作区 139 项测试通过；关闭服务特性的 SDK 单独通过 11 项。Intel NPU 的共享主存启动边界经服务与独立 SDK 重跑。读数 111 MiB 时两个入口均拒绝需要 112 MiB 的新实例，原实例继续运行，读数 112 MiB 后重试与参考输出一致。本轮结果同已归档回执逐字节一致，设备节点权限已恢复。[NPU 启动回执](../../replays/evidence/intel-npu/review-sdk-admission.json)

## 首次限时请求与公共模块边界的复验

通过同一请求的准入事件和回收回执定位了首个 250 ms 决策请求的超时。首次前向留下的分配已经常驻，调度器随后仍按 1385 MiB 临时工作区预约，加上会话共需 1413 MiB。当时可授额度为 658 MiB，回收其他实例的缓存也未及时补足。现在匹配的普通请求可在已有额度内复测热工作区。两轮回放测得 128 MiB，首个限时请求分别用时 98.86 和 45.84 ms，十个限时请求均命中。工作区复测和安全点归还由调度器处理，模型包保持原有前向接口。[同一负载下的三轮数据](../acceptance.md#首版交付与复测)

公共 GPU 标定逻辑已移除示例模型启动路径的白名单。仓库外模型用自定义命令提供运行时身份，服务和独立 SDK 输出与参考一致。更改运行时身份会使旧测量失效。精简安装单独验证了代码与权重打包、版本校验和实际加载。[启动器身份复验](../../replays/evidence/small-gpu/external-profile-identity.json) · [精简安装复验](../../replays/evidence/small-gpu/release-packages.json)
