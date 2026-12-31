# 需求、实现与提交对照

**矩阵路径的激活舍入（2026-12-31）**　[同输入首层对照、开发集及两轮服务实测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/routed-activation/)中，候选方案答对 249/384 题，仍漏掉两轮 Flare 均答对的 6 题。512 Token 的设备预填充和首 Token 延迟分别为 343.42、343.96 毫秒。相比此前锁页服务，15 条正式测速输入中有 12 条生成序列不同。未复测留出集或进行交替验收，保留默认引擎。

**矩阵预填充联合调度（2026-12-31）**　[宽专家分组和混合层矩阵复用](../replays/evidence/graph-checkpoint/qwen4-fp4-local/joint-tiles/)将实验路径的 512 Token 原生首步中位数从 391.60 降至 340.89 毫秒。384 题的预测和最高分与旧矩阵方案一致，仍只答对 234 题。另测缩放与舍入方案答对 241 题，漏掉 15 道 Flare 两轮都答对的题。两项均未进入默认引擎。

**长输入计算耗时（2026-12-31）**　[锁页计划的 GPU 跟踪](../replays/evidence/graph-checkpoint/qwen4-fp4-local/prefill-budget/)显示，512 Token 档内核耗时中位数为 551.97 毫秒。逐请求扣除 MXFP8 投影或专家计算，剩余内核分别仍需 346.32 或 356.62 毫秒，均高于历史 Flare 设备预填充的 276.13 毫秒。该估算仅用于研发排序。两种投影调度的完整词表分数一致但速度下降，保留原实现。

**预加载专家锁页（2026-12-31）**　[同一服务程序的两组配置](../replays/evidence/graph-checkpoint/qwen4-fp4-local/pinned-preload/)在 16、128、512 Token 的首 Token 延迟中位数分别从 55.40、202.95、608.06 毫秒降至 39.44、155.46、559.32 毫秒。180 次请求的输出 ID 和对数概率均与原版一致。128 Token 解码吞吐下降 4.8%。该方案允许锁定 6,615 MiB 主机内存，仅显式启用。未通过与 Flare 的同条件验收。

**主机路由工作区（2026-12-31）**　[同机配对测试](../replays/evidence/graph-checkpoint/qwen4-fp4-local/route-workspace/)中，跨层复用队列后，24 道开发题两轮共 48 对请求的原生首步耗时中位数从 489.63 降至 481.37 毫秒。五个进程的全词表输出摘要均与原版一致。换提示词时，16、512 Token 解码吞吐分别下降 0.35%、0.52%。尚未通过与 Flare 的正式对照。

**首层专家选择（2026-12-31）**　[同输入回放与三组开发集结果](../replays/evidence/graph-checkpoint/qwen4-fp4-local/router-order/)显示，在相同 BF16 分数下，并列处理使 22,528 个入选位置中有 975 个选到了原集合外的专家。优先较大编号、再保留 FP32 概率、将这两项合入矩阵预填充方案，分别答对 233、238、238 题，均低于原版的 245/384。后两组各漏掉 8 道 Flare 两轮均答对的题。保留默认实现，未重跑留出集或正式测速。

**专家传输来源与预填充分段（2026-12-31）**　[两组独立服务记录](../replays/evidence/graph-checkpoint/qwen4-fp4-local/transfer-sets/)覆盖 192 条请求，逐层核对 Flare 传输来源集合。每次路由开始时均未观察到上一轮同层写入的槽位残留，仍有来源集合相同而分数不同的请求。MuxRT 对两条 256 Token 输入分别整段和分段计算，最终全词表分数逐位一致。首层专家选择数与独立服务的传输来源数存在差异，尚未证明专家编号一一对应。

**独立基线的分层传输复测（2026-12-31）**　[三次独立启动、288 条请求](../replays/evidence/graph-checkpoint/qwen4-fp4-local/layer-traffic/)中，Flare 专家显存池缩至 216 MiB 后，相同输入在 256 行图上仍出现分数波动。512 行图有一组输入在第 1 层已出现传输量差异，早于首次全注意力。分层字节数之和逐请求匹配服务端计数，传输量不能单独证明路由变化。未改变正式验收配置。

**共享输入的投影调度（2026-12-31）**　[四轮原生进程对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/fanout-span/)在长输入的对齐投影间共享一次激活舍入，每个宽投影按 16 行独立调度。512 Token 变化输入首步中位数从 606.55 降至 599.62 毫秒，10 组均改善。360 条请求的生成结果与缓存统计一致，独立复测的 1,080 行全词表分数逐位一致。尚未达到 Flare 验收要求。

**长输入矩阵调度（2026-12-31）**　[同一执行计划的原生对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/matrix-prefill/)在 512 Token 上将首步耗时中位数从 611.33 降至 452.96 毫秒，主要差异出现在 MXFP8 投影。384 道开发题中答对数从 245 降至 234，漏掉两轮 Flare 均答对的题数从 9 增至 12。拒绝该候选，保留正式路径。未使用保留集。

**专家排列与输出（2026-12-31）**　[首层独立复测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/fused-order/)固定输入和专家分区。256 Token 的 32 次重新排列中，32,768 次任务位置比较有 25,108 次不同，专家输出和分区求和均逐位一致。128 Token 排列及输出均稳定。尚未解释 Flare 整机答案变化，精度和速度验收仍未通过。

**专家分组宽度（2026-12-31）**　[三次原生进程对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/eight-routes/)保持 224 个任务的批次上限。两个八任务候选在 128 和 512 Token 上均慢于四任务原版，270 条请求的生成结果与缓存统计一致。保留四任务分组。

**跨阶段复用预填充工作区（2026-12-31）**　[GPU 活动与四轮服务对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/prefill-workspace/)复用专家输出与更新缓冲区，无需增加显存额度。512 Token 的内核启动次数从 6,814 降至 3,481，客户端首 Token 延迟中位数从 629.33 降至 610.64 毫秒，10 组配对均改善。16 Token 只有 5 组改善，解码从 68.47 降至 68.39 Token/s。1,080 行全词表分数、38 条边界请求和 2,880 个服务生成位置均与原版一致。尚未达到 Flare 验收要求。

**专家回传与计算重叠（2026-12-31）**　[四轮原生对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/deferred-restores/)保持缓存访问顺序，回传权重时先执行可用任务。360 条请求的输出和缓存统计完全一致，但 24 道开发题在两组对照中均变慢，首步配对中位耗时增加 17.12 毫秒。保留原有调度。

**专家任务排列与可重复性（2026-12-31）**　[离线重放](../replays/evidence/graph-checkpoint/qwen4-fp4-local/route-order/)使用同一开发请求的两个前缀。固定路由后，Flare 的 128 行打包顺序稳定，256 行的 78 组任务均产生多种排列，未出现重复、遗漏或专家错配。MuxRT 在专家内部重放这 16 轮排列时，全词表分数逐位相同。尚未证明排列变化导致 Flare 的输出变化。

**路由系数随归并内核提交（2026-12-31）**　[四轮服务对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/route-coefficients/)覆盖 180 次请求，全部 2,880 个生成位置的 ID 和对数概率一致。两组对照的三档设备预填充及首 Token 延迟均下降。512 Token 的首 Token 延迟中位数从 637.90 降至 630.37 毫秒，后续解码从 68.02 降至 67.66 Token/s。保留单行紧凑参数和超限回退。此项仅对照 MuxRT 原版，Flare 验收仍未通过。

**全词表回归检查（2026-12-31）**　[90 条请求的可复用检查](../replays/evidence/graph-checkpoint/qwen4-fp4-local/warp-projections/)逐流核对 1,080 行分数。两种投影调度均与原版完全一致，但轮换 512 Token 的首步中位耗时从 633.25 毫秒升至 667.10 和 669.56 毫秒，保留默认实现。

**W4A16 缩放读取（2026-12-31）**　[部署内核读取范围核对](../replays/evidence/graph-checkpoint/qwen4-fp4-local/fused-scales/)覆盖 715 次图调用和 4 个融合内核，8 处直接权重读取均受 128 元素范围限制，不跨入相邻激活向量。原始校验仍有 30,720 个激活倒数不匹配，未证明间接访问及算术等价性。

**专家驻留（2026-12-31）**　[分层保留近期专家](../replays/evidence/graph-checkpoint/qwen4-fp4-local/expert-retention/)在 90 条请求上保持 1,080 行全词表分数一致。四次服务运行中，128 和 512 Token 的首 Token 延迟中位数分别降至 201.23 和 628.39 毫秒，16 Token 从 57.33 升至 67.14 毫秒。仅在预加载计划构建时显式使用 `--retain-experts` 启用。默认保留共享 LRU。未通过 Flare 验收。

**专家搬运计数（2026-12-31）**　[90 条原生请求](../replays/evidence/graph-checkpoint/qwen4-fp4-local/restore-counts/)中，文件加载计数均为零。24 道不同开发题预填充时从主存恢复专家权重的中位数为 1,577 次，约 2,661 MiB。计数仅覆盖专家缓存恢复，不代表总线实测流量。

**预填充组合试验（2026-12-31）**　[同一计划两套原生执行路径](../replays/evidence/graph-checkpoint/qwen4-fp4-local/aligned-prefill/)中，主分支复现了 384 道开发题的全部答案。组合版在固定 512 Token 请求上首步耗时下降，但开发集答对数从 245 降至 232，中位耗时从 472.02 升至 489.06 毫秒，保留默认路径。

**末层查询裁剪（2026-12-31）**　[两轮原生执行对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/terminal-queries/)中，末层保留全部 KV 写入，仅计算所需位置的查询。512 Token 首行分数耗时中位数分别由 614.3、620.6 毫秒降至 607.9、607.2 毫秒。四次运行各 62 行全词表分数摘要一致。末次对照期间有后台编译，仍需独立服务验收。

**Qwen4 重复性（2026-12-31）**　[相同顺序的 256 条请求](../replays/evidence/graph-checkpoint/qwen4-fp4-local/request-order/)中，MuxRT 的 246 次重复请求全词表分数逐位一致。Flare 在 297 Token 的 8 对连续相同请求中有 2 对首选不同，均无并列。尚未通过精度和速度验收。

**Qwen4 完整请求对照（2026-12-31）**　[两遍开发集逐题追踪](../replays/evidence/graph-checkpoint/qwen4-fp4-local/request-graphs/)中，Flare 换答案的 37 题两次都使用相同的图序列，其中 31 题两次最高分均唯一。MuxRT 已存答案分别漏掉 Flare 答对的 13、16 题，合计 21 道不同的题。该诊断未重新测速，未通过精度验收。

**Qwen4 首层混合输出（2026-12-31）**　[三档计算图独立复放](../replays/evidence/graph-checkpoint/qwen4-fp4-local/mixer-stages/)中，原生试验路径在 3,072 个输入位置上与对应图的投影、激活和合并输出逐元素一致。相同输入在 Flare 的 128 行与 256 行图间有 127 个位置的合并输出不同。推广到各层后，开发集答对数从 245 降至 240，未进入默认路径。

**Qwen4 第一层对照（2026-12-31）**　[独立复放](../replays/evidence/graph-checkpoint/qwen4-fp4-local/first-mix/)覆盖 3,072 个输入位置。嵌入与四组复制结果一致，首个观测差异出现在分组归一化。调整求和顺序消除了该处 91 个 BF16 差异，但应用到全部混合层后开发集答对数从 245 降至 240，未进入默认路径。

**Qwen4 联合预填充试验（2026-12-31）**　[投影、路由专家和末层输入精度联合测试](../replays/evidence/graph-checkpoint/qwen4-fp4-local/joint-prefill/)中，开发集答对数从 245 降至 236。两次 Flare 都答对而 MuxRT 答错的题从 9 增至 15。该方案未通过精度门槛，未进入默认路径，未运行留出集。

**Qwen4 分组专家预填充（2026-12-31）**　[两组交叉实测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/grouped-strides/)中，512 Token 热启动首字延迟中位数分别由 670.51 降至 644.93 毫秒、由 670.63 降至 644.41 毫秒。解码吞吐一降一升。768 题答案、开发集全词表分数和 5 组断点续推与旧版一致。与 Flare 的速度和逐题精度验收仍未通过。

**Qwen4 预填充投影（2026-12-31）**　[相同输入缓存计划下的两组交叉测试](../replays/evidence/graph-checkpoint/qwen4-fp4-local/known-strides/)覆盖 360 个请求。禁用交换时，512 Token 首字延迟中位数从 731.60 降至 672.50 毫秒，解码吞吐从 67.92 变为 67.85 Token/s。768 题答案、开发集全词表分数及断点续推结果与改动前一致。与 Flare 的预填充性能和逐题精度目标仍未达到。

**Qwen4 输入表常驻主存（2026-12-31）**　[四轮交叉实测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/input-cache/)中，缓存版在 30 对请求中的 29 对更快返回首个 Token。512 Token 首字延迟中位数由 787.81 降至 727.86 毫秒。主机预算从 7,383 增至 19,340 MiB，启动耗时增加，按需读取仍是默认方案。768 题答案和开发集全词表分数与原版一致。与 Flare 对照的精度和速度验收仍未通过。

**Qwen4 权重元数据（2026-12-31）**　[九分片解析与服务复测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/header-load/)保留逐对象重复键检查。127,184 项元数据两轮解析由 10.07、10.20 秒降至 0.29、0.27 秒。与并行读取合并后，512 Token 首 Token 延迟中位数为 789.90、791.11 毫秒，解码为 44.25、67.83 Token/s。768 题和原版逐题相同，独立对照未通过。

**Qwen4 稀疏输入并行读取（2026-12-31）**　[四次服务交叉复测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/parallel-gather/)中，128、512 Token 各 10 对请求的首 Token 延迟均下降，中位数分别由 254.29、831.62 降至 241.22、784.84 毫秒。16 Token 未见稳定收益。180 次请求的输出与分数均与原版一致。

**Qwen4 原生 FP4 转换（2026-12-31）**　[同代码编译目标对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/native-fp4/)中，混合模型工作进程默认使用 SM120a，保留通用 PTX。512 Token 单次预填充内核总耗时由 829.07 降至 666.41 毫秒。五轮服务首 Token 延迟中位数为 836.01 毫秒，解码为 67.89 Token/s。与原版 768 题逐题一致，仍漏掉 Flare 两轮都答对的 20 题。尚未达到发布条件。

**Qwen4 MXFP8 矩阵调度（2026-12-31）**　[单序累加实验](../replays/evidence/graph-checkpoint/qwen4-fp4-local/mx-span/)在 512 Token 下将投影相关内核合计由 263.71 降至 59.81 毫秒。开发集丢失 19 题、挽回 8 题，解码变慢。保留原版，未运行留出集。

**Qwen4 独立投影（2026-12-31）**　[四组 GPU 追踪](../replays/evidence/graph-checkpoint/qwen4-fp4-local/projection-span/)中，最终版本让对齐且行数为 16 倍数、至少 32 行的独立 MXFP8 宽投影复用权重。512 Token 单次预填充内核总耗时由 834.60 降至 829.07 毫秒，开发集 95,354,880 个分数逐位一致。本次未复测留出集或两端服务速度。

**Qwen4 实际图参数（2026-12-31）**　[Flare 驱动回调记录](../replays/evidence/graph-checkpoint/qwen4-fp4-local/live-bindings/)覆盖 49 次请求。5 种专家图中受检的 3 类内核参数与导出图一致，融合内核未直接接收激活缩放暂存地址。原始 30,720 项激活缩放检查仍失败，尚不能确认两端计算精度一致。

**Qwen4 分块递归（2026-12-31）**　[16 行分块实验](../replays/evidence/graph-checkpoint/qwen4-fp4-local/delta-tiles/)中，512 Token 的递归部分从 31.88 降至 8.68 毫秒。开发集挽回 13 题、丢失 18 题，正确数从 245 降到 240。与 Flare 两轮答案的符合度均下降。保留原递归路径，未动留出集。

**Qwen4 选择性重算（2026-12-31）**　[实验构建与原版交叉复测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/sparse-replay/)中，512 Token 首 Token 延迟中位数从 956.08 降到 919.07 毫秒，短输入改善不稳定。768 题与原版逐题一致。重算依据是经验估计，默认关闭。与独立 Flare 对照的精度和速度要求仍未达成。

**Qwen4 Tensor Core 专家批处理（2026-12-31）**　[三组隔离实验](../replays/evidence/graph-checkpoint/qwen4-fp4-local/routed-mma/)中，全量切换使 512 Token 的预填充内核总耗时从 834.60 降至 644.60 毫秒，但开发集从 245 题正确降到 232 题。选择性重算在 9 次追踪请求上恢复了原版答案和分数，耗时仍高于原版。保留原执行路径。

**Qwen4 分组投影（2026-12-31）**　[同一预加载方案的交叉复测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/packed-scale/)中，512 Token 的首 Token 延迟中位数从 959.21 降至 950.88 毫秒，128 Token 的解码吞吐从 66.38 降至 60.75 Token/s。只调整分组投影的权重解包，768 题与原版逐题一致。尚未达到 Flare 验收目标。

**Qwen4 专家输出精度（2026-12-31）**　[384 道开发题分支对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/route-products/)中，同时调整路由和共享专家舍入挽回了 4 道短题中的 3 道，却丢掉原本答对的 21 道题。三个候选均未采用。原版组全部词表分数与上次逐字节一致。

**Qwen4 词表投影精度（2026-12-31）**　[开发集六种计算组合](../replays/evidence/graph-checkpoint/qwen4-fp4-local/vocabulary-rounding/)分别检查词表输入、最后一层共享专家输入和最终写入精度。两个候选总分提高到 246/384，但分别丢失 2 题和 1 题。第 203 和 8381 题的正确答案在所有组合中都严格低于最高分。保留现有执行路径，未对留出集调参。

**Qwen4 重复性与图容量（2026-12-31）**　[逐请求 CUDA 图追踪与原有 768 题复核](../replays/evidence/graph-checkpoint/qwen4-fp4-local/reference-lengths/)表明，独立 Flare 两轮变化的 62 个答案都来自超过 128 Token 的题目。同一张 256 容量图重复执行相同输入时仍有分数波动。MuxRT 在 324 次诊断请求中逐输入复现分数，但短题中仍漏掉 7 道 Flare 两次都答对的题。保留所有原有验收条件。

**Qwen4 专家输入复用（2026-12-31）**　[相同预加载计划下的四组配对](../replays/evidence/graph-checkpoint/qwen4-fp4-local/preloaded-pairs/)中，512 Token 的首 Token 延迟中位数从 999 降到 978 毫秒，20 次配对有 15 次更快。按需加载时的既有测试未能证明稳定收益。768 题输出未变，29 个提示的 14,402,560 个词表分数逐字节一致。仍未达到独立 Flare 基线。

**Qwen4 递归状态更新（2026-12-31）**　[相同预加载计划下的两轮对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/recurrent-columns/)中，512 Token 的递归更新累计时间从 88 降到 32 毫秒，首 Token 延迟中位数从 1,057 降到 1,002 毫秒。128 Token 解码中位数下降 2.2%。768 题输出与改动前一致，尚未达到独立基线。

**Qwen4 专家预加载（2026-12-31）**　[同一程序的两套计划](../replays/evidence/graph-checkpoint/qwen4-fp4-local/dynamic-preload/)在 16、128、512 Token 下的首 Token 延迟中位数分别从 171、385、1,122 降至 78、306、1,055 毫秒。512 Token 有一轮按需加载更快。预加载增加了启动时间和主存占用，默认关闭。768 题与原有 A16 输出逐题一致，仍漏掉独立 Flare 两轮都答对的 20 题。

**Qwen4 输出缓冲区复用（2026-12-31）**　[四组新旧版本对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/readout-reuse/)中，预填充单批最多处理 224 个专家任务。512 Token 的 20 次配对请求中有 17 次首 Token 更快，中位数从 1,214 降至 1,127 毫秒。单独跟踪时 GPU 空闲增加，16 Token 解码中位数略降。768 题逐题输出不变，仍未达到独立基线。

**Qwen4 独立计算图核对（2026-12-31）**　[参数绑定与两批 GPU 追踪](../replays/evidence/graph-checkpoint/qwen4-fp4-local/gb206-replay/operands.md)覆盖 19 张图的 715 次 W4A16 调用及 30 个实测请求。融合计算直接引用两组权重缩放，未发现直接引用两组激活缩放。原有 30,720 个激活倒数差异仍保留，间接访问、舍入顺序和逐题一致性尚未证实。

**Qwen4 专家批次调度（2026-12-31）**　[四个候选方案与旧版对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/expert-dispatch/)中，构建批次时检查权重对齐的方案将 512 Token 的专家计算与激活累计时间从 527 降至 500 毫秒。新旧版本交替复测的首 Token 延迟中位数从 1,217 降至 1,154 毫秒。768 道题的输出均未改变。独立 Flare 速度与逐题精度目标仍未达到。

**Qwen4 路由与批量投影（2026-12-31）**　[新旧版本交替复测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/dense-pairs/)中，16、128、512 Token 的首 Token 延迟中位数从 114、402、1,319 毫秒降至 97、368、1,172 毫秒。512 Token 的解码收益在两轮中方向相反。768 题逐题输出不变，仍有 20 道两轮 Flare 均答对的题未答对，本轮未做新的独立基线测试。

**Qwen4 分片读取与同卡对照（2026-12-30）**　[相邻区间合并与独立复测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/scattered-reads/)覆盖 10,240 个专家，保留原始权重字节、类型与缩放。768 道题逐题结果未变。五轮交替测速中，512 Token 的首 Token 延迟为 1,385 / 277 毫秒，解码吞吐为 56.54 / 72.64 Token/s（MuxRT / Flare）。独立设备测量的预填充时间为 1,740 / 278 毫秒。三档均未达到发布标准。

**Qwen4 主存缓存（2026-12-30）**　[锁页额度与同一可执行文件对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/host-pages/)验证了 AxonMill 计划可在已有主存预算内指定锁页上限。首次和后续分配失败均能回退。开启 606 个槽后，512 Token 的首 Token 延迟中位数从 1,327 增至 1,372 毫秒，解码吞吐从 57.05 增至 57.53 Token/s。收益不稳定，默认关闭。768 个答案与原版一致，独立基线仍未通过。

**Qwen4 矩阵调度实验（2026-12-30）**　[W4A16 矩阵路径](../replays/evidence/graph-checkpoint/qwen4-fp4-local/matrix-routes/)在 512 Token 的单次设备跟踪中将路由投影累计时间从 526 降到 217 毫秒，但 768 道题的答对数从 493 降至 479。两轮 Flare 都答对的题中，漏答数从 20 增至 27。保留实验记录，默认执行路径不变。

**Qwen4 路由批处理与同卡复测（2026-12-30）**　[不足四行的专家分组与独立对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/route-tails/#independent-gb206-comparison)保留原始权重及 768 道题的逐题结果。五轮交替测试中，16、128、512 Token 的首 Token 延迟分别为 Flare 的 2.20、2.91、4.98 倍，解码吞吐分别低 29.4%、34.8%、29.6%。另五轮设备测量的预填充耗时也全部落后。部署缩放和逐题精度仍未对齐，未达到发布标准。

**Qwen4 预填充批处理（2026-12-30）**　[同一执行计划的新旧版实测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/prefill-grid/)中，512 Token 的内核启动次数从 69,022 降至 11,542，首 Token 延迟中位数从 1,687 毫秒降至 1,343 毫秒。新版两组测速在最后运行，解码差异可能受运行顺序影响。两套题共 768 个答案与旧版逐题一致。独立 Flare 精度和速度目标仍未通过。

**Qwen4 同卡交替实测（2026-12-30）**　[本地 GB206 对照与逐题结果](../replays/evidence/graph-checkpoint/qwen4-fp4-local/gb206-replay/)覆盖五轮客户端和五轮独立设备测量。16、128、512 token 三档的 MuxRT 首 token 用时分别为 Flare 的 1.81、4.56、7.04 倍，解码吞吐分别低 13.8%、16.9%、10.9%。两轮 Flare 分别答对 497 和 482 题，MuxRT 归档结果为 493 题，仍漏掉两轮 Flare 都答对的 20 题。原始权重校验通过，部署制品中 30,720 个输入缩放倒数未对齐。当前只记录诊断，未达到发布标准。

**Qwen4 残差舍入诊断（2026-12-30）**　[只改变残差写回计算的隔离实验](../replays/evidence/graph-checkpoint/qwen4-fp4-local/residual-rounding/)在 768 道题中找回 27 道、丢失 34 道，答对数从 493 降至 486。两轮 Flare 都答对而 MuxRT 漏答的题从 22 增至 29。两轮中至少一轮答对的 509 题里，原版漏答 42 题，实验版漏答 44 题。未采用实验改动，跨引擎精度验收仍未通过。

**Qwen4 MXFP8 双列读取（2026-12-30）**　[四组服务对照和两组中间实验](../replays/evidence/graph-checkpoint/qwen4-fp4-local/tile-policy/)中，512 token 首 token 延迟的合并中位数从 1,689 降至 1,631 毫秒，20 对中 18 对更快。16 token 合并中位数增加约 8 毫秒，512 token 解码吞吐从 57.10 降至 56.55 tokens/s。450 次服务请求的输出和分数、14,402,560 个原始 FP32 分数均复现原版。五档续跑和 768 道题逐题核验通过。仍未通过 Flare 验收。

**Qwen4 专家分组（2026-12-30）**　[四组服务对照与两组中间实验](../replays/evidence/graph-checkpoint/qwen4-fp4-local/route-widths/)保留四任务分组，在批次入口检查地址对齐并共享归约。512 token 首 token 延迟的合并中位数从 1,954 降至 1,703 毫秒，20 对输入中 15 对变快。解码只快了 8 对。450 次请求输出及分数、14,402,560 个 FP32 分数复现原版。五档续跑和 768 道题逐题核验通过。仍未通过 Flare 验收。

**Qwen4 并行注意力（2026-12-30）**　[同卡两组服务对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/exact-products/#parallel-causal-scores)中，512 token 输入后的解码吞吐分别提高 18.0% 和 21.6%，首 token 延迟分别下降 3.5% 和 4.8%。同时检查了向量化 NVFP4 权重与缩放值相乘的全部 4,064 种有效组合。两项改动合并后，14,402,560 个原始 FP32 分数与改动前逐位一致。五档续跑和 768 道题的输出均复现原版。仍未通过 Flare 验收。

**Qwen4 专家上传（2026-12-30）**　[独立上传流与原版对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/expert-stream/)中，512 token 首 token 延迟中位数分别下降 6.3% 和 6.6%。跟踪时 494 次预填充专家上传中有 309 次与计算重叠，解码阶段未见重叠。180 次服务请求的输出与分数、14,402,560 个原始 FP32 分数完全一致。五档续跑和 768 道题的输出均与原版一致。仍未通过 Flare 验收。

**Qwen4 预填充归约（2026-12-30）**　[两组反向启动的同卡对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/warp-fold/)中，512 token 首 token 延迟中位数分别下降 10.1% 和 8.2%。完整投影分块由同一组线程协作归约，保留原有加法树。180 次服务请求的输出 ID 与分数、14,402,560 个原始 FP32 分数均复现原版。五档续跑与 768 道题复测一致。单次跟踪中设备空闲时间增加，解码路径未改，仍未通过 Flare 验收。

**Qwen4 专家读取（2026-12-30）**　[四组同卡进程对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/queued-reads/)中，预填充按路由提前读取最多两个专家。16 token 输入的四组首 token 延迟中位数均下降，128 和 512 token 各有两组变慢。14,402,560 个 FP32 分数逐位一致，五档续跑及 768 道题的输出与原版一致。开发集答对 245 题，留出集答对 248 题。尚未通过 Flare 验收。

**Qwen4 MXFP8 预填充（2026-12-30）**　[同卡对照和全词表比较](../replays/evidence/graph-checkpoint/qwen4-fp4-local/mx-scaling/)保留完整八行分块的四通道缩放优化，解码和短分块沿用原实现。三档输入在独立跟踪中对应的宽投影内核总耗时分别降低约 2.9%、2.4%、2.6%。新旧版本比较的 14,402,560 个原始 FP32 分数完全相同，五档续写及 768 道题的逐题核对通过。客户端时延和解码吞吐未获稳定提升，仍未通过 Flare 验收。

**Qwen4 分块精度（2026-12-30）**　[两次独立进程回放](../replays/evidence/graph-checkpoint/qwen4-fp4-local/grant-order/)覆盖 22 道共同漏答和 7 道重复探针题。分块上限为 127、32、7 时，首个输出与后续一步解码的完整词表分数均与整段重算逐字节一致，每轮比较 43,207,680 个 FP32 值。按存档分差推算，仅对最终分数做 BF16 舍入最多可纠正 1 道共同漏答。未改变推理精度，跨引擎精度验收仍未通过。

**Qwen4 主机预算（2026-12-30）**　[AxonMill 的可选缓存预留量与 MuxRT 实测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/expert-reserve/)将主机预算从 7,383 降至 6,911 MiB，两组采样峰值 RSS 分别下降约 419、436 MiB。显存峰值相同。128、512 token 首次响应均略快，短输入和解码结果有升有降。四次服务运行的 2,880 个 ID 和分数及五档续写均一致。768 题答案均未改变。保留默认预留量。

**Qwen4 主机缓存分段计时（2026-12-30）**　[三种缓冲区方案](../replays/evidence/graph-checkpoint/qwen4-fp4-local/packed-images/)逐步核对了首次加载和缓存恢复次数，2,160 个输出 ID 和分数均一致。512 token 的五次计时预填充共首次加载 397 个专家，恢复 2,938 次。转移缓冲区所有权减少了缓存写入耗时，但两种试验方案在三档输入下的首次响应中位数均上升，继续使用原实现。

**Qwen4 路由与共享专家调度（2026-12-30）**　[交替服务对照和 GPU 活动间隔](../replays/evidence/graph-checkpoint/qwen4-fp4-local/route-overlap/)显示，提前提交共享分支使 512 token 预填充中路由回传后的空档从 0.547 毫秒缩短至 0.161 毫秒，但同档两组服务对照的首次响应和解码均未改善。保留原调度。专家上传前的空档更大，需单独区分主机缓存恢复和首次读取。

**Qwen4 贪心输出（2026-12-30）**　[同卡服务记录与 GPU 回传量](../replays/evidence/graph-checkpoint/qwen4-fp4-local/compact-greedy/)显示，144 个输出中 1 个需要完整回传，输出回传字节数合计下降 98.89%。四个独立进程对照共 2,880 个 ID 与分数一致，五档续写通过。768 题逐题输出不变，开发集答对 245 题，留出集答对 248 题。端到端速度没有稳定提升，仍未达到 Flare 验收条件。

**W4A16 预填充调度（2026-12-30）**　[按路由密度分批](../replays/evidence/graph-checkpoint/qwen4-fp4-local/routed-batches/density/)复用现有工作区，512 token 首次响应中位数在两组同机对照中分别下降 1.3% 和 16.4%。短输入及解码未见稳定收益。768 题输出与改动前完全一致，五档续写的 ID 和分数通过。Flare 本地制品两轮都答对、MuxRT 都漏答的 22 题中，正确答案 19 次排第二、3 次排第三，均无首位并列。精度和同条件性能验收仍未通过。

**Qwen4 双轮逐题核对（2026-12-30）**　[两次完整的 768 题记录](../replays/evidence/graph-checkpoint/qwen4-fp4-local/reference-repeat/)中，Flare 0.8.0 本地 W4A16 制品关闭投机后分别答对 496、491 题，57 题输出变化，31 题对错变化。MuxRT 同激活方案留存结果答对 493 题，分别漏掉 34、30 题，其中 22 题两轮均漏。输入校准值覆盖和逐题精度未通过，仍需同条件测速。

**BF16 激活的专家分组（2026-12-30）**　[原始权重与两种运行顺序](../replays/evidence/graph-checkpoint/qwen4-fp4-local/routed-batches/)中，512 Token 首 Token 延迟分别降低 21.7% 和 17.7%。新旧 W4A16 版本 768 题的响应文件逐字节一致。与 A4 相比两组总分相同，但各有 35 题仅一方答对。对照本地 Flare 已知差异，仍至少漏掉 15 题，未通过验收。

**本机独立导出（2026-12-30）**　[Flare 开发版复测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/local-greedy/)已跑通 2,048 Token 上下文、关闭投机与前缀复用的 top-k 1 推理。30,720 个专家矩阵的 FP4 编码和块尺度与原分片一致。两个固定输入各重复 12 次均出现不同答案。开发集和留出集分别有 16、17 题仅该版本答对。两端预填充激活设置不同，尚无可用于发布的同条件结论。

**原始候选排名（2026-12-29）**　[两端前五名对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/raw-rankings/)显示，Flare 原始最高分答对而 MuxRT 漏掉的 37 题中，正确答案在 MuxRT 排第二、第三、第五及前五以外的分别为 24、7、1、5 题，均无首位并列。与旧版 BF16 缓存和 W4A16 激活记录交叉核对，两种方案共同漏掉 18 题。签名部署仍不支持同条件对照。

**按首次路由固定专家（2026-12-29）**　[同一执行程序的两套计划](../replays/evidence/graph-checkpoint/qwen4-fp4-local/first-route/)仅改变固定槽位分配顺序。512 Token 两轮首 Token 延迟由 2,738、2,338 毫秒降至 2,198、2,236 毫秒，解码分别达到 48.34、47.57 Token/s。复测 16 Token 首 Token 变慢，保持显式启用。 768 题与旧版逐题一致，仍漏掉 Flare 原始最高分答对的 37 题。长题集主存采样峰值为 6,267 MiB。

**输入读取与首层执行并行（2026-12-29）**　[两轮顺序互换对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/parallel-input/)覆盖 180 次请求，2,880 个生成位置的 ID 和分数一致。512 Token 首 Token 延迟分别下降 7.2% 和 17.1%，第二轮 128 Token 解码略慢。取消和五档续写通过，GPU 采样峰值均为 14,274 MiB。 复测 768 题逐题一致，仍漏掉 Flare 原始最高分答对的 37 题。独立追踪复测中 128 Token 设备预填充变慢。

**递归状态按批次执行（2026-12-29）**　[服务与设备追踪](../replays/evidence/graph-checkpoint/qwen4-fp4-local/recurrent-span/)显示 512 Token 档内核启动从 124,893 次降到 111,453 次，递归更新累计耗时从 111 毫秒降到 96 毫秒。90 次请求的 ID 与分数保持一致，五档续写通过。单次同机对照首 Token 中位数由 2,525 降到 2,437 毫秒，尚未达到发布要求。 同一安装产物在开发集和留出集各 384 题上与旧版逐题一致，仍漏掉 Flare 原始最高分答对的 37 题。

**专家权重异步上传（2026-12-29）**　[两次对照与预填充单独试验](../replays/evidence/graph-checkpoint/qwen4-fp4-local/upload-ring/)共 225 次请求，3,600 个生成位置的 ID 和分数与原版一致。全程异步上传将 512 Token 首 Token 延迟分别缩短 4.6% 和 6.4%，解码速度变化方向相反。保留实验入口，默认策略不变。

**原生 MXFP8 实验（2026-12-29）**　[隔离构建、测速与逐题结果](../replays/evidence/graph-checkpoint/qwen4-fp4-local/mx-tile/)显示 512 Token 首 Token 中位数为 2,130 毫秒，解码 48.30 Token/s。开发集与留出集合计由 493 降至 485 题正确，漏掉 Flare 采样前最高分答对的题目由 37 增至 44。精度不满足要求，未启用。AxonMill 139fe39 的分片校验重现了相同的执行计划。

**完整批次回归与构建复核（2026-12-29）**　[同一安装产物的测速与两组题集](../replays/evidence/graph-checkpoint/qwen4-fp4-local/full-dispatch/#follow-up-quality-and-timing-runs)复现开发集 246/384、留出集 247/384，仍漏掉 Flare 原始最高分答对的 37 题。清除编译器临时文件符号后，两次独立构建逐字节一致。该构建的 512 Token 首 Token 中位数为 2,907 毫秒，解码为 35.22 Token/s。相同输出下测速仍有波动，未通过发布验收。

**完整批次投影合并（2026-12-29）**　[双版本服务及设备追踪](../replays/evidence/graph-checkpoint/qwen4-fp4-local/full-dispatch/)覆盖 90 次请求，生成 ID 和分数与旧版一致。512 Token 首 Token 中位数由 2,709 降至 2,480 毫秒，解码由 46.93 降至 45.04 Token/s。设备追踪少了 12,736 次内核启动，含空闲的总跨度增加。尚未通过同条件性能与逐题验收。

**查表与时序卷积分块（2026-12-29）**　[三组服务复测及追踪](../replays/evidence/graph-checkpoint/qwen4-fp4-local/lookup-tiles/)中，512 Token 预填充的主机到设备复制由 1,462 次降到 566 次，内核启动由 155,549 次降到 137,629 次。两次新版首 Token 中位数为 2.75 和 2.74 秒，本次旧版为 3.35 秒，历史旧版为 2.70 秒。135 次请求的生成 ID 和分数均与历史版本一致。768 题与上一版逐题一致，仍漏掉 Flare 原始最高分答对的 37 题。尚未通过同条件验收。

**三模型同卡复测（2026-12-29）**　[两组常驻及两组限额记录](../replays/evidence/graph-checkpoint/qwen4-fp4-local/shared-residency/)覆盖 Qwen4 FP4 与两个 BF16 模型。两组常驻测试的 480 个生成位置与单跑的 ID 和分数完全一致。13,000 MiB 限额下，固定驻留明确拒绝超额请求，开启空闲回收后五个请求全部完成。Qwen4 切换加载耗时 20.42 秒。此项仅验证状态隔离及容量管理。

**共享投影与专家分组（2026-12-29）**　[实测及复核脚本](../replays/evidence/graph-checkpoint/qwen4-fp4-local/projection-groups/)覆盖 270 次请求。所有 4,320 个生成位置的 ID 和分数与并行注意力版本一致。512 行计划的长输入首 Token 延迟为 2.70 秒，解码为 46.93 Token/s。该计划的两组 384 题回归结果与旧版一致。尚未通过 Flare 同条件验收。

**设备侧专家筛选（2026-12-29）**　[最终工作进程的服务和精度复测](../replays/evidence/graph-checkpoint/qwen4-fp4-local/device-routing/)覆盖 45 个测速请求、768 道题和五档带分数续写。512 Token 首 Token 延迟中位数为 4.29 秒，解码 42.34 Token/s。开发集和留出集答案与原 A4 实现逐题相同。仍漏掉 Flare 采样前最高分选项答对的 37 道题，同条件验收未通过。

**Qwen4 专家驻留复测（2026-12-29）**　[AxonMill 低主机内存计划](../replays/evidence/graph-checkpoint/qwen4-fp4-local/compact-residency/)与上一版共用同一工作进程二进制。768 道题答案与原 MuxRT A4 记录逐项一致，开发集 246/384，留出集 247/384。与 Flare 返回的采样前最高分选项对照，仍漏掉其答对的 18 和 19 题。该项为诊断。512 Token 档首 Token 延迟 4.53 秒，解码 40.81 Token/s。

**Qwen4 FP4-Local（2026-12-29）**　[向量化与有界预读](../replays/evidence/graph-checkpoint/qwen4-fp4-local/vector-projections/)完成单机五轮服务复测。与原版 MuxRT 的 45 次请求对照，720 个输出 ID 及对应分数一致。512 Token 首 Token 延迟中位数 6.20 秒，解码 32.42 Token/s。已核验 [Flare 签名及实际运行配置](../replays/evidence/graph-checkpoint/qwen4-fp4-local/flare-local/)，现有核心无法关闭投机并使用贪心采样，同条件性能和逐题精度仍未验收。

**Qwen4 文本权重核验（2026-12-27）**　[原始检查点与 Flare 部署内容对照](../replays/evidence/graph-checkpoint/qwen4-fp4-local/#text-checkpoint-coverage)覆盖 124,352 个文本主模型张量，共 33,421,621,788 字节。FP4 编码逐码匹配，压缩块缩放、全局缩放和输入缩放按部署格式核对。未计入视觉和草稿分支。仍需核对实际图绑定、激活精度、状态和生成结果。

**Flare 部署核验（2026-12-27）**　[23 文件清单与发布者签名](../replays/evidence/graph-checkpoint/qwen4-fp4-local/#signed-flare-deployment)通过。查找表全部权重、缩放与哈希参数一致。部署未声明源检查点修订号。文本张量另按上方记录核验。

**Qwen4 离线计划（2026-12-27）**　[AxonMill 计划接入](../replays/evidence/graph-checkpoint/qwen4-fp4-local/#optional-offline-execution-plan)将分块改为 24，专家槽位改为 5,186。工作进程显存采样最大值为 11,714 MiB，三次回答与默认配置一致。

**Qwen4 本机对话（2026-12-27）**　[独立安装的可选插件](../replays/evidence/graph-checkpoint/qwen4-fp4-local/#optional-chat-plugin)通过原生宿主连续生成中英文回答。适用单会话、短上下文、关闭思考的文本输入。双端逐题准确率和三档速度仍待验收。

**Qwen4 原生生成（2026-12-27）**　[40 层 CUDA 独立回放](../replays/evidence/graph-checkpoint/qwen4-fp4-local/#standalone-cuda-generation)中，12 个生成位置的全部词表分数与完整前缀重算逐值一致。尚未验证安装版服务、Flare 精度或速度对照。

**Qwen4 专家执行（2026-12-27）**　[CUDA 路由、共享专家和有界缓存](../replays/evidence/graph-checkpoint/qwen4-fp4-local/#bounded-cuda-expert-execution)覆盖第 0、19、39 层的独立输入。分组后 8 行的专家加载从 64 次减至 22 次，输出逐值一致。尚无整机速度对照。

**Qwen4 查表（2026-12-27）**　[512 Token 分块与增量测试](../replays/evidence/graph-checkpoint/qwen4-fp4-local/#sparse-lookup-replay)覆盖 128 片原始查找表，8,192 个行号与独立计算一致。尚未覆盖完整前向。

**Qwen4 原始张量访问（2026-12-27）**　[离线布局与原生读取](../replays/evidence/graph-checkpoint/qwen4-fp4-local/#original-tensor-access)核对 127,184 个描述符，抽查 7,944 字节和错误缩放绑定。整机生成与性能仍未验收。

**Qwen4 FP4-Local（2026-12-27）**　[原始检查点与双端状态](../replays/evidence/graph-checkpoint/qwen4-fp4-local/)已记录。九分片摘要一致，Flare 部署身份待验证，尚无速度或精度结论。

**主机前缀缓存（2026-12-27）**　[两种模型、两级缓存](../replays/evidence/graph-checkpoint/kv-host/)共 204 条策略对照请求和 100 条压力测试请求通过输出检查。每个模型实测 42 条请求，4B 总耗时下降 18.6%，0.6B 增加 0.7%。仅显式启用。

**前缀淘汰（2026-12-26）**　[两种策略、两个模型](../replays/evidence/graph-checkpoint/kv-policy/)共 204 条请求通过生成结果对照。重复访问阶段两种模型的命中均从 3 次增至 9 次，工作集切换阶段均出现回退。保留 LRU 默认值。

**整页 KV 复用（2026-12-26）**　[Qwen3 双模型实测](../replays/evidence/graph-checkpoint/kv-prefix/)覆盖全窗口 BF16，512 个输入 Token 中复用 384 个。0.6B 和 4B 预填充耗时中位数分别由 12.14、79.45 ms 降到 4.62、26.94 ms，未命中时增加到 12.93、85.42 ms。并发共享、作用域隔离、改动前缀和页池耗尽后回收通过。合成样本上的输出一致，未做逐题验收。

**混合调度（2026-12-26）**　[双请求对照](../replays/evidence/graph-checkpoint/mixed-turns/)使用 Qwen3-0.6B、4B BF16。相比分阶段执行，开启混合执行及成本比较后整组完成时间中位数分别下降 6.2% 和 10.4%。已有混合执行单独开启取得相近结果。本轮未证明成本比较本身带来额外提速，默认关闭。

**受限预填充分组（2026-12-26）**　[四请求实机对照](../replays/evidence/graph-checkpoint/packed-openings/)覆盖 Qwen3-0.6B BF16。整组提交时，256 行预算下 72 个混合长度组均从三批降至两批，完成耗时中位数降低 2.5%–13.4%，第二条请求等待 P95 上升。原生 2048 行预算仍更快。保持默认连续顺序。

**多计划跨进程校准（2026-12-26）**　0.8B 两个 BF16 布局各校准三种输入长度。每个布局写入 7 个耗时分组。修复前单请求进程退出会让该计划只剩解码分组。修复后依次启动三个进程，每个进程只运行一条不同长度的请求，两个布局始终各保留 7 组。36 条校准与 3 条重启请求按输入对齐后生成 ID 一致。

**多计划选择（2026-12-26）**　[两轮实机对照](../replays/evidence/graph-checkpoint/service-routing/)覆盖 0.8B 和 2B 的两种 BF16 布局。12 组中 8 组的首步与完整耗时排序相反，48 次自动选择均命中完整工作耗时中位数更低的计划。各组内生成 ID 一致。验证使用指定计划校准，未测并发或外部引擎差距。

**跨进程耗时预测（2026-12-26）**　[重启实测](../replays/evidence/graph-checkpoint/timing-priors/)覆盖 Qwen3.5 0.8B、2B、4B。三个模型的 12 个首次预测均匹配上个进程的近期中位数，开启、恢复与关闭缓存时 360 个输出位置的 ID 一致。未验证多并发收益，默认关闭。

**首次调度耗时预测（2026-12-26）**　[三模型实机复算](../replays/evidence/graph-checkpoint/opening-costs/)结合输入长度分组与近期中位数，六份服务记录的预填充平均绝对预测误差从共用指数平滑的 5.07–30.54 ms 降至 0.27–4.04 ms。360 个生成 ID 一致。预热后的首次偏慢仍会影响早期估计。本轮未测多并发吞吐或逐题精度。

**设备预填充与显存（2026-12-24）**　[三个规格双入口实测](../replays/evidence/graph-checkpoint/hyperflare-bf16/device-73bcd188/)使用 73bcd188 安装包。512 token 的设备预填充中位数分别约为 15.03、35.26 和 81.93–82.00 ms。每 10 ms 采样的工作进程显存最高分别为 1520、5552 和 13170 MiB。与历史服务轮次的 360 次首 token 比较均一致。未重测对照引擎，采样可能漏掉瞬时峰值。

**4B 安装包复测（2026-12-24）**　[同卡 Hyperflare 对照](../replays/evidence/graph-checkpoint/hyperflare-bf16/admission-4b-73bcd188/)使用 MuxRT 73bcd188 和 AxonMill de6a135。开发集与留出集合计通过 48/48 项延迟检查。留出集 512 token 输入首 token 快 1.17–2.52 ms，解码快 13.5–13.8%。开发集对照 Hyperflare 漏 11095，对照原始 BF16 漏 2479 和 11059。留出集对照原始 BF16 漏 531。逐题验收仍未通过。

**候选安装包联验（2026-12-24）**　[本地安装记录](../replays/evidence/graph-checkpoint/hyperflare-bf16/installed-73bcd188/)使用 MuxRT 73bcd188 和 AxonMill de6a135。0.8B、2B、4B 共 7 个导入目录通过 35 组带分数续写测试。0.8B 与 2B 同卡完成 300 轮取消、隔离和续写检查。2B 单目录与双入口的执行配置及三个文件摘要一致。此轮未重测 Hyperflare，逐题精度仍未通过。

**预填充图缓存替换（2026-12-24）**　[同机四进程对比](../replays/evidence/graph-checkpoint/hyperflare-bf16/replay-admission/)在 Qwen3.5-4B 留出题正反序回答后，512 token 输入的首 token 中位数分别从 84.67、84.74 ms 降到 83.18、82.69 ms。短输入和解码有升有降。四次均复现此前的 960 个计时位置和 384 道题双向输出及对数概率。未重测 Hyperflare，原有漏题仍在。

**4B 同卡复测（2026-12-24）**　[Hyperflare 对照](../replays/evidence/graph-checkpoint/hyperflare-bf16/activation-window-4b-4b41dad9/)使用 a61f45d6 主程序与 4b41dad9 CUDA 工作进程。开发集通过 24/24 项延迟检查，留出集通过 23/24 项。512 token 留出测试解码快 13.8–14.1%，ONNX 第二轮首 token 慢 0.17 ms。对照原始 BF16 和 Hyperflare，开发集仍漏 3 题，留出集漏 1 题。

**预填充激活缓存（2026-12-24）**　[同进程交替复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/activation-window/)在 RTX 5060 Ti 上将超出 L2 的预填充图缓存优先区移至混合层与前馈层共用的临时区。4B 输入 512 个 token 时，设备配对中位数节省 0.407 ms，客户端首 token 配对中位数节省 0.442 ms，112 对中 109 对更快。普通构建的 2B、4B 共 960 个生成位置和 1,536 道题的 ID 与对数概率均复现历史记录。未重测 Hyperflare，原有精度问题仍在。

**末层排名复核（2026-12-24）**　[双题集逐题复算](../replays/evidence/graph-checkpoint/hyperflare-bf16/paired-ranks/)覆盖 2B、4B 各 768 题。首 token 与对数概率均复现原图导入记录。使用相同 BF16 隐藏状态和权重，对前 16 个候选用 FP64 重新累加，与仅在并列时重排的选择完全一致。找回 9 道必保漏题中的 6 道，同时丢掉原先答对的 13 道题。剩余 3 道均为非对齐短窗口。两项方案均未采用，未复测服务时延。

**末层标量尾行（2026-12-24）**　[SM120 交错复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/final-scalar-row/)中，对需要标量前馈计算的不完整末尾分组只保留最后一行输出。0.8B 和 4B 各 304 对受影响请求中分别有 286 和 304 对设备耗时下降。完整 512 行路径未变，两档实测略慢。ONNX 两组题共 1,536 个首 token 和分数与原 Torch Export 记录相同，32 个双会话分块请求通过，原有漏题仍在。

**双题集原始模型对照（2026-12-24）**　[AxonMill 逐题复算](https://github.com/WarpFoundry/AxonMill/tree/c556014/evidence/alternating-panels)补测了 2B、4B 原始 BF16 模型的开发题，各自两次独立进程的结果完全一致。沿用 5ea78f6a 的图导入与 Hyperflare 记录，按原始模型、对照引擎和控制组答对的题号合并去重。2B 开发题全部保留，独立题漏掉 243、787、8617、10816、11074。4B 开发题漏掉 2479、11059、11095，独立题漏掉 531。

**对照端预填充分块（2026-12-24）**　[0.8B 双题集复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/prefill-catalog/)中，Hyperflare 最大分块为 1,024 时两组题各有一处分数波动，固定为 256 时四次启动均可复现。MuxRT 答对 109 和 112 题，两种配置下分别通过 48 项实时延迟检查及 48 项原基线存档对照。256 配置在长输入上较慢，公开测速仍沿用 512 基线。

**首窗口分段（2026-12-24）**　[同进程交替回放](../replays/evidence/graph-checkpoint/hyperflare-bf16/causal-first-window/)在 RTX 5060 Ti 上比较首个 512 行窗口。0.8B、2B、4B 的首 token 配对时差中位数依次为 −0.047、−0.045、−0.217 ms。直接加载和两种图导入共 5,760 个生成位置的 ID 和对数概率与各自历史记录一致。另通过 525 条分块和 48 条双会话检查。本轮没有重新运行 Hyperflare 或准确率题集，发布验收仍未通过。

**三档双题集复测（2026-12-24）**　[同卡 Hyperflare 对照](../replays/evidence/graph-checkpoint/hyperflare-bf16/fresh-panels-5ea78f6a/)补齐 2B、4B 的实时基线。0.8B、2B、4B 独立题集分别答对 112、144、201 题，Hyperflare 为 107、141、200 题。两套题共通过 143/144 项时延检查。4B 有一轮 512 token 首 token 慢 0.19 ms。2B 独立题漏 11074，4B 开发题漏 11095。对照端有分数波动，2B 开发题 4832 的答案随顺序变化。未通过发布验收。

**双题集联合验收（2026-12-24）**　[0.8B 标准安装包](../replays/evidence/graph-checkpoint/hyperflare-bf16/dual-panel-5ea78f6a/)两份题集各 384 题，分别答对 109 和 112 题，保留原始模型和对照端的正确答案，48 项时延检查通过。直接加载与两个导入入口一致。Hyperflare 在 4896、4743 的正逆序分数不同，验收失败。

**独立题集（2026-12-24）**　[另测 384 题](../replays/evidence/graph-checkpoint/hyperflare-bf16/holdout-5ea78f6a/)，事先排除 2,944 个历史题号。0.8B 双入口 112 题，对照 107 题，24 项时延通过，对照分数仍有波动。2B 双入口 144 题，原始模型 148 题，丢 5 题。4B 双入口与原始模型均为 201 题，丢 1 题。该轮未采集后两档的 Hyperflare 记录，未通过发布验收。

**整包复测（2026-12-24）**　[5ea78f6a 安装包](../replays/evidence/graph-checkpoint/hyperflare-bf16/installed-5ea78f6a/)在 0.8B 基础显存配置下通过 24 项时延检查、93 份历史记录复核及 300 轮双模型测试，显存采样 1,520 MiB，对照 1,658 MiB。Hyperflare 在 4896 上的对数概率仍有波动。未发布。

**投影方向复核（2026-12-24）**　[分开输入、输出投影的 16 组测试](../replays/evidence/graph-checkpoint/hyperflare-bf16/projection-directions/)中，2B 仅原有全矩阵方案保留 134 道必保题。4B 仍全部漏 11095。8 组未拆分对照的 token 和分数与独立构建逐字节一致。未增加正式执行选项。

**同卡分进程与逐请求交替（2026-12-24）**　[0.8B 双协议复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/process-alternation/)均通过全部 24 项时延检查，MuxRT 逐题输出与分数一致。关闭调度成本缓存、分进程独占 GPU 时 Hyperflare 仍有 2 题分数波动。4B 尚未用此流程实测。

**0.8B 双向复核（2026-12-24）**　[同卡交替实测](../replays/evidence/graph-checkpoint/hyperflare-bf16/paired-reverse/)中，两个图入口均通过 12 项时延检查，正逆序均保留全部 109 道必保题。计入 89 份历史记录。Hyperflare 在 4896 上的对数概率变化，未通过复现验收。

**双入口复核（2026-12-24）**　[按图舍入与矩阵计算组合](../replays/evidence/graph-checkpoint/hyperflare-bf16/rounding-pairs/)中，2B 两个入口均答对 136/384 题，保留全部 134 道必保题，24 项时延对照均通过。Hyperflare 存档的对数概率存在波动。4B 的 16 种方案均有漏题，未通过验收。

**按图舍入（2026-12-24）**　[导出与运行时对照](../replays/evidence/graph-checkpoint/hyperflare-bf16/graph-rounding/)中，旋转因子的 9,437,184 个 BF16 元素均与导出图相同。4B 保留原有正确题，答对数从 189 增至 190，两个图入口均通过 12 项存档时延对照，但仍漏 11095。2B 从 136 降至 130，未启用为默认方案。

**分阶段组合与最终舍入（2026-12-24）**　[16 种固定计算顺序复核](../replays/evidence/graph-checkpoint/hyperflare-bf16/stage-retention/)中，2B 和 4B 新增的十种组合均未保留全部必保题。4B 全部 16 种方案均漏 11095。重新计算前 16 个候选的 FP64 点积能找回两种规模各自的漏题，但另丢 6 题和 2 题，包含 3 题和 1 题历史对照正确题。未改选词规则。

**分阶段预填充（2026-12-24）**　[两种规模的八轮测试](../replays/evidence/graph-checkpoint/hyperflare-bf16/stage-tails/)中，2B 仅对前馈投影使用矩阵尾行，4B 仅对注意力和递归投影使用矩阵尾行。两种图入口共 3,312 条响应均复现实验程序，48 项时延比较均不慢于存档对照。分别答对 136、189 题，原有正确题全部保留，各漏 1 道历史对照正确题。未重测 Hyperflare，默认配置不变。

**独立对照的检查点预算（2026-12-24）**　[7 次独立启动](../replays/evidence/graph-checkpoint/hyperflare-bf16/checkpoint-budget/)中，Hyperflare 关闭可选检查点额外开销的 5 次测试里有 2 次出现分数变化。0.8B 两轮直接加载与两种图入口的 MuxRT 输出和分数一致，保留 87 份历史记录要求的全部 109 题，48 项时延达标。双入口联合验收仍失败。

**按块指定预填充方案（2026-12-24）**　[同一个工作进程二进制的十轮回放](../replays/evidence/graph-checkpoint/hyperflare-bf16/block-policies/)共 8,280 条响应，2B 和 4B 的标量及矩阵方案均复现各自历史输出。两种图入口下的递归块矩阵方案结果一致。2B 最高 133 题，4B 最高 189 题，分别仍漏 2 道历史正确题。未重跑独立对照。

**合并尾行投影（2026-12-24）**　[4B 交叉测试](../replays/evidence/graph-checkpoint/hyperflare-bf16/whole-prefill/)中，合并后的可选矩阵方案在 129 至 143 个 token 上比默认方案快 5.2% 至 46.2%，128 个 token 慢 1.5%。2B、4B 各 828 条响应均复现之前的矩阵方案，历史漏题仍为 4 题和 2 题。

**矩阵尾行方案（2026-12-24）**　[可选构建与默认构建](../replays/evidence/graph-checkpoint/hyperflare-bf16/matrix-tails/)共完成 96 条双会话请求，各自与串行结果一致。可选构建复现了 2B 的 130 题、4B 的 189 题。两者在对齐长度上分别通过 12 项存档时延比较，但 4B 在 129 至 143 个 token 上均慢于默认构建，仍有历史漏题。

**首 token 复核（2026-12-24）**　[2B 和 4B 的候选排名](../replays/evidence/graph-checkpoint/hyperflare-bf16/rank-reference/)显示，历史漏掉的 7 道题中，4 道在最终 BF16 舍入前依然落后。统一预填充尾行的矩阵归约后，4B 从 185 提升到 189 题且未丢原有正确题，2B 从 131 降至 130 并丢掉原有 4 题。未切换默认执行方案。

**显存预算（2026-12-24）**　[三档模型的首个可选布局](../replays/evidence/graph-checkpoint/hyperflare-bf16/view-credit/)利用共享词表节省的空间。预算增加 1 MiB，实测峰值分别增加 96、160、192 MiB。360 条计时响应的 ID 和对数概率均与前版一致。4B 在此预算下的解码仍慢于存档对照。

**双会话分块（2026-12-24）**　[三个规模共 48 条并发请求](../replays/evidence/graph-checkpoint/hyperflare-bf16/two-sessions/)分别与串行基准比较，144 个位置的 token 和对数概率完全一致。每档有 866 次预填充步骤参与双会话调度，未测并发吞吐。

**共享词表显存（2026-12-24）**　[关闭可选层缓存的前后对比](../replays/evidence/graph-checkpoint/hyperflare-bf16/tied-allocation/)中，0.8B、2B、4B 的显存采样峰值分别下降 128、224、320 MiB，90 条响应逐字节一致。默认配置另测 2,484 条响应，token 和对数概率与前版一致。2B、4B 对比存档 Hyperflare 的时延检查均通过，仍分别漏掉 2、3 道对照正确题。

**尾行权重复用（2026-12-23）**　[三个规模的交叉复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/warp-tiles/)覆盖 128 至 143 个 token。输入 143 个 token 时，首 token 时延相对前版分别降低 24.1%、29.5%、30.3%。每个规模另测 828 条直接导入响应，生成 ID 和对数概率全部与前版一致。2B 和 4B 与存档对照分别通过 12 项时延检查，正确答案保留仍未通过。

**分块与后续解码（2026-12-23）**　[三个规模共 3,456 次请求](../replays/evidence/graph-checkpoint/hyperflare-bf16/window-decode/)使用 512、256、127 三种预填充上限。每次返回的三个 token 和对数概率均跨上限一致。首 token 也复现了历史错题，本项仅验证内部一致性。

**2B 双图交替复核（2026-12-23）**　[两种驻留配置](../replays/evidence/graph-checkpoint/hyperflare-bf16/paired-2b/)各通过 24 项时延检查。默认设置采样显存 5,776 MiB，基础模式 3,792 MiB，对照端 3,814 MiB。两种设置均漏掉对照答对的 7324、7152，历史对照另有 11012。基础模式测试中第 4896 题的 Hyperflare 对数概率不同。两种配置均未通过发布验收。

**安装包复核（2026-12-23）**　[0efcfcf2 安装包](../replays/evidence/graph-checkpoint/hyperflare-bf16/installed-0efcfcf2/)在单卡 RTX 5060 Ti 上通过 0.8B 双图交替测试的 24 项时延检查、显存采样和 85 份历史对照的正确答案保留检查。第 4832 题的两次独立 Hyperflare 进程分数不同，严格复现未通过。与 2B 双模型共驻的 300 轮测试通过。[同一工作进程二进制的 2B 和 4B 分时测试](../replays/evidence/graph-checkpoint/hyperflare-bf16/staged-residual/)各通过 12 项时延检查，合并新旧基线后仍分别漏答 3 题和 4 题。分时测试不能替代双图交替验收，尚未达标。

**预填充尾行分组**　[d27ac834 逐长度实测](../replays/evidence/graph-checkpoint/hyperflare-bf16/partial-prefill/)在 RTX 5060 Ti 上比较三种规模的原版、未采用方案和分组方案。输入 143 token 时 4B 首 token 从 254.20–254.21 毫秒降至 104.29–104.39 毫秒。0.8B 部分短输入仍有波动。三种规模直接导入各 848 条响应与原记录逐字节一致。每个规模再用新安装包验证 175 条不同分块上限的请求和 16 条双会话请求，均与未拆分输出一致。该项为引擎内部回归，未重跑 Hyperflare 或双入口发布验收。

**预填充工作区缓存**　[三种规模复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/graph-workspace/)使用 d1987091 的默认多架构工作进程和 10066887 主程序。RTX 5060 Ti 上，仅当预填充图所需的临时空间超过 L2 容量时才向图内核提示缓存优先级。2B、4B 对照两轮历史记录，各通过 12 项时延检查。4B 输入 512 token 时首 token 为 84.82 和 85.03 毫秒。三个规模直接导入各 848 条响应均与原记录逐字节一致。2B、4B 仍丢失 2、4 道对照正确题。本轮没有重新进行双入口现场配对或显存测量，未通过发布验收。

**基础驻留模式**　[部署选项](first-chat.md#limit-memory-for-a-native-deployment)适用于同一部署中的全部模型。使用新编译的调试版主程序、cd0f87d9 工作进程和 RTX 5060 Ti 实测 Qwen3.5-0.8B 的 Torch Export 导入。上下文 1024、单会话下，自动模式选择 96 个投影视图，基础模式取消可选视图，GPU 驻留预算从 2623 降到 1903 MiB，设备池总容量不变。两种模式的 30 条原始响应均与[导入回放](../replays/evidence/graph-checkpoint/import-replay/)前 30 条逐字节一致，包括 480 个生成 ID 和对数概率。此处报告计划预算，进程显存采样和时延沿用单独的发布构建测试。

**按主题定位**　[双图服务](#双图服务验证) · [原生化](#全仓库原生化2026-12-22) · [分页容量](#分页解码的驻留容量与外部-moe-对照) · [并发预填充](#timed-cuda-prefill-during-decode) · [多模型](#three-native-checkpoints-on-one-nvidia-gpu) · [续写](#流式续写输入的生命周期)

**独立启动对照服务**　[0.2.0 候选安装包](../replays/evidence/graph-checkpoint/hyperflare-bf16/isolated-starts/)使用 10066887 构建。每个导入入口都使用独立启动的 Hyperflare 进程。预检通过，完整复测在第 4832 题观察到对照端分数波动，未通过联合验收。两轮时延共 48 项达标。完整复测保留 81 份历史记录要求的 109 个正确答案，冻结拓扑匹配 88 个位置，双模型完成 300 轮取消和重试。

**阅读顺序**　先查[支持矩阵](graph-runtime.md#supported-models)和[实测索引](../replays/README.md)。下方按时间保留各次验收结论，旧版本的通过或失败只适用于当时的构建。

**共享词表与在线复测**　[新版测量](../replays/evidence/graph-checkpoint/hyperflare-bf16/tied-rows/)中，0.8B 限制可选缓存后，两轮各通过 24 项时延检查，保留全部 109 道必保题，采样显存为 1648 MiB，对照为 1658 MiB。两轮均出现对照端分数漂移，联合验收均未通过。2B 和 4B 直接加载仍分别丢失 2 和 4 道对照正确题。

**三种规模的双入口回放**　[三路导入记录](../replays/evidence/graph-checkpoint/import-replay/)覆盖 Qwen3.5 的 0.8B、2B 和 4B。每个规模由 Torch Export、ONNX 和直接加载分别生成的 848 条响应逐字节一致。该结果沿用上次的工作进程，不更新 Hyperflare 验收。

**原生暂停续写**　[九个检查点和双模型服务](../replays/evidence/graph-checkpoint/native-resume/)使用 8c313524 重建的工作进程。45 组输入的 720 个生成 ID 均与连续生成一致，三个 Qwen3.5 检查点另核对了 240 个对数概率。2B 和 4B 同卡通过双向暂停、取消、错误追加、恢复和替换请求检查，另通过 300 轮取消重试。仅覆盖直接导入，不更新双图和 Hyperflare 结论。

**当前直接加载复测**　[按显存预算选择权重布局](../replays/evidence/graph-checkpoint/hyperflare-bf16/resident-views/)后，Qwen3.5-2B 与 4B 对照历史 Hyperflare 记录分别通过 12/12、10/12 项时延检查，仍分别漏掉对照答对的 2、4 题。两款同卡共驻通过 300 轮交替取消、请求 ID 复用及独立输出核对。本次没有重新验收双图或暂停续写。

**补充验证**　[2B 离线导出和解码分段测量](../replays/evidence/graph-checkpoint/hyperflare-bf16/stage-replay/) 复现直接加载的 384 道题和 480 个生成位置。4B 的设备流耗时已高于对照服务耗时，后续优先检查设备执行路径。

**原生权重补测**　[Qwen3.5-2B 与 4B](../replays/evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b/) 已在两个独立服务分时测量。MuxRT 分别漏掉对照答对的 2 和 4 题，时延分别通过 10/12 和 4/12 项。两款均未达标。仅 0.8B 完成双图正式验收。

**0.2.0 正式本地验收**　[联合验收记录](../replays/evidence/graph-checkpoint/hyperflare-bf16/fused-release/) 覆盖 MuxRT 0.2.0 和 AxonMill 0.1.0。RTX 5060 Ti 上，Qwen3.5-0.8B 的两个图入口通过 Hyperflare 同条件 24 项时延比较，保留全部 109 道必保题。该题集用于筛选方案。前三轮对照分数漂移，第四轮关闭对照端的持久化调度耗时缓存后通过。[支持表](graph-runtime.md#supported-models) 中八个检查点通过直接加载和生成，两款通过离线导出。此轮仅 0.8B 完成 Hyperflare 对照。

## 历史记录

**前期跨模型复测**　[八个 BF16 检查点](../replays/evidence/graph-checkpoint/decoder-matrix/) 使用同一候选构建，覆盖逐题对照、设备 prefill、首 token、decode、显存和双会话。六款原包模型的输出保持一致。新增 Llama 3.2 1B 和 3B 仅在候选构建验证。与独立 vLLM 参考端相比，七组存在正确题损失，正式 Hyperflare 验收仍未通过。

**上一版 0.2.0 本地验收**　[正式包验收](../replays/evidence/graph-checkpoint/hyperflare-bf16/local-0.2.0/) 通过 24 项时延、显存采样与生命周期检查，历史必保 109 题漏 3 道。[独立长度复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/independent-lengths/) 未找到可替代的合格执行计划。

**旧版支持表**　[六个具体检查点](graph-runtime.md#supported-models) 均在 a4195e06 默认多架构运行包加新版说明上通过本地 chat 冒烟测试。单卡 RTX 5060 Ti，CUDA 13，BF16 权重，按模型独立清空缓存，仅将包内 bin 放入 PATH。提问 What is the capital of France?，最多生成 16 个 token，六份输出均包含 Paris。冒烟测试仅确认加载和生成。对解压后的运行包提取发布说明，逐字核对支持表，空表和无表输入均被拒绝。

**分组递归头**　[Qwen3.5-4B 直接与双图导入复核](../replays/evidence/graph-checkpoint/grouped-recurrence/) 原始权重与双图校验后的制品在 480 处生成的 ID 和分数一致。4B 正逆序均答对 185/384，0.8B 的选择与分数无回退。4B 尚未对标 Hyperflare。

**默认多架构安装包**　[双入口与无 cuBLAS 回退复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/multiarch-service/) 默认包在 SM120 上通过 24 项时延比较。两入口均答对 108/384，对照 106/384，当轮漏 2 题，计入历史共漏 3 题。未发布。

**同题相邻调用**　[独立重启复核](../replays/evidence/graph-checkpoint/hyperflare-bf16/cross-order/) 两轮共 3072 次本地请求与 3072 次对照请求，本地分数稳定，对照分数仍有变化。58 份正式采集中每次都答对的 102 题已保留，另 7 题保留 4 题。仍不满足历史并集要求。

**冻结回放与逐题保留**　[跨环境复核](../replays/evidence/graph-checkpoint/hyperflare-bf16/portable-replay/) 离线端在 Torch 2.14 无 Transformers 环境复现 384 个源图选择，Torch 2.8 仍有 25 个选择不同。三个原生候选均丢旧正确题，未采用。

**SM120 对齐窗口**　[独立安装包双图验收](../replays/evidence/graph-checkpoint/hyperflare-bf16/aligned-service/) 常规构建明确指定 sm_120 并使用 cuBLAS。24 项服务时延均通过，512 首 ID 从 18.63–18.99 降至 16.25–16.51 毫秒。保留旧版 108 道正确题，仍漏历史并集 3 题。未发布。

**默认安装包验收**　[6138255f 双入口及直接导入](../replays/evidence/graph-checkpoint/hyperflare-bf16/default-service/) 通过 20/24 项时延比较，512 token 首词仍慢。两入口答对 108/384，保留全部源图正确题，漏当轮对照 2 题，计入历史共漏 3 题。未发布。

**普通构建的窗口计划**　[两种拓扑复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/window-plans/) 默认工作者的 1152 次题集切分不一致从 328 降至 0。原 105 道正确题全部保留，新增 3 道。冻结 88 个位置全部匹配，额外 352 个位置仍差 4 个，历史必保题仍漏 3 道。未发布。

**贪心选择复核**　[两种执行计划的前 16 名](../replays/evidence/graph-checkpoint/hyperflare-bf16/ranked/) 显示原方案漏掉的 3 题中有 2 题存在严格分差。改变并列规则无法通过。延后激活舍入的实验版漏 4 题，未采用。

**独立试验包**　[2bd78916 安装验收](../replays/evidence/graph-checkpoint/hyperflare-bf16/installed-trial/) 从压缩包完成冻结拓扑与双入口检查。24 项时延通过，52 份历史合并后漏 3 题，对照有 1 题分数变化。未发布。

**冻结图数值复现**　[两种离线环境及跨拓扑复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/source-contract/) 072a2345 试验工作者在冻结非周期图的 88 个位置全部匹配。AxonMill 52ea91b 用同一 PT2 在一套环境重现全部 384 个源图选择，在另一套检测到 24 个选择变化。新增输入清单核验。BF16 中间舍入实验虽少漏一题，但连续生成与冻结图均回退，不采用。

**按部署会话数预留状态**　[单会话对照及同包双容量复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/window-service/capacity/) 391fdeee 试验包的单会话显存采样为 1648 MiB，对照 1658 MiB。24 项时延通过，300 轮双模型生命周期通过。6e07aa3d 整包检查已纳入显存判定。50 份历史记录复核仍漏 3 题，两个入口的对照有 1 题分数变化。未发布。

**预填充分块复核**　[完整题集](../replays/evidence/graph-checkpoint/hyperflare-bf16/window-service/schedule/) 的 1,152 次原生请求通过进度和分数检查。对照正逆序中两题图容量顺序变化，分数也变化，选择一致。试验包加入全题切分检查。原逐题准入标准不变。

## 2026-12-23 安装包复测

[短片段整包复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/window-service/subtile/verdict.json)　e0449d9c 实验包服务时延 24 项通过，300 轮双模型、175 条切分和 16 条交错请求通过。原始分片和两种图入口的工作者及回复一致。对照三题分数变化，实验包漏历史必保题 3 道。AxonMill 离线筛选与安装包验收均未通过。

[短片段调度](../replays/evidence/graph-checkpoint/hyperflare-bf16/subtile/)　实验版 384 题的 8 行与 512 行上限输出逐项相同，双会话交错复测通过。18 层递归状态每槽增加约 3.45 MiB，未重测服务性能。完整窗口的 3 道历史漏题仍在。

[修复后实验包](../replays/evidence/graph-checkpoint/hyperflare-bf16/window-service/fixed/verdict.json)　bf980ef3 的 24 项服务时延通过，512 输入首 ID 最小优势 0.516 毫秒。双模型完成 300 轮，原始分片与两种图入口正逆序 1728 个位置一致。答对 108/384，对照 106/384，漏当轮 2 题和历史另 1 题，仍未发布。

[对照波动分组](../replays/evidence/graph-checkpoint/hyperflare-bf16/window-service/profile.json)　44 份对照记录中，实验包保留 102/102 道每次答对的题、4/7 道部分轮次答对的题。对照自身两组分别漏并集中的 4 和 3 题。仍按并集验收，未通过。

[预填充切分复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/window-rounding/)　实验版首层归一化按原窗口选归约方式。384 题在上限 512 和 16 之间的选择分歧由 21 降为 0，分数分歧由 312 降为 0。仍漏 3 道历史必保题。未重测整包时延。

[原始权重与两种图制品](../replays/evidence/graph-checkpoint/hyperflare-bf16/window-service/)　两套包各自的三个入口在正逆序 1728 个位置选择和分数相同。默认包 512 首响应四轮均慢，漏 5 道历史必保题。实验包通过 24 项时延，仍漏 3 题。两套包各完成 300 轮双模型测试，均未通过发布验收。

## Hyperflare 首版验收进度（2026-12-22）
**缩小预填充窗口时的数值一致性**　[实验版回放](../replays/evidence/graph-checkpoint/hyperflare-bf16/stable-windows/) 在 384 题正逆序和 175 次连续生成中，测试范围内的窗口切分不再改变 ID 或分数。总分仍为 108/384，历史漏题仍为 3 道。未发布。

**按暂存区分批计算注意力**　[实验包、双入口与额外前缀复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/attention-slices/) 原面板匹配 88/88，额外面板 348/352。两组相同历史下增量与重算分歧均为零。四轮服务时延单项通过，仍漏历史必保题 3 题，对照 2 题分数变化。未发布。

**非整块投影组**　[新安装包与额外前缀](../replays/evidence/graph-checkpoint/frozen-decoder/branches/) 默认版源图前缀匹配从 85/88 提高到 86/88，新增的 352 个位置两版都匹配 345 个。真实题集两种构建的选择各自未变，实验版仍漏必保题 3 道。

**跨窗口数值复核**　[冻结拓扑的五组请求](../replays/evidence/graph-checkpoint/frozen-decoder/windows/) 逐步解码和完整前缀重算的 35 组残差、5 组末行词表分数均相同。两种调度都保留了原有的三个分歧。

**归约与残差回放**　[原图与四种执行计划](../replays/evidence/graph-checkpoint/hyperflare-bf16/residual-cuts/) 源图归约设置改变 24 个选择，总分相同，各漏对方 2 题。原生四版均未保留全部 109 题，保持原精度设置。

**新拓扑接入**　[冻结引擎后的非周期混合图](../replays/evidence/graph-checkpoint/frozen-decoder/) 两入口、SDK 和服务的 88 个生成 ID 与分数一致。固定源图历史重算时 85 个 ID 匹配，3 个选择发生变化。未通过数值一致性检查。

**计算图顺序**　[独立投影和运行顺序](../replays/evidence/graph-checkpoint/hyperflare-bf16/order/) 两个前端分别重排 24 组独立投影，部署制品与原图一致。关闭乘加收缩未通过精度筛选。独立对照 1536 次请求中，4 题图顺序变化且分数变化。尚未达到发布标准。

**整包历史复核**　[36 份历史记录与实机复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/history/) 两个入口各两轮时延通过。实验版 108/384，当轮漏 2 题，历史漏 3 题。两次对照有 2 题分数不同，联合检查拒绝。独立 300 轮双模型测试通过。

**末层裁剪**　[原窗口与补齐诊断](../replays/evidence/graph-checkpoint/hyperflare-bf16/full-rows/) 按原始窗口选择注意力计算路径，保留尾行裁剪。两种构建的原图及两类末层与各自完整计算的选择和分数一致。实验版仍漏历史对照正确题 3 道。

**预填充调度**　[分块上限复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/grants/) 实验版在 127 上限下相对自身完整窗口的丢题从 2 降至 0，常规 512 上限仍为 108/384，对照逐题保留未通过。

**整段预填充回放**　[安装包与双槽检查](../replays/evidence/graph-checkpoint/hyperflare-bf16/prefill-replay/) 两版各完成 300 轮。与改动前相比，生成、答题与分数逐项相同。实验包 512 首响应领先 0.475–0.854 毫秒，但本轮漏对照 2 题，默认包漏 3 题且长输入仍慢。对照分数在两入口间变化，联合判定拒绝。

**跨进程复核**　[对照重启与图选择](../replays/evidence/graph-checkpoint/hyperflare-bf16/restart/) 测试版 108/384，答案与分数稳定。对照较装包轮改变 16 个选择，源模型及两批对照的正确题并集为 109，测试版漏 3 题。未通过。

**尾段调度**　[五种执行计划](../replays/evidence/graph-checkpoint/hyperflare-bf16/row-plans/) 均未通过逐题保留。合并投影和注意力调整产生 6 个单独调整时没有的选择变化，未采用。

**安装包验收**　[两套包的双图实测](../replays/evidence/graph-checkpoint/hyperflare-bf16/bundle-check/) 默认包 512 首 ID 慢 2.106–2.365 ms，漏对照 3 题。测试包四轮时延通过，仍漏对照 1 题。两版各 300 轮双模型测试通过，均不可发布。

**旋转位置编码回放**　[跨项目验证](../replays/evidence/graph-checkpoint/hyperflare-bf16/rotary/) 测试版 10 组旋转系数数值对齐，108/384，仍漏 1 题，自然前缀匹配降至 427/480，未通过。

**独立测试构建**　[构建与回放](../replays/evidence/graph-checkpoint/hyperflare-bf16/block-build/) 默认版与试验版均复现之前的生成及答题结果。测试版 300 轮双模型检查通过，仍漏对照 1 题，不进入发行包。

**归一化分层归约**　[词表核对与服务复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/score-reduction/) 两个入口各两轮时延通过，108/384，保留源模型全部正确题，仍漏对照 1 题，未启用。

**固定历史回放**　[四版比较](../replays/evidence/graph-checkpoint/hyperflare-bf16/prefix-replay/) 固定历史后均匹配 474/480 个位置。补齐投影尾行及改分组归约均增加丢题，未启用。

**分块布局实验**　[复测数据及补丁](../replays/evidence/graph-checkpoint/hyperflare-bf16/tile-records/) 两个图入口各两轮的六项时延均过线，512 首 ID 同轮快 0.52–0.86 ms。107/384，仍漏对照 2 题，未启用。

**隔离分块实验**　[完整数据及补丁](../replays/evidence/graph-checkpoint/hyperflare-bf16/chunk-policy/) 512 首 ID 同轮慢 0.67–1.11 ms。107/384，仍漏对照 2 题，未启用。

**前馈投影尾行处理**　[67539ef7](../replays/evidence/graph-checkpoint/hyperflare-bf16/paired-mlp/#保留尾行归约的扩展版) 两个图入口均保留原版答案。512 首 ID 同轮慢 2.04–2.22 ms，双方 105/384，仍漏对照 3 题。

**前馈投影合并**　[2627b9c8](../replays/evidence/graph-checkpoint/hyperflare-bf16/paired-mlp/) 两个图入口的设备预填充降至 18.07–18.14 ms，512 首 ID 仍慢 1.87–2.05 ms，逐题结果不变。

**纯文本开发包**　[5b8f5e48](../replays/evidence/graph-checkpoint/hyperflare-bf16/parallel/) 双图入口四轮通过五项延迟要求。512 首 ID 同轮慢 2.24–2.41 ms，双方各 105/384，仍漏对照 3 题。

**滑动窗口与控制矩阵合并**　[0b4bb9f3](../replays/evidence/graph-checkpoint/hyperflare-bf16/rolling/) 两组共八轮复测，512 首 ID 同轮仍慢 2.23–2.79 ms。五项中位数通过，仍漏 3 题。

**残差和归一化**　[48a91f56](../replays/evidence/graph-checkpoint/hyperflare-bf16/residual/) 四轮 512 首 ID 为 19.84–20.02 ms，对照 16.58–17.05 ms。其他五项中位数通过，仍漏 3 题。

**递归预填充布局**　[880208c8](../replays/evidence/graph-checkpoint/hyperflare-bf16/scan-layout/) 的四轮服务复测中，512 token 首 ID 降到 20.25–20.32 ms，对照 16.61–16.95 ms。三个长度解码均达到中位数要求，逐题仍漏 3 题。

**流式文本配对及分块读取**　[227bd889](../replays/evidence/graph-checkpoint/hyperflare-bf16/stream-text/) 的两种图入口四轮复测中，三个长度的解码及 16、128 token 首 ID 均达到中位数要求。512 token 首 ID、逐题保留和精确显存峰值尚未过关。

**单计划服务调度**　[0f274d94](../replays/evidence/graph-checkpoint/hyperflare-bf16/locality/) 的四轮复测中，16 和 128 token 的首 ID 和解码中位数均优于对照。512 token、逐题保留仍未过线。单核模式的部分 P99 间隔变长。

**短行归一化**　[f466b8e3 双入口复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/short-rows/)中，512 token 后 15 步降至 68.24–70.64 ms，对照为 62.70–62.82 ms。长输入首 ID、全部解码档位和逐题保留仍未通过。

**长输入注意力批处理**　[1b6ea51d 四轮复测](../replays/evidence/graph-checkpoint/hyperflare-bf16/batched/)中，512 token 首 ID 为 23.83–23.98 ms，对照为 16.82–17.65 ms。两个入口各 480 个生成位置不变。解码及逐题保留仍未通过。

**实际贪心复测**　[032c0bd1 探针及完整证据](../replays/evidence/graph-checkpoint/hyperflare-bf16/greedy/)确认旧对照把温度零调至 0.6。下方此前使用该配置的记录仅供历史诊断。改用固定 top_k 1 后，两入口均为 105 对 105，MuxRT 保留源模型正确题但漏掉对照 3 题。512 token 首 ID 和全部解码档位仍未达标。

**末层按需计算及对数概率对齐**　[bb75b0b8](../replays/evidence/graph-checkpoint/hyperflare-bf16/scored/) 两端均返回数值分数。512 token 首输出降至 25.93–26.39 ms，对照 16.65–17.04 ms。两次 MuxRT 的逐题分数及答案一致，对照有三题分数变化，其中一题答案改变。未通过联合验收。

**单行解码合并**　[300f3a09](../replays/evidence/graph-checkpoint/hyperflare-bf16/decode-groups/) 将 512 token 后 15 步降至 76.88–77.62 ms，对照 62.80–62.96 ms。固定安装路径后 300 轮同卡双模型通过。长输入首 ID、解码和逐题保留仍未通过。

**投影计划复测**　[2b4c35a9](../replays/evidence/graph-checkpoint/hyperflare-bf16/projection-plans/) 两条路径 16 和 128 token 首 ID 四轮均领先。512 token 首 ID 与全部解码仍落后，跨运行逐题检查丢失 17 题。

**双入口自适应预填充**　[cfe24e73 执行器](../replays/evidence/graph-checkpoint/hyperflare-bf16/prefill/)将 512 token 设备预填充从 28.77 降至 25.35 ms。两条图路径首 ID 为 26.77–27.42 ms，对照为 16.74–17.28 ms。原生逐题预测不变，外部对照在 4896 和 4900 题出现重复性问题。

**解码及显存复测**　[864fb9b1 执行器](../replays/evidence/graph-checkpoint/hyperflare-bf16/decoder/)的 512 token 后 15 步降到 79.21–79.49 ms。MuxRT 384 题预测保持不变，Hyperflare 的 4896 题在两次启动中正逆序不一致。两次不稳定结果均未通过验收。

**双图对照未通过**　[6e373a04 开发包与固定 BF16 对照](../replays/evidence/graph-checkpoint/hyperflare-bf16/graphs/)完成四轮回环测试。两条路径均仅 16 token 首 ID 达标，384 题中 MuxRT 答对 105 题，对照答对 100 题，漏掉对照答对的 16 题。重新构建后对照自身有 3 个预测变化。下方为历史记录。

**混合图双入口**　[原生执行和存储精度复核](../replays/evidence/graph-checkpoint/native-hybrid/blocks/)已跑通指定图格式的 Qwen3.5-0.8B。按宽度选择执行路径后，原生服务的 512 token 首 ID 降至 29.59 ms。此结果未计入双入口对照验收。

**同权重 BF16 实测未通过**　[逐条交替的两轮 HTTP 测试](../replays/evidence/graph-checkpoint/hyperflare-bf16/)中，六项速度指标仅短输入首 ID 领先。384 题中 MuxRT 105 题正确，精度修改后的 Hyperflare 对照 102 题正确，丢失对照答对的 18 题。以下为此前各阶段记录。

**开发包 b2ca6e63**　[预填充与续写复测](../replays/evidence/graph-checkpoint/native-hybrid/replay/)已完成。512 token 首 ID 为 46.73 ms，后 15 步为 86.78 ms。384 题逐题结果保持不变。双实例回环仅验证测试协议，未计入外部基线。

**服务复测**　[取消、资源与设备时间](../replays/evidence/graph-checkpoint/native-hybrid/service/)已记录。578d196d 完成 2,000 轮双模型交错取消，380c4c77 对计时功能和生命周期进行解包复核。混合检查点仍缺双图执行和同条件 Hyperflare 验收。

**0.1.0-dev 解包复测**　[两轮数据与图制品核验](../replays/evidence/graph-checkpoint/native-hybrid/decoder-dev/)显示，Qwen3.5-0.8B 原生路径 512 token 首 ID 从首轮 106.75 ms 降至 58.56 ms，后 15 步从 90.96 ms 降至 89.41 ms。384 题逐题结果相同。Qwen3-0.6B 两条图入口共 48 个 ID 一致。双模型请求隔离与逆序重放通过。下表保留优化前记录。


**同条件验收待测。** 已取得[原生整模型独立实测](../replays/evidence/graph-checkpoint/native-hybrid/)。按[同条件验收要求](requirements.md#hyperflare-基线验收)判定。下表取自[本机 Hyperflare 样本](../replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json)的中位数，单位为毫秒。对照使用 BF16 权重和 FP8 KV。纯 BF16 需要重新采集对照。MuxRT 采用 BF16 KV 和 JSONL 服务。以下仅列首轮诊断数据，正式对照仍需统一精度与服务边界。

| 输入 token | Hyperflare 首 ID | Hyperflare 后 15 步 | MuxRT 首 ID | MuxRT 后 15 步 |
|---:|---:|---:|---:|---:|
|16|9.6555|62.5974|9.8282|82.1238|
|128|9.8241|62.6561|26.9911|85.0028|
|512|16.4550|62.9744|106.7489|90.9637|

MuxRT 32f8318a 已从标准目录完成原生生成。两轮 480 个 ID 一致。混合模型 48 次全前缀重算、双会话与分块变化检查通过。384 题独立测试答对 105 题，待 Hyperflare 同题复测。Qwen3-0.6B 常规 Transformer 和 Qwen3.5-0.8B 在仅含原生程序的 PATH 下均可对话。仓库与本机构建目录的原生依赖检查通过。宿主与面板测试共 19 项通过，1 项音频测试跳过。

AxonMill 6083f2a 在 RTX 5060 Ti 上用上述 24 条非预热提示核对 Qwen3.5-0.8B 的原始前向、Torch 导出图和递归候选图。每种长度识别出 18 段分块递归。三条路径的首个预测全部一致。将对照生成的前 15 个 ID 用作共同历史，在后续 360 个位置中，导出图和候选图各有 5 处与原始前向不同。改写修正 3 处，新增 3 处。原始报告和复核步骤位于 AxonMill 的 evidence/blocked-scan 目录。

这是离线全前缀核对，随机提示没有标准答案。还需从 Torch 和 ONNX 分别完成整模型原生部署，验证增量续写，采集同精度服务耗时，并逐题核对带答案测试集。候选图暂不进入默认部署。

## 部分通道旋转位置编码（2026-12-22）

宿主 7cd45e27，AxonMill 1426b19，RTX 5060 Ti。以干净源码加本轮图执行器变更构建的 SM120 工作进程与实测二进制一致，SHA-256 为 666ac37e8ef74c1ad12e82536a9d611ee5ceb1a0c94628f6ba4e56f8e55b7952。复测见 AxonMill docs/prefix-plan.md 的 Partial split-half rotation 一节。

- 新图节点 partial_rotary 在每个头内只旋转前缀。width 指定头宽，表宽指定参与旋转的通道数。普通执行和批量执行都按表宽定位时间行，按头宽定位通道。原全宽节点和融合条件保留。
- 真实 Qwen3.5-0.8B 的 16 token CPU 导出图中，12 处查询和键的旋转结果与原图逐元素完全一致。头宽 256，旋转宽度 64。此项只验证离线提取。
- 独立合成解码图覆盖头宽和旋转宽度组合 8/4、8/6、8/8、256/64。Torch Export 和标准 ONNX 进入同一逻辑图。每组通过原生服务和驻留进程回放 4 个请求，预填充分块上限取 1、7、16。24 组逐位置 logits 最大绝对误差均为零，生成 ID 一致。交错续写、取消与替换通过。未测整模型时延。
- AxonMill 导出及规划相关测试 115 项通过。图构建测试 127 项中通过 124 项、跳过 3 项。MuxRT 原生工具链检查通过。

## 双入口递归图与 ONNX 往返（2026-12-22）

MuxRT a5a9a0a7 和 AxonMill b4f237c 在 RTX 5060 Ti 上验证。使用 AxonMill 的 docs/prefix-plan.md 中 Import a recurrent decoder from either graph format 一节复现。清洁源码构建的 SM120 工作进程与下方矩阵递归测试的 SHA-256 一致。

- 使用同一个合成解码器的 Torch Export、独立构造的标准 ONNX Scan 和 AxonMill 写出的外部权重 ONNX。安装后的离线工具导出的三份清单仅来源映射不同。逻辑图摘要 5d3906d684915ae0fa69963214058a0ba74be06b871a63bccf765716f105bee1，权重摘要 50359f35e696ca163cf2fac2858871658741550cf49e294c3602b62bd13649f6。
- 对同一组输入分别运行序列化的 Torch 程序与两个 ONNX 参考程序。每条路径再通过原生服务和驻留进程重放 4 组输入，预填充分块上限分别为 1、7、16。所有生成 ID 一致，逐位置 logits 最大绝对误差为零。两会话交错、取消、替代请求和续写通过。
- 错误更新、非零初值、错排形状、反向扫描和查询键互换均被拒绝。图构建测试 123 项中通过 120 项、跳过 3 项，导出及规划相关测试 111 项通过。MuxRT 原生工具链检查通过。
- 此验证限于显式正向扫描、相同头数和已准备的门控输入。真实检查点中的分块递归、整模型导入和 Hyperflare 同条件性能及质量验收仍未通过。

## 矩阵递归与混合历史（2026-12-22）

单卡 RTX 5060 Ti，宿主 6db80e35，基于同一提交加本轮原生执行器和图后端改动构建 SM120 工作进程，SHA-256 为 3b41a1f208ffa44ec5248d58c56d5d410aa3cf1bc88e4efccf51333a62dd41c0。按 AxonMill e79c16d 的 docs/prefix-plan.md 中 Matrix recurrence in the shared IR 一节复测。

- 合成解码图包含有限历史、完整注意力和 FP32 矩阵状态。两个值头共享一个查询和键头，分别测键宽 7、128。提示与生成长度为 3+33、1+16、3+33、82+16。服务及驻留进程执行完整重算、增量 1、7、16 行分块。对比独立参考，所有输出 ID 一致，逐位置 logits 最大绝对误差为零。
- 宽度 128 的 7 行分块最初因动态分配碎片失败。改成每个递归写入者两个独立固定槽后复测通过。两种宽度均通过五种续写拆分、错误追加、取消、双会话交错和替代请求。原生 recurrent_input 测试还覆盖写入失败后重试。profiles、incremental、buffers、paged_rows、tensors 五个原生回归均通过。
- AxonMill 规划相关 88 项通过，图构建 120 项中 117 项通过、3 项跳过。直接构造共享图，尚未验证 Torch Export 或 ONNX 自动提取该递归结构。未使用真实检查点做性能或准确率对照。

## 有限历史与完整 KV 共存（2026-12-22）

单卡 RTX 5060 Ti，宿主 93250467，CUDA 工作进程从该提交加本次 graph-cuda 改动构建，目标 SM120。工作进程 SHA-256 为 `adc4ce92899f2c09cdb5caca82aa4f1ccb79b8c518f0b9138eddc8ae9728afbb`。按 AxonMill 09698d2 的 `docs/prefix-plan.md` 中 Causal convolution history 一节复测。

- Torch Export 与 ONNX 独立导入同一个 4 行、5 通道因果滤波图，图和权重摘要一致。两种入口各经服务和驻留进程运行 6 组输入，包含第 17 行跨页及后续短请求。与整段参考相比最大绝对误差为零。将窗口伪造为 3 行均在原生检查时被拒绝。
- 另构建含独立滤波与全注意力分支的合成解码图，容量 193，滤波输入占 3 个环形页，完整 KV 不裁剪。提示长度 1、3、16、17、65、129、178，各生成 16 个 ID。完整重算及分页、环形两种增量执行（每批上限分别为 1、7、16 行）均验证全部位置的 logits 和生成 ID。两个执行入口与独立整段参考一致。
- 仅验证这些图的历史依赖和读写。尚未实现矩阵递归状态，未运行完整 Qwen3.5 或 Hyperflare 性能与质量验收。

## Hyperflare 主基线（2026-12-22，待测）

[验收口径](requirements.md#hyperflare-基线验收)已更新。现有[独立服务记录](../replays/evidence/graph-checkpoint/hyperflare-baseline/)缺少同精度、同服务边界的 MuxRT 原生对照和带标签的质量结果。旧 ABI 1 兼容包、其他模型及其他引擎的成绩均不计入本项。

## 原生配置检查（2026-12-22）

`.github/scripts/check-native.sh` 已通过工作树检查。临时仓库和模拟发行目录各拒绝了六个反例，覆盖 JSON 和 JSONL 中的解释器或脚本命令、扩展模块、构建包含文件、解释器版本文件和 Shell 启动器。历史报告和固定的嵌入输入保留原文。旧脚本命令仅记录历史执行环境，原生化前的文件可查提交 3365993b。当前操作见[原生部署说明](graph-runtime.md)。

## 离线选型与原生续写检查（2026-12-22）

MuxRT 6c19f761 与 AxonMill 73f61dd 在 RTX 5060 Ti 上使用 SmolLM2-135M-Instruct BF16。按[离线构建说明](graph-runtime.md#check-continuations-during-offline-plan-selection)设置三条独立提示，分别生成 8、4、1 个 ID。AxonMill a918998 的 `evidence/decoder-continuations` 保存实测记录和复算工具。两次导入都测了 17 个内置计划（含原计划），另测外部提案与原计划。全部匹配独立提示的输出。丢弃有并行 GPU 任务的试跑后重新测量内置计划。初筛胜出项在留出样本上首 ID 未达原计划速度，保留原计划。

AxonMill 在计时之外验证独立提示，MuxRT 只执行原生请求和续写。两个交付包均以隔离的 PATH 完成原生冷暖生成与逐 ID 回放。外部提案实验选中的原计划经 ONNX 与 Torch Export 恢复后，清单、权重和执行器与交付包逐字节一致。这些检查覆盖原计划的行为保持，不能代替外部引擎质量和性能验收。
## 原生解码器面板复测（2026-12-22）

[实测与复算](../replays/evidence/graph-checkpoint/native-panel/)使用 MuxRT ac932e43 的运行时和 AxonMill 2f73cd3 的默认制品。输入、配置、权重来源和分词器摘要与历史对照相同。RTX 5060 Ti 上的 Qwen3-0.6B 在 384 道题中答对 86 道，vLLM 与 SGLang 历史对照均为 87 道。两次完整采集的答案与生成序列稳定。长输入首 ID 和三档后续解码仍落后。未重跑外部引擎或测峰值显存，不计发布通过。

Rust 工作区 462 项和面板协议单测 2 项通过。复算工具能拒绝权重来源、题目摘要、跨轮输出、报告分数或样本数不一致的记录。

## 同卡双解码器路由（2026-12-22）

MuxRT d4c2bcef 和 e6c54104 在单张 RTX 5060 Ti 上验证。AxonMill 2f73cd3 从 SmolLM2-135M-Instruct 与 Qwen3-0.6B 分别生成 BF16 解码器，两份均从 ONNX 规划、用 Torch Export 交叉核验。复核清单、权重和 worker 的 SHA-256 后，使用更新报错后的独立宿主读取原包。运行时 PATH 只含该宿主和设备探测器所在目录。

按[双部署说明](graph-runtime.md#serve-two-decoder-bundles-on-one-gpu)执行 Rust 示例，交换两个目录后再执行一次。[记录](../replays/evidence/graph-checkpoint/dual-routes/results.json)按 left、right 排列，核对两次设备标识相同后将 GPU 标识统一记为 cuda:0。两个模型对同一提示各自分词。每种部署顺序分别取消一次左侧和右侧请求，延迟追加均被拒绝，四次续写及四次替代请求各 16 个 token 均与单独运行一致。最终两个实例绑定会话数都为零。未部署的 graph 名称返回明确错误。工作区 462 项通过。此项只验证路由与会话隔离，未测通用引擎性能或任务准确率。

## 原生工具链检查（2026-12-22）

运行 `.github/scripts/check-native.sh` 检查仓库，传入解包目录检查发行文件。版本 33e81469 将后者接入运行时和图构建工具两条打包流程。本机工作树通过检查，两个 decoder 归档合并解包后通过检查。临时反例覆盖无扩展名解释器脚本、字节码及带模拟解释器共享库依赖的 ELF，均被拒绝。工作树含尚未提交的部署路由测试，工作区 461 项、native-chat 17 项和 CLI 隔离 1 项通过。

## 图前端与原生执行的单向交付（2026-12-22）

MuxRT 34bdfd06 与 AxonMill 2f73cd3 在本机 RTX 5060 Ti 上联合验证。旧的 `muxrt import --graph` 转发路径、旧 checkpoint 图替换逻辑和仅供该路径使用的打包配置已删除。原生插件加载本地标准权重仍由 native-chat 提供。按[交付说明](graph-runtime.md)安装独立构建工具，AxonMill 的 axonmill-graph 在构建机读取两种图源，使用同版本原生 worker 完成检查。部署机只接收完整原生目录。

| 验收入口 | 结果 |
| --- | --- |
| MuxRT 工作区、聊天及原生命令边界 | 默认工作区 460 项通过。native-chat 17 项及 1 项 CLI 隔离检查通过。旧路径放置模拟导入器后，宿主拒绝图源命令，未执行模拟程序。 |
| AxonMill 的 builders.graph.check_runtime | 独立导出 PT2 和 ONNX。移除临时工具后，run 与 stream 的四次结果均逐项匹配全部 32 个 BF16 值。 |
| AxonMill 的 builders.graph.check_sdpa | 完整前向、前缀计划、增量生成、恢复及并发对照通过。两种来源的生成序列一致，分别生成 33 和 8 步，对照完整前缀的最大绝对 logit 误差均为 0.00390625。工作进程、清单和权重逐字节一致。 |
| 真实文本部署 | SmolLM2-135M-Instruct 以 ONNX 规划、Torch Export 复核。部署目录 bin 为 PATH 唯一入口，生成 12 个 token。直接安装和从归档临时安装两种流程产出的宿主、工作进程、权重、模型清单、前缀计划和示例输出逐字节一致。 |

工作区测试数量随默认功能调整，原生检查点测试在 native-chat 配置中运行。旧的预热夹具使用真实 CPU 域时会被并行 GPU 作业的主存预留影响，现使用独立测试域。双图一致性只覆盖本次输入，未验收外部引擎性能和质量。

## 全仓库原生化（2026-12-22）

当前发布入口见[运行指南](graph-runtime.md)。从干净索引检出并构建两个 decoder 归档，单独检查校验和、归档内容和动态链接。在测试、编译与打包期间，命令搜索路径最前的解释器拦截器没有被调用。Rust 工作区 469 项通过。原生聊天常规测试 16 项通过，额外运行依赖 ffmpeg 的 1 项也通过。

独立 AxonMill 的导入器验证运行 116 项，跳过 3 项。SmolLM2-135M-Instruct 的旧 Torch 导出由离线迁移工具转换，在样例输入上相等。用它与原 ONNX 配对构建。仅将部署目录的 bin 放入 PATH，宿主仍生成 12 个 token。此项未测引擎间性能。以下为各版本历史记录，旧命令仅对应当时提交。

## 可迁移的批宽测量预览包（2026-12-22）

使用仅含解码器的运行时、构建器和独立 AxonMill，按[构建说明](graph-runtime.md#build-a-runnable-decoder-directory)运行 `MUXRT_POLICY=round-robin` 及 `--measure-widths 4 4096 2 4`。本机 RTX 5060 Ti，SmolLM2-135M-Instruct，BF16 容量 640。ONNX 主入口完成[批宽测量](../replays/evidence/graph-checkpoint/width-bundle/width-report.json)，Torch Export 另行构建获选批宽 4 的部署并核对。最终目录保留一份权重、[来源摘要](../replays/evidence/graph-checkpoint/width-bundle/sources.json)及[调度配置](../replays/evidence/graph-checkpoint/width-bundle/deploy.json)。总会话预留 108 MiB，不代表整机峰值。两个批宽报告均纳入来源摘要校验。

打包时流式与完整生成一致。迁移后只将部署目录 bin 放入 PATH，冷、热生成一致。用 builders.graph.widths.jobs 的输入长度 3、4、1、7、11、4、5、6 分别生成 16 个 token。无调度环境变量及显式 round-robin 时，全部 128 个 ID 与之前 interactive 预览包一致。强制 interactive 时宿主拒绝启动。此项仅验证交付和内部一致性，未测外部基线。

## 双入口批宽选择（2026-12-22）

在 RTX 5060 Ti 上从 SmolLM2-135M-Instruct 重新导出容量 128 的 BF16 图。AxonMill 以 ONNX 为主入口，使用默认贪心前缀计划、4 个会话槽和 4096 MiB 会话预算。批宽 1 为基准，2、4 共用一次逻辑图读取和一份私有试验权重。MuxRT 分别检查各宽度，运行默认的两组短请求。[测量](../replays/evidence/graph-checkpoint/width-staging/width-report.json)通过分组调用与输出检查，[选定批宽 4](../replays/evidence/graph-checkpoint/width-staging/width-policy.json)。这是同一引擎内部的选择，未复验外部性能。

Torch Export 独立生成获选部署。另用同一份计划直接对 PT2 执行 `--max-sessions 4 --stage-widths 4 2`。批宽 4 的权重、模型清单、映射和部署配置与单独导入逐字节一致。两个试验共用一个私有权重文件，两个正式输出各自独立。旧缓存含 `muxrt.rms.default` 的 PT2 被拒绝，未恢复旧算子注册。

## 历史视图复用（2026-12-22）

[私有历史](../src/platform/native/include/muxrt/tensor_pages.hpp)在连续、分页和环形布局中共用一个句柄生命周期。已提交视图、待提交视图和快照可以并存。仅复用无人持有的主机描述符。既有设备预算和跨请求共享页协议不变。C++ 源码迁移见[执行计划说明](execution-plan.md#连续历史与分页目录)。

[主机微基准](../replays/benchmarks/page_history.cpp)在 CPU 3 上按旧新新旧、新旧旧新运行，取每版四次平均耗时的中位数。按行追加，每条历史写入并核对 512 行，每次进程重复 100 条。使用 `c++ -O3 -std=c++17 -Isrc/platform/native/include -Wl,--wrap=_Znwm` 编译，旧版使用 9766112f 的头文件，并把基准中的 `PagedRow::Handle` 改回 `std::shared_ptr<PagedRow>`。无参数使用分页，`--contiguous` 使用连续布局。下表分配次数统计每条历史所调用的普通主机 operator new。

| 布局 | 容量 | 主机分配次数（旧 / 新） | 每条历史 ns（旧 / 新） |
|---|---:|---:|---:|
| 分页 | 640 | 556 / 46 | 10256 / 8339 |
| 分页 | 131072 | 556 / 46 | 9960 / 8314 |
| 连续 | 640 | 514 / 4 | 7664 / 5951 |
| 连续 | 131072 | 514 / 4 | 7641 / 5976 |

单行历史的分配次数不变，耗时有升有降。用 `--window` 检查 129 行滑动窗口，在已追加 1024 行后继续写到 131072 行，环形布局的额外主机分配从 130048 次降至 0，池内占用保持 68096 字节。这些数字仅反映主机端的私有历史管理。

[分页回归](../tests/fixtures/execution_plan/paged_rows.cpp)覆盖最后副本释放、回滚后再申请、快照固定、环形回绕、失败重试和内存归还，通过 ASan、UBSan 与泄漏检查。native_execution_plan 和 native_tensor_batch 的 CPU 路径通过。RTX 5060 Ti 上 CUDA 合批覆盖宽度 1 至 4，12 个任务共 78 行步、27 次发射。check_generation 的 Torch Export 与 ONNX、追加与重算四组各 6 个用例、141 个位置，最大分数误差均为 0。真实模型的发布门槛仍需另行复验。

## 原生执行器的槽位释放和状态写回（2026-12-22）

[布局编译](../src/platform/native/include/muxrt/execution_layout.hpp)将最后一次使用后的动作写入每阶段一张连续表。前向分块图只保存槽号。带状态的阶段另外记录写回目标。[张量规划器](../src/platform/native/include/muxrt/tensor_planner.hpp)和[执行器](../src/platform/native/include/muxrt/execution_plan.hpp)使用相同的释放范围。所有阶段绑定后，按写入组展开并去重需要失效的缓存槽。请求仍独占暂存状态，最后一个输出在阶段转换合法后才写回。没有改变外部计划格式。

[CPU 微基准](../replays/benchmarks/graph_retirement.cpp)固定 CPU 3，在 be347a4d 及本次头文件上分别以 `c++ -O3 -std=c++17 -Isrc/platform/native/include` 编译同一程序。旧新新旧、新旧旧新各运行一次，结果校验和一致。分配次数和累计请求字节仅统计 BlockGraph::compile 内的 operator new。时间为四次进程内平均值的中位数，包含完整前向遍历。该合成图不含 GPU、模型权重和服务开销。

| 分支汇合图节点数 | 编译分配次数（旧 / 新） | 编译请求字节（旧 / 新） | 每次遍历 ns（旧 / 新） |
|---:|---:|---:|---:|
| 49 | 51 / 4 | 928 / 800 | 124.0 / 109.6 |
| 385 | 387 / 4 | 7200 / 6176 | 941.1 / 847.9 |
| 1537 | 1539 / 4 | 28704 / 24608 | 3743.4 / 3385.1 |

[分块回归](../tests/fixtures/execution_plan/blocks.cpp)以固定随机种子生成 500 张图，与保留全部节点结果的计算逐图比较，通过地址和未定义行为检查。[增量回归](../tests/fixtures/execution_plan/incremental.cpp)覆盖两个写入共享最后消费者、跨阶段共同使缓存失效、失败回滚和重试。native_execution_plan 与 native_tensor_batch 均通过。CUDA 双入口检查使用 builders.graph.check_generation 与 AxonMill 10e74ee 的 prefix.py，分别核对 Torch Export 和 ONNX 的追加与重算。四组各 6 个用例、141 个位置，报告的最大分数误差均为 0。上述结果不替代真实检查点的外部发布验收。

## 区分历史布局与回放收益（2026-12-22）

[双入口八计划对照](../replays/evidence/graph-checkpoint/layout-replay/)显示，连续历史下的图回放在两种图结构、两个检查点共 96 组解码对照中均加速。工作区预留收益不稳定。Qwen3 选中动态回放，SmolLM2 首 ID 未过留出检查，回退原计划。两个包都通过迁移后的原生冷、热启动。更新的预览检查覆盖独立来源、逻辑图和打包后的文本配置。外部验收结论不变。

## 单会话预留与双槽位组包分离（2026-12-22）

[两种图来源的回放和预留试验](../replays/evidence/graph-checkpoint/replay-storage/)覆盖原始种子与跨节点方案。SmolLM2 在留出集出现首 ID 退步，保留原计划。Qwen3 选择动态分配的组合图。两种预留候选另行组包时先复核原始执行计划，再以动态槽位验证每会话工作区大小和状态。两个入口各有 96 个 ID 匹配，另各通过两次取消和槽位替换。未改变外部发布结论。

## SDPA 单流预览的双引擎验收（2026-12-22）

[完整测量与候选覆盖复算](../replays/evidence/graph-checkpoint/sdpa-suite/)显示两个入口答案 ID 一致。与 vLLM 和 SGLang 同配置比较，首 ID 通过 8/12、后续 15 步通过 0/12、峰值显存通过 4/4。逐题共四项退步，未达到发布要求。保持 eager 默认值。该验收使用原始单流宿主，与双槽位服务验证分别记录。

## 已测单流图组包与服务级排队取消（2026-12-22）

[双入口服务记录](../replays/evidence/graph-checkpoint/sdpa-service/)覆盖 Torch Export 和 ONNX 独立组包、请求交错、第三请求排队、取消后的槽位复用和旧 ID 拒绝。每入口 96 个常规输出 ID 匹配，另有两次取消及后续输出验证。原生文本产品移除了对源码目录下 Python 适配工具的自动发现，两个独立路径构建的同版本二进制一致。双槽位组包不沿用单会话 CUDA Graph 性能结论。尚需复测外部性能和质量。

## 两套 SDPA 预览的独立恢复与同卡取消（2026-12-22）

[重建和回放记录](../replays/evidence/graph-checkpoint/sdpa-resident/)覆盖两种图来源、两个检查点、128 对交错请求及 32 次取消。实测选择可恢复，幸存请求逐 ID 一致。共用进程保持预算少 2 MiB，扣除一份上下文预算后合计少 194 MiB。速度优势未跨两个入口稳定复现。此项仅验收离线共驻实验。

## 多次因果查询的末行需求传播（2026-12-22）

[双入口计划、评分与回放](../replays/evidence/graph-checkpoint/query-dag/)覆盖共享历史的串联及分支合流。两种拓扑各生成 12 项有效候选。新候选在两入口上与原计划的生成 ID 和前八名分数相同。实机回放核对两档预填充块、九种输入长度、会话取消和槽位复用。两次竞选均保留原计划，未据查询行数估计性能提升。

## 现有分支调度的双入口对照（2026-12-22）

[解码图内活动与无采集对照](../replays/evidence/graph-checkpoint/branch-activity/)使用 28b6a2e0 和 AxonMill 4a5dc60。两个检查点各自的两条导入路径产生相同图、计划、权重摘要。两轮分支调度与强制串行的共 256 条正式测量及 128 条预热输出都与采集时一致。保留当前调度。此项仅验证单会话解码图，不覆盖外部引擎、逐题准确率或混合负载。

## 设备能力检查与部署构建分离（2026-12-22）

图构建器的 `--prepare-ir` 直接生成能力报告，移除构造部署清单后再抽取能力的路径。报告不再带未规划图的临时槽和工作空间，部署映射保留实际计划的开销。两边都拒绝只有来源名称、缺少图与权重摘要的旧映射。旧输入需从原始导出重新准备。

共享词表生成回归使用当前构建代码、AxonMill 的 prefix.py 与 2b25b545 预览包中的宿主及图执行器，在 RTX 5060 Ti 通过。调用 transposed_head_check，两个入口各从原图执行完整前向，再导出逻辑图与能力、规划、重新装载并生成。35 行容量、48 个词元、16 维。两份 graph.json 仅 sources 不同，权重与 target.json 逐字节一致。3 和 18 个输入词元分别生成 25 和 13 个词元，run 与 stream --reuse 的 ID 和跟踪分数一致，ID 与 Torch 重算相同，分数按原回归容差检查。此项只证明小图和接口行为，实际发布门槛保持不变。

## 双入口首次输出分歧（2026-12-22）

[两套计划 GPU 回放](../replays/evidence/graph-checkpoint/first-divergence/)使用 AxonMill 492f230 复核冻结对照，分别跟踪与 vLLM、SGLang 的共同历史。两入口在 58 个选择题比较项与 27 个生成比较项上前两名 ID 和分数一致。21 个解码分歧点重算也一致。4 个对照答对而本机答错的题中有 2 个最高分并列。准确率门槛未放宽，仍未通过。

## 按执行顺序复核候选计划（2026-12-22）

[历史面板回放](../replays/evidence/graph-checkpoint/order-screen/results.json)使用五组旧记录。合并顺序时有 13 个场景与长度组合通过，两种顺序分别复核后全部保留对照计划。共同失败项是对照先执行时的预填充。没有新增 GPU 测速。五组中可能复用相同面板，计数不能作为独立样本推算总体收益。

历史回放使用当时版本的离线优化器。按共享工作进程所需的会话预算筛选，排除预算不足造成的拒绝。当前打包流程见[原生部署说明](graph-runtime.md)。

## Hyperflare 单卡独立服务对照（2026-12-22）

[Qwen3.5-0.8B 对照记录](../replays/evidence/graph-checkpoint/hyperflare-baseline/)完成 SM120 文本导出和 30 次 HTTP 流式请求，服务端计数与客户端原始记录相符。BF16 权重搭配 FP8 全注意力 KV，仅作为独立参考。[同权重诊断复测](../replays/evidence/graph-checkpoint/hyperflare-baseline/#同权重诊断复测)已验证 MuxRT ABI 1 兼容包可重放全部 30 组输入，后续 15 步约需 190 毫秒。原生图导出仍未通过。计时边界及混合精度未对齐，不参与纯 BF16、准确率或发布判定。

## 单份计算图构建文本部署（2026-12-22）

使用 AxonMill 856277a 和预览构建器的 `--from-graph`，两套检查点分别从单份 ONNX 和 Torch Export 完成部署。[四次复验](../replays/evidence/graph-checkpoint/exported-text/#one-graph-per-deployment)均与此前审计构建的七个文件摘要和生成结果一致。单图回执只记录同一来源复核。正式发布仍需独立验收。

## 已有计算图直接构建文本部署（2026-12-22）

MuxRT df11c904 与 AxonMill 1a77166 可从已有 ONNX、Torch Export 和文本配置构建独立运行目录。
[双入口和检查点对照](../replays/evidence/graph-checkpoint/exported-text/)验证两套检查点及两种主入口顺序。7 个运行与计划文件均与单独审计过的检查点构建逐字节一致。跨模型混用被拒绝。
已有图模式核对双入口图与权重的一致性，未对原始 safetensors 做独立审计。发布验收继续使用检查点流程，当前仍为预览。

## 图计划校验与 CUDA 权重装载分离（2026-12-22）

MuxRT 8805e74c 将投影布局、阶段后端和预填充额外内存的计算集中到纯主机计划。CUDA 装载器在核对执行计划、历史布局和临时缓冲区后才原地打包权重。新增加的 CPU 测试已在本机通过并接入 CI。
[八组新旧部署对照](../replays/evidence/graph-checkpoint/projection-plan/)的配置、映射、清单、权重和生成 ID 均一致。两种入口分别复现两组 384 题的原生答案。预览包在本机构建并独立生成文本。没有重新执行外部验收，仍未发布。

## GPU 跨图执行策略筛选（2026-12-22）

[双入口对照](../replays/evidence/graph-checkpoint/stream-weights/)中，扩展 CUDA 图捕获到整段预填充没有稳定收益。
权重流式读取在 SmolLM2 上将 15 步解码耗时降低 1.72% 至 2.10%，在 Qwen3 的 512 输入上增加 2.33%。
两套检查点各 384 题均复现原生答案。默认构建与预览包执行器逐字节相同。两项实验均未启用，外部验收结论不变。

## 双引擎验收与可选方案比较（2026-12-22）

[2b25b545 预览包外部对照](../replays/evidence/graph-checkpoint/text-suite/)首 token 通过 8/12，解码 2/12，峰值显存 4/4。
两套检查点的逐题结果均与上版相同，仍有对照答对而 MuxRT 答错的题。未发布。
AxonMill aa1ec9a 复算所有 44 个方案的计时，未发现能稳定覆盖所需加速比的候选。

## 整图调优接入独立文本检查（2026-12-22）

MuxRT 2b25b545 和 AxonMill 0c9b0e9 在两个检查点上分别比较 28 和 16 个方案。
[双入口独立文本检查](../replays/evidence/graph-checkpoint/text-checks/)复算出相同选择，两个最终部署复现 16 个首 token。
检查只验证候选保持原图行为，不改变外部准确率和性能验收结论。尚未发布。

## 自回归预览包与停止条件（2026-12-22）

MuxRT 5fa2f8d6 和 AxonMill 4813db6 已验证两个检查点的预览构建、普通生成及流式生成。
[双入口对照](../replays/evidence/graph-checkpoint/stop-overlap/)中，启用结束符时完整 15 步解码的中位耗时下降 3.88% 至 10.99%，输出 ID 一致。
固定步数对照变化小于 0.22%。本次未重跑外部验收，仍为功能预览。下一步优先解决跨模型的解码性能和准确率差距。

## 从预览记录恢复双入口并完成外部对照（2026-12-22）

MuxRT 70faf922 和 AxonMill 4813db6 从两组预览报告恢复 ONNX、Torch Export 部署。
两组制品均复现原计划和权重，未重新搜索。使用原安装包执行[完整外部验收](../replays/evidence/graph-checkpoint/restored-suite/)。
首 token 通过 9/12，后续 15 步通过 2/12，峰值显存通过 4/4。两组均存在 SGLang 答对而 MuxRT 答错的题。
独立复算与原始判定逐字节相同。未发布。该结果适用于 94ea4d53 预览包的执行器。

## 解码计划校准和绑定边界（2026-12-22）

[整图调度对照](../replays/evidence/graph-checkpoint/joint-dispatch/)使用 AxonMill 0a69c03 和 MuxRT 94ea4d53 预览包。
两套拓扑分别比较 5 和 7 个候选，均保留原校准方案。小幅差异的联合方案在筛选与留出复测中排名互换，不设为默认。
MuxRT 60427d00 将已选计划的绑定、校准状态和计时缓存访问封装到 CUDA 图后端的 ProjectionPolicy。
新旧执行器在两个入口的分段和完整输入复验中输出一致。该回归不代替外部验收。

## 双入口整图计划与独立部署（2026-12-22）

[已安装的构建器复验](../replays/evidence/graph-checkpoint/independent-branches/)使用 MuxRT 94ea4d53 和 AxonMill 79bc422。
两种拓扑各比较 14、10 个候选，独立分支在三个长度上均慢于合并方案，保留可选策略。
两套部署的权重校验、冷启动和热启动均通过。Qwen3 选用了 cuBLAS 预填充，验证时继承动态库路径。
构建端可独立保存选型记录，两套记录均已离线复算。外部性能与准确率验收结论不变。

## 自回归图的一致性复验（2026-12-22）

[两种图格式的复验](../replays/evidence/graph-checkpoint/reduction-order/)沿用上次验收的计划和权重。
构建图执行器时可选 `MUXRT_GRAPH_RMS_PARTIALS=1`，默认仍为 2。执行器改变后需重新校准和验收。
候选执行器在 768 题的完整前向中与同长度 Torch Export 的前八名及分数一致，增量首选也一致。
两种入口每种各 48 组、每组 16 个生成 ID 全部与导出图一致，默认执行器有 8 组不同。

对照[已归档的外部答案](../replays/evidence/graph-checkpoint/bounded-prefill/)，SmolLM2 正确 45/384，
Qwen3 正确 87/384。Qwen3 仍漏掉 vLLM 答对的两题。没有重跑外部性能验收。
下一步优先解决跨拓扑的解码性能，保留逐题质量检查。

## 固定输入长度的原生前向对照（2026-12-22）

[两种拓扑的完整前向检查](../replays/evidence/graph-checkpoint/native-forward/)覆盖每种拓扑 384 题。两种导入的原生完整前向与已选增量计划在最后一个真实输入位置的前八名及分数全部相同。相同长度的 Torch Export 与原生完整前向仍有 5 和 13 个首选 token 不同。后续准确率验证先检查整图数值一致性，单独验证多步生成。保留现有发布判据。

## 解码数据量与会话缓存（2026-12-22）

[两种拓扑的会话缓存对照](../replays/evidence/graph-checkpoint/decode-traffic/)复用完整外部验收的计划。
以每步线性层权重字节数除以端到端解码时间，SmolLM2 与 Qwen3 分别达到同等大小连续读取测试的
43%–48% 和 72%–78%。该比值不能直接推算显存总线利用率。放宽缓存窗口后，Qwen3 短输入解码
缩短约 1%，长输入没有稳定收益，部分首 token 计时回退。384 条计时序列一致，峰值显存不变。
未变更生产策略，未重复外部验收。

## 预览方案与完整外部复验（2026-12-22）

MuxRT ecb88958 与 AxonMill 2f4afb0 在 RTX 5060 Ti 上完成[两种拓扑的双入口验收](../replays/evidence/graph-checkpoint/composed-suite/)。
每种拓扑实测 16 个候选，两轮选优均保留原计划。主程序、执行器、部署配置、清单、前缀计划和权重与快速预览一致。
首 token 通过 8/12，后续 15 步通过 2/12，显存峰值四组均低于基线。
两入口分别复现各自原有的 384 题答案，但仍有基线答对而 MuxRT 答错的题目。外部验收未通过。
原始报告离线复算与存档逐字节一致。

## 同一解码后端比较预填充方案（2026-12-22）

AxonMill 2f4afb0 将解码图回放与三种预填充改写独立组合，MuxRT 复核并执行各自的计划。
[四方案双入口对照](../replays/evidence/graph-checkpoint/replay-prefill/)中，最后一层仅计算末行查询时，
512 token 首次输出延迟在 SmolLM2 和 Qwen3 上分别下降 3.2% 和 2.1%，短输入未一致提升。
峰值显存持平，384 条计时序列一致，三个新组合分别复现两入口各 384 题的原有答案。
AxonMill 124 项相关测试通过。固定预览不变，尚未重跑完整自动选优和外部验收。

## 从快速预览升级到实测方案（2026-12-22）

MuxRT 5aa03f42 提供部署计划标识，AxonMill 328f2bc 将其写入预览记录。
[两组升级复验](../replays/evidence/graph-checkpoint/protected-preview/)分别比较 13 个候选，
两轮实测都保留原计划。两套报告均可离线复算。SmolLM2 在输出后因临时脚本被覆盖而报错，
另行验证的部署包冷、热启动通过。Qwen3 使用最终脚本完整通过。
两仓共 276 项相关测试通过。此项验证只覆盖内部升级，外部验收结论不变。

## 默认快速构建交付整图方案（2026-12-22）

默认构建助手识别 AxonMill fcea69a 的 `--fast-decode`，保留老版本调用方式。
[新旧默认包对照](../replays/evidence/graph-checkpoint/fast-build/)使用同一优化器、运行时和设备。
两种模型均复现此前双入口实测选出的计划，192 条生成序列与原默认包一致。
SmolLM2、Qwen3 的后续 15 步耗时分别降低约 18%–19%、8%，峰值显存分别减少 32、160 MiB。
两份新包均通过独立冷、热启动。此次未重测外部基线，发布状态仍为预览。

## 解码图回放与投影合并解耦（2026-12-22）

MuxRT 19aee598 通过映射声明 `unpaired_decode_graph`。AxonMill 0802dbb 在原有回放条件下，
可为没有可合并投影的图提出回放计划。旧执行器沿用原有约束。
[双入口三方案对照](../replays/evidence/graph-checkpoint/unpaired-graph/)中，未合并投影时回放缩短了
两种模型的解码时间，仍慢于原有合并方案。保留现有默认选择。两仓 273 项测试通过，
逐题结果复现原有输出，外部发布结论不变。

## 预填充与解码图组合（2026-12-22）

MuxRT 935adb44 与 AxonMill 53916b3 将 cuBLAS 预填充和原生解码图组合为可选计划。
[两组双入口固定计划测量](../replays/evidence/graph-checkpoint/graph-prefill/)中，共享缓冲比原生计划多用 12 MiB，
512 输入首 token 耗时分别降低 11.1% 和 2.9%，部分短输入回退。独立副本相应降低 15.5% 和 8.7%，
显存峰值分别增加 76 和 364 MiB。288 条计时序列在同一工作负载内逐条一致，两个候选各自复现两入口原有答案。
两仓 272 项相关测试和归档复算通过。保留原有峰值约束，未切换默认方案，未复测外部基线。

## 更新解码图后的双基准发布验收（2026-12-22）

[两组模型的完整对标](../replays/evidence/graph-checkpoint/step-suite/)使用 MuxRT e8ebb767 和 AxonMill 6411a04。
相对 vLLM，SmolLM2 在 16 和 128 输入长度的解码均通过两种启动顺序，汇总速度比分别为 1.038 和 1.015。
其余 10 项解码、4 项首 token 及 4 道对照答对的题仍未通过。两入口各 384 题复现原有答案，峰值显存低于对照。
离线复算与归档逐字节一致。继续保留 BF16 预览状态。

## 逐步更新解码图（2026-12-22）

[单步更新对照](../replays/evidence/graph-checkpoint/decode-step/)中，15197112 使用同一计划和新鲜请求，
首 token 后的客户端耗时在两组分别缩短 7.12% 至 7.90% 和 2.76% 至 2.93%。
MuxRT e8ebb767 将执行图交给工作线程的命令栅栏管理，逐步更新绑定，取消时丢弃未完成的捕获。
AxonMill 6411a04 仅对明确声明支持的目标提供可选整图计划。两组七个候选均选中 combined_graph。
生产路径两种导入各对照直接提交及分段生成，两组 112 次请求的 65 个输出 token 全部一致。
两仓通过 270 项相关测试。这里的耗时改善只针对内部执行方式。

## 独立分支的单请求端到端解码（2026-12-22）

MuxRT 254e878c 的[三种提交方式对照](../replays/evidence/graph-checkpoint/decode-one-shot/)
计入首 token 返回后到收到后续 15 个 token 的全部耗时。两个模型双入口共 288 次计时请求均复现归档序列。
每次新建并执行一次分支图多耗时 8.396 至 9.354 毫秒。双流在 SmolLM2 略慢，在 Qwen3 略快，差异均小于 1%。
保留原生直接提交。61 项相关测试和三份解码实验复算通过。未复测外部基线，未改变发布结论。

## 解码图独立分支调度（2026-12-22）

MuxRT 87d433b8 的[独立测试程序与实测](../replays/evidence/graph-checkpoint/decode-branches/)
按实际内存读写关系放开分支依赖。两组模型、两种导入路径共 192 次计时请求，最终生成序列均与归档一致。
相对串行 CUDA Graph，后续 15 步 GPU 时间分别缩短 6.12% 至 6.89% 和 2.52% 至 2.75%。
60 项相关测试及归档复算通过。计时不含建图、实例化及客户端开销。未改生产运行时，未复测外部引擎。

## 自回归选优与对标使用相同的生成长度（2026-12-22）

MuxRT 102a0295 与 AxonMill f1bf96a 将自动选优调整为首 token 和后续 15 个 token。
[两组双入口实测与复算](../replays/evidence/graph-checkpoint/release-length/)覆盖两种历史布局，
均保留原方案。两仓共通过 217 项测试。旧版外部验收复算结果逐字节一致。
本次只验证选优流程，未重测外部引擎，发布仍未通过。

## 按长短混合请求选择批量大小（2026-12-22）

MuxRT 9d59a6bf 与 AxonMill 43d32ce 使用[同一组请求长度和生成预算](../replays/evidence/graph-checkpoint/mixed-widths/)。
固定四会话，覆盖 16 至 512 token 的输入，比较批量大小 1、2、4。两组均选中 4。
相对同容量逐个执行，SmolLM2 与 Qwen3 较低的整批中位加速比分别为 1.747 和 1.691。
各自主入口计时，两个入口均通过权重审核和输出回放，离线重算与选优策略一致。
两仓共通过 135 项相关测试。该结果不替代外部单请求延迟及准确率验收。

## 双入口候选权重的生命周期（2026-12-22）

MuxRT f7c10451 支持直接从导出文件构建候选，AxonMill 31d901c 验证整组候选后释放自建基础包的权重。
[新旧版本对照](../replays/evidence/graph-checkpoint/direct-staging/)覆盖两种导入顺序，两个检查点各自的候选权重文件峰值减半。
两份最终制品保持独立，候选输出和权重审核一致。两仓分别通过 95 和 112 项测试。
[五种权重布局实测](../replays/evidence/graph-checkpoint/panel-layouts/)未发现稳定的跨模型提速，保留设备默认方案。
未重跑外部引擎，发布条件未满足。

## 整段解码 CUDA Graph 回放（2026-12-22）

MuxRT 854a66f4 使用[独立测试工作进程](../replays/evidence/graph-checkpoint/decode-burst/)捕获首 token 后的 15 步。
两组共 192 次计入统计的请求均匹配归档 ID。固定地址重复回放时，SmolLM2 的 GPU 时间缩短约 3%，
Qwen3 约 1%。按上轮外部引擎客户端耗时估算，即使忽略提交和回传，仍需缩短约 6.5% 至 12.9%。
暂不引入跨请求图缓存。51 项相关测试及归档复算通过。未重测外部引擎，发布条件未满足。

## 自回归输入分段与双基准答题差异（2026-12-22）

[原生前八名分数和双基准复算](../replays/evidence/graph-checkpoint/split-answers/)覆盖两组各 384 题。
Torch 和 ONNX 分别重建既有计划，逐题对比默认输入和最后一个输入 token 单独续传。
两种方式前八名及分数全部一致。四道基准答对而 MuxRT 答错的题中，两道正确项与首选项并列，
另两道分差为 1.25 和 0.125。四题均与另一家基准答案相同。AxonMill f545ff2 离线复算通过。
仅排除本次输入拆分造成差异，未复测外部引擎，未更改发布条件。

## 离线安装包独立构建（2026-12-22）

MuxRT 3079d2e0 将构建命令纳入 decoder-builder，AxonMill 64729da 记录选优依据。
[两组部署回执](../replays/evidence/graph-checkpoint/installed-builder/)覆盖快速构建和解码优先构建。
移走构建器和优化器后，迁移目录的原生冷、热生成结果均与构建时一致。
安装包测试覆盖优化器失败后的清理，AxonMill 51 项相关测试通过。未复测外部引擎。

## 自回归末行查询（2026-12-22）

AxonMill 27d0f06 按输出依赖和 K/V 写入边界提出末行查询方案，d7482ac 支持跟踪复核。
MuxRT e9951df9 独立校验，在单请求和混合批次中保留完整历史并计算末行查询。
[双入口对照和生成回归](../replays/evidence/graph-checkpoint/terminal-query/)覆盖两组模型、各 12 个候选。
512 token 的首 token 中位耗时较相同连续布局分别下降约 0.3% 和 0.8%，短输入有回退。
解码优先的选优均保留既有方案。单独重建新候选，双入口各 384 题答案与上轮一致。
299 项相关测试及原生生成回归通过。未复测外部引擎，发布条件仍未满足。

## 自回归阶段内存检查对照（2026-12-22）

[执行器 CPU 与端到端对照](../replays/evidence/graph-checkpoint/phase-admission/)复用两组已选整图计划。
减少已缓存阶段的状态计费工作可将 61 组状态的检查缩短约 0.15 至 0.27 微秒。
三档输入、两组模型的解码汇总变化均小于 0.3%，部分启动顺序回退，运行时改动已撤回。
保留可释放缓存与已提交状态在相同内存压力下的回归检查。未重测外部基线。

## 使用原生设备计时提名整图方案（2026-12-22）

MuxRT 8dedef3f 公开已恢复的调度键，AxonMill 233292d 可用 `--event-trials` 离线提名方案，
无需另编译 CUPTI 采集器。[双入口测试与复算](../replays/evidence/graph-checkpoint/event-trials/)
中，SmolLM2 选中新增方案，同调度下后续 16 个 token 耗时降低约 2.5%～2.6%，512 输入首 token 略慢。
Qwen3 没有新增候选。两组双入口各 384 题复现上轮答案，权重审核通过。153 项相关测试通过。
本次只做内部选优和原生答案复测，外部发布验收仍未通过。

## 连续历史与分页方案自动选优（2026-12-22）

6eeed845 的固定计划通过后，双入口自动选优暴露了物理状态格式不同导致的误拒。
MuxRT ec1cac2c 在独立候选比较时校验并换算连续历史容量，保留原始制品、物理摘要和共享路由约束。
[完整对标与复算](../replays/evidence/graph-checkpoint/direct-history-suite/)使用 AxonMill 7654e97，
两组检查点均完成 10 个计划的双入口实测、选择复算与权重审核，选择 combined_contiguous。
两组各 384 题在 Torch Export 与 ONNX 间答案一致。两组显存峰值均低于外部对照，
但 12 项解码吞吐均落后，部分长输入首 token 落后，仍有 4 题未保留对照正确答案。
两个项目共 258 项相关测试通过。离线复算重现未通过结论，未发布。

## 自回归连续历史分配（2026-12-22）

执行器按实际行数预留完整历史，有限窗口保留分页。AxonMill 7654e97 校验新旧布局。
沿用[组合实验](../replays/evidence/graph-checkpoint/composed-plans/)首次构建计划，容量 640，
Torch Export 和 ONNX 分别重建后，SmolLM2 工作区预算从 18,723,328 降至 18,684,416 字节，
Qwen3 从 81,832,448 降至 81,795,584 字节。两个模型各 384 题的双入口答案与此前 MuxRT 记录逐题一致。
预算差额不代表峰值显存或速度收益。旧包保留配套执行文件，新布局改变制品摘要，需重新对标。
本轮未复测外部性能，逐题损失仍在，发布条件未满足。

## 解码校准与整图调度组合（2026-12-22）

AxonMill 91366a5 允许兼容的末行、分块与 KV 布局方案复用单行校准选择，MuxRT 逐图复核并测量。
[完整测量、策略与复算步骤](../replays/evidence/graph-checkpoint/composed-plans/)覆盖 SmolLM2 的 16 个方案和 Qwen3 的 10 个方案。
启用升级保护时两组都保留原计划。首次构建的选择在同一批测量上独立复算，分别重建双入口制品并审核权重。
SmolLM2 的首 token 在三档输入和两种启动顺序下均快于本次 vLLM 与 SGLang，Qwen3 长输入仍落后。
两组共 12 项后续 15 token 汇总速度均低于外部基线。双图各 384 题输出一致，与历史外部答案对照仍有逐题损失。
AxonMill 171 项相关测试通过。外部性能为本轮实测，未重新采集外部答题结果，未通过发布验收。

## 跨模型执行器对照（2026-12-22）

AxonMill de06d42 新增 `screen-workers-v1`，按同卡、同宿主、同一执行器变更复算多个模型的双顺序测量。
[临时区缓存对照](../replays/evidence/graph-checkpoint/scratch-cache/)中，
两组 16、128、512 token 输入的后续 15 token 耗时中位数变化均在 0.2% 以内，
峰值显存相同，部分顺序变慢。保留原执行器，停止该缓存方案的调优。
102 项相关测试通过，精简优化器从压缩记录复算一致，拒绝重复模型。
本轮未复测外部引擎或逐题准确率。

## 自回归构建入口裁剪（2026-12-22）

MuxRT 将可选策略注册移到完整构建器，精简构建器安装空表。安装测试主动放入加载即报错的旧模块，
确认两种扩散策略都在导入该模块前被拒绝。AxonMill e7cb2de 仅在完整构建时注册混合任务命令，
精简包测试检查包括延迟导入在内的相对依赖。

旧的 forward-7ae3a710 归档宿主仍暴露通用权重导入入口。重新从源码运行
`package-release.sh 0.1.0 --decoder-only` 和 `package-graph-builder.sh 0.1.0 --decoder-only`，
通过 `smoke-graph-builder.sh 0.1.0 --decoder-only`。同一套新归档和精简优化器分别按
[快速打包流程](graph-runtime.md#build-a-runnable-decoder-directory)构建 SmolLM2-135M-Instruct
和 Qwen3-0.6B，核对 Torch Export 与 ONNX 来源、权重和优化器摘要。
两个目录均在移除构建树后完成两次无 Python 原生生成，冷启动与重复运行输出相同。
MuxRT 162 项、AxonMill 149 项测试通过。本次未对测外部引擎，未重新构建完整混合任务安装包。

## 自回归预览包升级（2026-12-22）

[打包脚本](graph-runtime.md#build-a-runnable-decoder-directory)支持从历史策略或带调优记录的预览包读取上一版物理图标识。
AxonMill e2bc39a 负责同轮复测和选优，MuxRT 打包脚本核对参考图与权重后才交付目录。
在 RTX 5060 Ti 上用本地 0.1.0 宿主、当前 decoder 构建器和 SmolLM2-135M-Instruct，
以[此前策略](../replays/evidence/graph-checkpoint/protected-selection/smol.json)为参考，
容量 640、会话预算 128 MiB，双入口自动选优覆盖 10 个方案，保留 combined_contiguous。
权重审核和移除构建目录后的两次原生生成通过，交付目录不包含试验记录和构建器。
模拟权重错配、缺失物理图标识、重复指定参考均未发布目录。AxonMill 相关测试 123 项通过。
本次验证打包路径，未复测外部引擎。

## 整图选优保留已有方案（2026-12-22）

AxonMill 61bbe40 可按物理图摘要保护同轮复测的已有方案。MuxRT 多负载验收通过
`--protect-from` 读取每组历史选择并核验复算结果。
[历史回放和实机记录](../replays/evidence/graph-checkpoint/protected-selection/)中，
两组均保留此前未校准的连续 KV 方案，避免了上一轮 Qwen3 的解码退化。
SmolLM2 另从权重构建，双图各 384 题与历史原生答案完全相同，错配摘要被拒绝。
AxonMill 108 项、MuxRT 63 项相关测试通过。两份历史外部评估复算一致，本轮未重新测量外部引擎。

## 末行依赖与整图自动选优（2026-12-22）

AxonMill 4af83d8 将末行优化加入自动搜索。MuxRT 在融合前校验完整依赖，
a7dab863 增加有效分支、断开分支和遗漏节点的回归测试。
[双图实测与选择记录](../replays/evidence/graph-checkpoint/terminal-search/)覆盖两种拓扑，每组十份计划。
相同 KV 布局下，512 token 输入的首 token 延迟下降约 1.2% 至 2.1%，短输入收益不稳定。
综合排序保留 SmolLM2 原方案。Qwen3 选中分页末行方案，相比原连续布局，后续 16 token
慢约 0.5% 至 0.7%。两组各 384 题与之前 MuxRT 答案一致，未复测外部引擎。
两份策略独立复算通过，MuxRT 160 项和 AxonMill 121 项相关测试通过。

## 单会话执行时间分布（2026-12-22）

AxonMill 7187b81 将同一控制版本的 GPU 分阶段跟踪与双向工作进程对照关联。
[两组检查点、三档长度](../replays/evidence/graph-checkpoint/stream-costs/)的投影计算占解码 GPU 时间的 69.4% 至 87.6%。
在串行内核耗时不变的假设下，完全消除阶段内 GPU 空隙对应约 1.020 至 1.062 倍速度。
此估计不涵盖主机端开销。大工作区按设备容量比例设置缓存提示未提速，未合入运行时。
63 项相关测试通过，两组归档均可复算。外部性能与准确率仍沿用原有验收结果。

## 自回归完整题集与原始模型对照（2026-12-22）

AxonMill b5957ee 在两份检查点上各重放 384 题，复用上轮三引擎输出，
[完整题集对照](../replays/evidence/graph-checkpoint/full-panel-control/)两次结果逐字节一致。
MuxRT 保留未使用缓存的 BF16 对照全部正确答案，仍漏掉 vLLM 或 SGLang 答对的 4 题。
升至 FP32 仅补回其中 2 题，另丢失 3 题。未改变发布条件，未重测性能。
AxonMill 55 项相关测试通过。

## 自回归一键构建与硬件选优（2026-12-22）

在 RTX 5060 Ti 上用 SmolLM2-135M-Instruct、已有 ar-KQ6ISML4 原生运行时和重新构建的
解码构建器验证[打包入口](graph-runtime.md#build-a-runnable-decoder-directory)。
AxonMill 6a30256 的固定配置和 128 MiB 自动选优均通过。后者选择 combined_contiguous，
部署目录保留选择摘要且不含 competition。使用 9f81434 另测带 CUPTI 采集器的路径，
选中 calibrated。三次均通过权重审计和移出构建树后的原生文本重复生成。
本次只验证交付流程，未重跑外部性能或准确率验收。

AxonMill 相关测试 135 项通过。全量 493 项中 2 项失败、11 项报错、23 项跳过。
在 9f81434 复测对应模块得到相同失败和报错，涉及推测解码、缓存接口与可选依赖。

## 自回归构建与回归（2026-12-22）

本机 CUDA 13、sm_120 独立构建的完整图与解码专用构建包中，worker 逐字节一致。
归档冒烟测试和 159 项测试通过。两组 BF16 检查点各复测 384 题，
Torch 导出图与 ONNX 的答案均与上轮 MuxRT 记录一致。两轮缓存读取策略试验
未显示稳定的整体收益，已撤回。此次未重跑外部性能对比，发布仍受下节结果限制。

## 自动校准与双引擎复测（2026-12-22）

AxonMill 9f81434 在构建期间自动校准原生解码候选，支持优先按解码速度排序。
MuxRT 42a29ad0 对选定的同一份 BF16 部署执行[双引擎复测](../replays/evidence/graph-checkpoint/live-calibration/)。
与上次外部实测相比，SmolLM2 后续 15 个 token 的中位延迟下降 5.1% 至 8.3%，Qwen3 变化不足 0.2%。
本次两种排序均选中相同计划。12 组解码对比都未达到持平，长输入和逐题准确率也有缺口。
两组 Torch 和 ONNX 输出分别一致。独立复算本轮及上轮报告均逐字节一致，未生成发布包。
MuxRT 通过 159 项相关测试，AxonMill 通过 202 项。

## 组合预填充后端与解码校准（2026-12-22）

MuxRT b19da419 和 AxonMill 2ba6a97 在两组 BF16 图上完成[整图选型与执行检查](../replays/evidence/graph-checkpoint/combined-dispatch/)。
SmolLM2 的共享预填充计划加入硬件校准后，后续 16 个 token 的延迟相对单独使用共享方案下降约 4%。
共享方案显存峰值仍比对照高 12 MiB。Qwen3 未达到局部校准收益要求，没有引入组合方案。
两组最终都选用原生计划。两仓分别通过 150 和 199 项相关测试。此次未重跑外部引擎与准确率题集。

## 按实际预填充行数选择后端（2026-12-22）

AxonMill 3a91d2f 和 MuxRT 73b6eab0 实现共享缓冲区计划的可选行数门槛。
[双入口实测](../replays/evidence/graph-checkpoint/prefill-threshold/)确认短块和尾块可跳过权重转换。
512 行时保留了共享方案的首 token 收益，显存峰值仍比原生方案高 12 MiB。
解码没有稳定改善，两组各 384 题的输出未变。该方案保持可选，未通过发布验收。

## 双入口候选计划校验（2026-12-22）

AxonMill 36b4df4 在每次导入和每次实测后的校验中分别读取共享权重。每份计划独立核验。
用本机 MuxRT 5a3972b6 重新导入两份 BF16 检查点的 Torch 和 ONNX 图，分别暂存
[上轮外部验收](../replays/evidence/graph-checkpoint/decoder-runtime-suite/)的八份计划。
在暂存目录上先逐份运行 verify_import，再按入口复用 WeightDigests。每组完整权重读取从 16 次降至 2 次。
SmolLM2 校验用时从 1.154 秒降至 0.162 秒，Qwen3 从 5.086 秒降至 0.658 秒。
这是单次离线校验，未计入模型导出、暂存或推理。160 项相关测试通过，重新打包后复算原验收报告一致。

[大工作区部分缓存试验](../replays/evidence/graph-checkpoint/session-cache/#oversized-sessions)没有稳定收益，未合入执行路径。

## 自回归构建包和独立验收工具（2026-12-22）

[构建脚本](../.github/scripts/package-graph-builder.sh)将去噪模型批处理检查器限定在完整图构建包。
两个实际安装目录均通过[安装包测试](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/.github/scripts/smoke-graph-builder.sh)。
用同一组最小策略样例验证，两种安装都接受 graph-plan-v1 和 graph-batch-v1。
只有完整包接受 denoiser-plan-v1 和 denoiser-batch-v1，自回归包在额外放入旧检查器文件后仍拒绝这两种策略。
这些检查覆盖策略选择，未运行扩散推理。

AxonMill c42c507 将双图、流式输出与前缀重放校验独立为 check_decoder。
自回归可执行文件排除了混合服务检查模块，本机同环境下从 110225 字节减至 107452 字节。
两仓相关测试分别通过 149 和 95 项。用新包从 SmolLM2-135M-Instruct 导出 ONNX 和 Torch 图，
核验 272 个参数张量，移除构建目录后两次原生文本输出一致。
复算[上轮外部验收](../replays/evidence/graph-checkpoint/decoder-runtime-suite/)与原报告逐字节一致，仍未通过发布标准。

## 单会话 CUDA L2 缓存策略

[同制品双图复测](../replays/evidence/graph-checkpoint/session-cache/)使用设备上报的容量判断整个会话能否放入持久化缓存区。
18 MiB 会话的解码吞吐提高约 1.3% 到 5.1%，79 MiB 会话超过设备上限，自动跳过。
显存峰值和两组各 384 题的原生答案保持一致，部分启动顺序下首词变慢。
本次仅比较工作进程版本，未重新运行外部引擎。

## BF16 自回归双基线复验（2026-12-22）

[原生部署实测](../replays/evidence/graph-checkpoint/decoder-runtime-suite/)未通过，未生成发布目录。
两组检查点的 Torch 和 ONNX 在各自 384 题上答案一致，峰值显存均低于两家对照。
12 组解码对比全部落后，两个检查点在 512 token 的首词延迟均落后于 vLLM，
均有 SGLang 答对而 MuxRT 答错的题。优先检查跨模型通用的逐步执行路径和数值一致性。
AxonMill 88fd41e 独立复算与原报告一致。新加的外部策略混合模式经单元测试，本次计时使用内置策略。

## 自回归预览包从压缩包到原生生成

2026-12-22 在 RTX 5060 Ti 上用 MuxRT 402be440 的 decoder-runtime 和 decoder-builder
（本地编译 sm_120）及 AxonMill 177379b 独立程序运行[部署流程](graph-runtime.md#build-a-runnable-decoder-directory)。
SmolLM2-135M-Instruct 和 Qwen3-0.6B 分别核验 272、311 个参数张量。
ONNX 主图和 Torch 对照图通过导入检查，每个检查点交付一份原生目录。
删除解包目录后，仅保留部署端 bin 在 PATH，两次独立进程生成的文本逐字节一致。
另测已有输出和损坏压缩包均拒绝构建，损坏分词器、权重或工作进程均在启动前被验收脚本拒绝。
这些结果覆盖本机部署流程，外部性能和质量仍按独立发布标准验收。

## 自回归共享预填充缓冲区

[双图对照](../replays/evidence/graph-checkpoint/shared-prefill/)中，两组模型的共享方案比原生峰值多 12 MiB。
512 token 首词延迟分别降低约 11% 和 2%，短输入收益不稳定，解码基本持平。
Torch 和 ONNX 在 384 题上输出一致，对照历史基线仍有答错的题，保留为可选方案。本轮未重跑外部引擎。

## 自回归安装包与离线优化器的边界

MuxRT 的 decoder-runtime 仅启用 `scheduler,native-text`，不编译检查点插件导入模块。
同版本、同工具链、相同剥离参数下，主程序从 14,604,464 字节减至 14,482,832 字节。
[安装包测试](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/.github/scripts/smoke-graph-builder.sh)检查帮助、拒绝未提供的插件入口、
ONNX 导入、计划重建和损坏权重拒绝。完整构建和 graph-runtime 保留检查点插件接口。

AxonMill 3f8fa2 源码入口与独立 `--decoder-only` 工具的摘要相同。
用本机 RTX 5060 Ti、BF16、SDPA 捕获、容量 128、16 步、权重审计和
`--bundle-runtime` 分别构建 SmolLM2-135M-Instruct 与 Qwen3-0.6B。
两份 sources.json 均记录从 ONNX 生成、以 PT2 交叉检查，核验 272 和 311 个参数。
[独立运行测试](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/.github/scripts/smoke-decoder-bundle.sh)限 PATH 到交付目录的 bin，
两组均通过冷、热启动 12 token 输出比对。本项未重测性能与外部准确率。


## 中间提示块按状态依赖省略计算

2026-12-21，AxonMill 322cadb 与 MuxRT 1defce65 在两种自回归拓扑上
[分别测试 Torch Export 和 ONNX](../replays/evidence/graph-checkpoint/prompt-tail/)。
每块 128 token，对照已省略中间块的词表投影和采样。新计划每个中间块再省略
7 个物理节点。24 组请求的生成 ID 和 408 个位置的前 8 名分数均与对照一致。
512 token 首 token 速度比为 1.012 至 1.019，后续解码接近持平。
单块输入有波动，保留显式启用。没有重测外部引擎，发布结论不变。

## 离线选型与交付共用实测制品

2026-12-21，MuxRT 08be2298 构建器在同一遍读取中完成候选权重的复制和摘要计算。
原生主机与 CUDA 工作进程沿用 7ae3a710。AxonMill 3f586ec 在两种图各自的实测候选中
取回胜出制品，用第二种图独立导入的原始权重替换临时共享文件，再核验内容并交付。

在 RTX 5060 Ti 上运行 `decoder-v1 --capacity 64 --auto-tune --max-session-mib 128 --text --audit-weights`。
SmolLM2-135M-Instruct 选择原始计划，Qwen3-0.6B 选择 `combined_contiguous`。
两次构建分别核对 272 和 311 个参数张量。两种图的权重文件彼此独立，摘要、清单和执行程序
与各自的实测记录一致。对同一提示词 `The capital of France is` 流式生成 12 个 token，
每个模型的两份输出逐字节相同。再以 SmolLM2 验证 `--bundle-runtime`，
单目录仅保留一份权重，原生生成输出与双入口构建一致。

MuxRT 图构建器 89 项测试通过。AxonMill 9e2cc81 在 Transformers 5.19.0 环境中
运行 478 项测试，420 项通过，58 项跳过。5.25.1 环境下 5 项导出测试通过，
旧实验路径中仍有 5 项缓存裁剪测试使用该版本已不接受的正数参数。
本次只验收离线构建和交付，发布决策仍沿用下方双基线结果。

## 原始前向图与自回归精简包验收

2026-12-21，MuxRT 7ae3a710 与 AxonMill 6856004 的[双基线验收](../replays/evidence/graph-checkpoint/forward-suite/)未通过。
两个模型各 384 题的 Torch Export 与 ONNX 答案一致，峰值显存均低于两个对照。
12 组解码速度为对照的 78.8% 至 94.1%。512 token 首次响应均慢于 vLLM，
两个模型也各丢失一道 SGLang 答对的题。继续优先处理通用增量执行路径和整图数值一致性。

AxonMill 000fd84 的精简包独立复算得到相同报告，也已从本地权重构建原生目录，
在移出 Python 构建环境后流式生成 12 个 token。未生成正式发布目录。

## 提示输入与 KV 分页解耦

MuxRT 在每个预填充块内一次提交提示 ID，保留原有的 KV 分页和生成反馈路径。
AxonMill bac3374 区分新旧执行器的 GPU 记录。
[两模型四组交叉测试](../replays/evidence/graph-checkpoint/prompt-input/)中，512 Token
提示输入提交从 32 次降到 1 次。17 种输入长度的边界检查结果一致。
长输入首 Token 仅有小幅变化，短输入有波动，未解决解码差距。

## 自动优化后双模型、双基线验收

2026-12-21，AxonMill 0fdd6a5 重新验证两组内部选择，并绑定外部实测部署。
[完整记录](../replays/evidence/graph-checkpoint/auto-tune-suite/)显示两组图来源的
答案一致，显存峰值低于两个对照引擎。两模型在三个长度的解码均未达标，
512 Token 首 Token 均落后于 vLLM，相比 SGLang 均有答对题目丢失。
本轮不发布。优先检查跨模型共享的解码路径、长提示处理和 BF16 数值一致性。

## 单会话自动选计划与原生交付

AxonMill e882219 的 `--auto-tune` 负责生成测速输入、规划工作区和选择方案。
MuxRT 负责在目标 GPU 上执行两种图来源的候选计划，并在部署目录里独立生成文本。
[实测和可回放的策略](../replays/evidence/graph-checkpoint/auto-tune/)覆盖 6 个计划、
2 个图来源、3 种输入长度。所选计划与初始计划的生成序列和记录的候选分数一致。
本项验证内部自动选择，外部双基线验收仍独立执行。

## 自回归预填充预算

AxonMill 2d6b920 可通过 `--prefill-rows auto --max-session-mib 128` 让 MuxRT
检查各候选计划的会话工作区，离线选出预算内最大的候选块。默认仍为 128 行。
[四组 BF16 实测](../replays/evidence/graph-checkpoint/prefill-budget/)中，
512 Token 的首 Token 耗时降低约 11%～34%，工作区增加，后续解码基本持平。
本次比较只覆盖引擎内部两种配置，发布仍需通过双基线验收。

## 分段提示的连续历史写入

2026-12-21，AxonMill 3d64819 提供可选的 `--coalesce-rows`。MuxRT 在装载时检查存储布局，
执行器保留会话容量、事务回滚和混合写入约束。RTX 5060 Ti 上用 SmolLM2 和 Qwen3
分别导入 Torch 与 ONNX，[同一执行器的配对测量](../replays/evidence/graph-checkpoint/prompt-resume/)
显示上限设为 128 时，续传 21 和 111 行各减少一次预填充，续传至首 Token 的中位耗时
分别降低 44%～48% 和 22%～31%。已对齐和长续传不改变分块，耗时有波动。
四组部署的 16 个生成 ID 一致。额外的流式测试通过 36 项提示检查并拒绝 18 项异常输入。
默认未启用合并。普通完整提示、解码和双引擎发布仍需独立验收。

## 首 Token 独立检查与冻结题目复验

2026-12-21，MuxRT 和 AxonMill 042a3ae 在 RTX 5060 Ti 上完成
[双入口选型和选型后复验](../replays/evidence/graph-checkpoint/prompt-checks/)。
每种模型分别测量 6 种计划。16 条独立提示的首 Token 与计时样本的前八名分数均与原始计划一致。
SmolLM2 选择组合改写，Qwen3 的替代方案首词计时未过筛，沿用原始计划。
两种模型各 384 题，原始计划与选中计划双入口的答案逐项相同，也与上轮对照保存的原生答案相同。
本轮没有重跑外部引擎。此前未通过的发布判定仍然有效。

## 原生文本连续请求

2026-12-21，RTX 5060 Ti 上用 AxonMill c40cde5 构建 SmolLM2 和 Qwen3 的
Torch Export 与 ONNX 部署。每个部署使用 `generate --reuse` 连续请求六次，
交替发送英文和带换行的中文提示，预算分别为 12、6 和默认 16，重复两轮。
每次收到响应后再发送下一条，24 次文本均与独立进程逐字节一致。
原生文本宿主测试 12 项通过。此项验证请求隔离，未重测外部基准。

## 双引擎验收与原生目录交付

2026-12-21，AxonMill c40cde5 接通[通过验收后的原生目录打包](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/graph-runtime.md#deliver-a-measured-decoder-after-qualification)。
42 项测试通过。成功发布分支使用合成基准样例验证。用上一轮两份真实双引擎报告重新执行
带打包参数的验收，均返回 1，决策与原记录逐字节相同，未创建发布目录。

单独验证打包和迁移时，直接调用暂存函数，使用容量 128 的真实部署与本地文件摘要。
移走原安装，在 RTX 5060 Ti 上分别运行 SmolLM2 和 Qwen3 的两种导入包。
四个临时目录各启动两次，提示词为 `The capital of France is`，同一模型输出逐字节相同。
移除策略文件、设备探测程序或权重均导致检查失败。暂存测试不证明外部基准通过。

## 图改写与缓存布局联合验收

2026-12-21，[两种 BF16 拓扑的双引擎对照](../replays/evidence/graph-checkpoint/joint-history/)。
MuxRT 2219f3da 执行 AxonMill 6d1a15e 选出的计划。两组都选择组合改写与连续历史存储，
但三个长度的解码均低于 vLLM 和 SGLang。512 token 首次交付均慢于 vLLM。
Qwen3 为 86/384，两个对照均为 87/384。SmolLM2 为 44/384，与 SGLang 总数持平，
仍丢失部分对照答对的题目。独立复算拒绝两组发布，继续保持 BF16 主线。

## 多会话自回归执行计划

2026-12-21，AxonMill af1de2e 与 MuxRT 支持双输出计划参与并发选型。
[同宽实测](../replays/evidence/graph-checkpoint/batched-plans/)覆盖两种 BF16 拓扑、
Torch Export 与 ONNX。四会话下两类节点在预填充和解码阶段均可合批。
诊断分数与生成结果一致，错误请求未影响其他会话。四组整批耗时中仅一组有明显改善，
继续显式启用。尚未证明单会话解码或外部对标达标。

## 源码入口与原生推理隔离

2026-12-21，AxonMill 8f1e582 的 `python3 -m axonmill decoder-v1` 分别读取
SmolLM2-135M-Instruct 和 Qwen3-0.6B。沿用本地 decoder-memory-27138b8 的原生宿主和
工作进程，替换安装目录里的图构建器 Python 模块。使用容量 640、预填充上限 512、
16 步流式窗口、紧凑诊断和权重审计，两份回执中的优化器 SHA-256 均与独立发行文件一致。

移走 libexec/muxrt-graph，设置 PATH=/nonexistent，分别执行四份部署的
`muxrt run`。输入 [1, 2, 3]，每个模型的 Torch Export 与 ONNX 包返回相同的
8 个 token。构建器 87 项测试通过，含自定义 CUDA 库。该检查只覆盖交付与执行边界。

## 显存受限时的自回归选型

2026-12-21，[两组 BF16 双图实测](../replays/evidence/graph-checkpoint/measured-workspace/)。
AxonMill 可在候选评测前压缩临时空间，MuxRT 按选定计划执行。两组生成序列均与原配置一致，
进程显存峰值分别降低 32 和 160 MiB。短提示首 token 延迟最多增加约 2.5%，保留为可选项。
本次未重新对标外部引擎，发布结论不变。

## 自动选型后的双引擎验收

2026-12-21，[从内部选型到外部验收](../replays/evidence/graph-checkpoint/measured-qualification/)。
同一份 Qwen3-0.6B 双图制品通过来源、执行计划、权重、运行时、设备及选型复算检查。
AxonMill 173762d 选出 combined，c6875c3 复算原始记录后拒绝发布。
两种导入均答对 86/384 题，vLLM 和 SGLang 均答对 87 题。
三个长度的解码均落后，512 token 首 token 延迟也高于两个对照。
128 token 对 SGLang 的汇总首 token 速度比为 1.026，但其中一个启动顺序未达标。

## 自回归候选计划批量构建

2026-12-21，AxonMill 173762d 与 MuxRT [批量构建实测](../replays/evidence/graph-checkpoint/trial-staging/)。
两种拓扑、两个图入口上，四个候选共用一份私有权重，逐个导入和整组导入的制品一致。
旧流程在写入之后去重，新流程在构建阶段避免重复写入。SmolLM2 自动选型、策略复算和
移走交付目录后的原生生成均通过。使用测量选型时须配套支持 `--stage-plans` 的构建器。

## 从产品中移除 Transformers eager 解码入口

2026-12-21，删除 `llm.transformers` 产品注册、插件清单和失去调用方的 `unit_module`。
历史工作进程与打包工具仅留在 `tests/fixtures/transformers/`。原有模型包自带工作进程。
原生产品入口见[自回归运行目录](graph-runtime.md#build-a-runnable-decoder-directory)。

- `tests.boundaries.layers` 通过 5 项检查，包括运行时和构建器的离线依赖边界。
- `tests.plugins.transformers_package`、`tests.plugins.transformers_sampling` 和
  `tests.harness.transformers_chat` 通过。后者在 RTX 5060 Ti 上使用 SmolLM2-135M-Instruct，
  验证贪心、固定种子、不同种子和字符串停止。原生文本续写不提供这些完整聊天语义。
- 使用 AxonMill b3b50af、已安装的原生运行时和构建器分别构建 ONNX 与 Torch Export 包。
  同一检查点核验 272 个参数，容量 128、连续执行 16 轮，提示词 `The capital of France is`
  的 12 token 续写文本逐字节相同。ONNX 包权重及清单与迁移前的单目录预览一致。
  此项验证制品兼容性，不包含外部性能对照。

## 自回归独立运行目录

2026-12-21，AxonMill b3b50af 与 MuxRT 本机 decoder-runtime、decoder-builder 预览包
通过[独立目录构建](graph-runtime.md#build-a-runnable-decoder-directory)。RTX 5060 Ti 上，
SmolLM2-135M-Instruct 和 Qwen3-0.6B 分别核验 272 和 311 个参数张量。
移动输出目录和原安装后，运行 `.github/scripts/smoke-decoder-bundle.sh DIRECTORY`，
仅保留随包 bin 目录作为 PATH，两个模型均完成两次独立启动，首词均为 Paris，
每个模型两次输出逐字节一致。测试覆盖同机迁移和功能，跨设备兼容性与发布基准仍待验证。

## 自回归分阶段执行

2026-12-21，AxonMill a9bf0e1 和 MuxRT 已支持 Torch Export 与 ONNX 分阶段执行计划。
[双模型测试与复算](../replays/evidence/graph-checkpoint/phase-providers/)中，仅预填充使用
cuBLAS 的方案在每个模型的 24 条请求上均复现默认输出，但共享权重布局影响解码。
512 token 输入时，SmolLM2 和 Qwen3 的后续 15 token 用时分别增加约 34% 和 40%。
保留原生默认方案。发布仍以同条件下对 vLLM 和 SGLang 的质量与性能验收为准。

## 自回归整图执行后端对照

2026-12-21，AxonMill 8b8dcaf 与 MuxRT 在同一 CUDA 工作进程中比较原生计划和三种可选的
cuBLAS 13 布局。[双图实测与复算命令](../replays/evidence/graph-checkpoint/linear-providers/)。
两种模型都保留默认计划。独立的 512 token 计时中，委托所有未融合线性层后，
SmolLM2 和 Qwen3 首 token 速度比分别为 1.179 和 1.088，解码速度比仅 0.770 和 0.976。
两者显存峰值均多 12 MiB，24 条生成序列中各有 4 条和 6 条变化。
不以首 token 收益抵消解码和输出差异。未复测外部基准。

## 两种自回归拓扑的双基准验收

2026-12-21，[同一安装包与两套 BF16 权重的复验](../replays/evidence/graph-checkpoint/bf16-suite/)未达发布标准。
两种图逐题结果一致。Qwen3 为 86/384，两家参考均为 87/384。SmolLM2 为 44/384，
vLLM 为 43/384，SGLang 为 44/384，仍有参考答对而本机答错的题目。只在同一模型内比较准确率。
所有输入长度的解码吞吐均落后，两种模型的 512 token 首个输出均慢于 vLLM。
六次有效的独立 GPU 采样中，解码阶段的步间间隙占比低于 0.02%，未计客户端交接。
以跨图执行效率和数值一致性作为下一轮优先项，继续暂缓 FP4 和扩散。

## 固定会话数的批量选择

2026-12-21，AxonMill 在构建时调用 MuxRT 已安装的测量与校验接口。
[两组 BF16 记录](../replays/evidence/graph-checkpoint/fixed-width-build/)均固定 4 个会话，对比每步处理 1、2、4 个请求。
两组均选 4，SmolLM2 与 Qwen3 相对宽度 1 的最低中位加速比分别为 2.63 和 2.96。
Torch 和 ONNX 分别加载后复跑，两组短请求输出均匹配。未复测外部基准，发布结论不变。

## 固定流式策略下的整图选择

2026-12-21，AxonMill 3b65cec 在同一套部署参数下测量 Torch 和 ONNX 两份图，
MuxRT 逐项校验设备、执行器、权重、逻辑图和流式策略。[两组原始记录](../replays/evidence/graph-checkpoint/paired-plan-selection/)
均可离线复算。SmolLM2 默认计划换为组合计划，留出集首 token 和解码最低速度比分别为 1.054 和 1.079。
Qwen3 已启用同类优化，连续历史方案的首 token 变慢，保留原计划。未重测外部基准。

## BF16 双基准复验

2026-12-21，MuxRT 455bd7d1 与 AxonMill 86ac8aa 的[原生采样复验](../replays/evidence/graph-checkpoint/native-probe-bf16/)未达发布要求。
AxonMill ec3e5c7 的独立工具复现两份部署的 311 项参数核对。Torch 和 ONNX 的答案一致，
均为 86/384，vLLM 与 SGLang 均为 87/384。三档输入的解码吞吐落后约 6% 至 14%，
512 token 首个输出也落后。实测显存峰值为 1634 MiB。拒绝发布，未产生正式交付目录。
两种图与上轮逐题结果一致，不能由权重核对推断中间张量数值一致。优先检查共享的
BF16 执行语义和整步解码开销。继续暂缓 FP4 与扩散。

## 图测量复用 CUDA 设备插件

2026-12-21，移除图构建包对回放目录的打包依赖，安装版测量、图路由对照与双引擎基准
共用原生设备探测器。旧版 Python NVML 采样仅留给独立的历史回放工具。
设备插件按 UUID 确认设备，复用已有进程枚举并按字节报告显存。调度端的 MiB 口径保持不变。

在无 replays 目录的源码副本中构建并验证两个自回归安装包。RTX 5060 Ti 上，
SmolLM2-135M-Instruct 常驻时连续 100 次与旧采样对照均为 538968064 字节。
用 AxonMill 86ac8aa 和[已有面板](../replays/evidence/graph-checkpoint/stream-profiles/decoder/)
对照 Torch 与 ONNX 的 16 步和单步策略，每项重复 7 次，两次对照共 16 组记录均为 514 MiB。
复算选中原 16 步策略，选中包可生成文本。另用 graph_baseline.run 对比两入口各 6 个
16 token 续写，输出相同。174 项图构建与回放单测通过。未重测 vLLM 或 SGLang。

## 直接流式续写

2026-12-21，[同一执行器的主机对照](../replays/evidence/graph-checkpoint/input-turns/)
覆盖两种导出格式、三档输入长度。192 个计时请求全部复现基准存档中的 MuxRT 输出。
合并输入与后续执行后，生成后 15 个 token 的中位耗时下降约 0.6% 至 0.8%。
首 token 耗时略高。此项没有重新对标外部引擎。新版主机搭配旧执行器、实测执行器
和单独编译的安装包执行器均通过两种格式的 16 token 续写对照。

## 自回归生成提前结束

2026-12-21，在 RTX 5060 Ti 上用 AxonMill 2cdac43 导出 Torch 和 ONNX 两份图，
容量 128，预填充块 16，生成上限 32。分别用空停止列表与检查点 EOS 运行同一条算术问答。
SmolLM2-135M-Instruct 的执行步数从 33 降为 12，Qwen3-0.6B 从 33 降为 9。
两入口均返回截至首个 EOS 的相同序列，与固定长度输出前缀一致。原生文本命令不显示 EOS。
启用停止判断会逐步读取生成结果。此处仅验证提前结束，未测端到端加速。

## 自回归双来源校验与单份交付

2026-12-21，MuxRT 2dd6adf9 和 AxonMill 2cdac43 已通过[独立安装包对照](../replays/evidence/graph-checkpoint/single-deployment/)。
SmolLM2 和 Qwen3 的单份部署文件总量约为双包的一半，运行文件和文本输出一致。
保留双包执行验收。此项只减少交付占用，未验证吞吐或准确率提升。

## 原生自回归文本续写

2026-12-21，MuxRT 4ae64871 和 AxonMill 36f05bc 的[独立运行时验证](../replays/evidence/graph-checkpoint/native-text/)。
SmolLM2 和 Qwen3 的中英文输入经过 Torch 和 ONNX 制品后，文本续写均与原始 token 序列解码一致。
错误分词器被拒绝。当前只验证原始文本续写，部分中文输出不正确，未改变外部发布结论。

## 本地检查点到独立原生运行时

2026-12-21，MuxRT c9990421 与 AxonMill e15b3c6 完成[两种架构的安装包验证](../replays/evidence/graph-checkpoint/checkpoint-pair/)。
自回归构建包已移除图像模型提供方。SmolLM2-135M-Instruct 和 Qwen3-0.6B 分别从本地检查点
一次生成 ONNX 和 Torch 两份独立部署。每种架构的两份权重审计一致，17 步生成及重算通过。
单独安装运行时，六条不同长度请求在两种入口的调度和直接执行结果一致。此项不代表外部性能达标。

## 自回归调度配置对照

2026-12-21，[两组相同计算图的双基准结果](../replays/evidence/graph-checkpoint/stream-comparison/)经 AxonMill 29dff77 复算。
答题与生成序列在两种配置间完全一致。均未达到 BF16 发布线，保留默认配置，结束本轮绑核实验。
MuxRT da8b2ceb 已通过两种配置的原生复验。性能测量使用此前的 2df3df1c，不能据此归因于新的选核算法。
下一轮以跨架构的完整导入、部署、推理和并发验收为主。

## 自回归 BF16 发布验收未通过

2026-12-21，MuxRT 7eefb64e 与 AxonMill a6527d5 完成[双入口部署与双基准复测](../replays/evidence/graph-checkpoint/paired-stream/)。
构建时写入单会话执行策略，两个入口的 17 步生成、分段续写和逐步重算一致。
在 RTX 5060 Ti 上，Qwen3-0.6B 两个入口均答对 86/384，vLLM 和 SGLang 均为 87/384。
512 token 输入的首 token 和所有测试长度的 decode 都落后于两套基准。未生成发布包。
优先排查跨入口共有的数值偏差、长输入首 token 耗时及逐步执行开销。暂缓 FP4 和扩散。

## 自回归双入口共用规划结果

2026-12-21，AxonMill b77d08f 与 MuxRT 原生制品完成[双向复验](../replays/evidence/graph-checkpoint/decoder-pair/)。
真实 BF16 检查点以 ONNX 先规划，两个入口各通过 311 个参数审计。标准 SDPA 测试图以 Torch 先规划，
通过 3 个会话槽、每步 2 个请求的并发验证。两组均检查分段输入、生成续写、逐步重算与重复请求。
改变单个权重后配对失败且无输出残留。外部性能和准确率仍按原有独立门槛验收。

## 滑动窗口的宿主页记录回收

2026-12-21，[长会话验证](../replays/evidence/graph-checkpoint/window-metadata/)
覆盖按需分页与环形缓存。131072 个位置、129 行窗口下，前 1024 行之后最大单次
宿主分配为 64 字节。设备页目录仍按容量预留，快照仍能延后回收。
Torch 和 ONNX 的窗口、环形和共享分数回归均通过。AxonMill f2e7a5e
复核 6 个部署包的全部历史组、每序列字节数与恢复方式。
完整历史对照未显示稳定加速，外部发布结论不变。

## 标准因果 SDPA 双入口

2026-12-21，RTX 5060 Ti，AxonMill b02e367。[联合检查](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#导入标准因果-sdpa)
使用 4 个查询头和 2 个 KV 头的静态 BF16 测试图，未新增原生算子或模型适配器。
两种来源分别通过无计划完整前向，再共用一份增量计划。单会话权重、清单、执行文件逐字节一致。
3 和 33 个输入 token 分别生成 33 和 8 个 token，逐步 ID 与 Torch 完整前缀一致，
logits 最大绝对误差均为 0.0078125。SDK 与服务覆盖跨页续写、增量交付和非法请求后重试。
3 个会话槽下实际达到每步 2 个请求，取消补位后并发续写与隔离执行一致。
既有 check_generation 的双入口追加与重算各覆盖 141 个位置，最大绝对误差均为 0。
本项验证接入与执行正确性，未更新外部质量和速度对照。

## 自回归解码分段重放

2026-12-21，BF16 单会话下，两种导入格式在两轮交叉测试中的 192 次响应均与冻结的
原生输出一致。[分段重放实验](../replays/evidence/graph-checkpoint/decode-replay/)
在三种输入长度上都使解码吞吐下降约 2%，开发线保留原执行方式。
AxonMill f263599 复算[已有外部对照](../replays/evidence/graph-checkpoint/deployed-stream/)
仍未通过，尚不具备发布条件。

## 自回归逐 token 增量交付

2026-12-21，在 RTX 5060 Ti 上对两种 BF16 拓扑分别验证 Torch 与 ONNX 导入。
[实测及复现命令](../replays/evidence/graph-checkpoint/stream-delta/)记录每次续写一个 token、
共生成 256 个 token 的场景。增量输出与完整生成逐项相同。SmolLM2 和 Qwen3 的响应字节数
分别减少 92.14% 和 89.37%，延迟未稳定下降，默认保留累计返回。原生 SDK 与服务均验证
跨页续写，服务另验证非法续写后重试。原有外部基线报告经 AxonMill 1e4ad8e 复算仍未通过。

## 仅用轻量包的联合验收

2026-12-21，检查点匹配与制品打包移出聊天模块。轻量宿主和图构建器完成
[固定与反馈计划复验](../replays/evidence/graph-checkpoint/graph-only/)，
两种前端均通过，常驻合计分别为 1,410 与 1,378 MiB。构建器仍需任务对应的原生工作进程。
SD 1.5 VAE 仅验证两种来源导入的 21 个解码块与清单一致。以上未覆盖外部性能对标。

## 轻量宿主上的双入口混合服务

2026-12-21，使用 MuxRT b270e94a 的三个独立归档及 AxonMill fdb13d6，
在 RTX 5060 Ti 上复验 [SmolLM2 与 DDPM 的联合部署](../replays/evidence/graph-checkpoint/isolated-runtime/)。
完整版只用于制品准备，扩散检查点转换仍需配套插件。轻量宿主独立执行单任务和同卡混合服务。
固定计划和自适应计划各覆盖 ONNX、torch.export，每组四对请求，合计 16 对均交错执行，
生成 token 和图像摘要与独立对照一致。每组两进程的常驻显存合计分别为 1,410 和 1,378 MiB，
组内前后读数不变，退出后确认释放。未测通用引擎速度和任务准确率。

## 图导入与原生任务适配器解耦

2026-12-21，默认构建和开启 native-chat 的宿主均通过图构建器安装测试。轻量包使用
a26ef09a 的默认宿主和独立 CUDA 探测程序。本机 Linux x86_64 测试压缩包 3,491,668 字节，
不含模型插件、权重或图构建器。图构建器单独打包，导入时仍需 Python 和对应前端。

在 RTX 5060 Ti 上按[安装包复测步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#使用安装包)分别导入
torch.export 和独立构造的 ONNX BF16 线性层加 ReLU。删除测试导出文件和测试构建目录，
使用不含 Python 的 PATH、独立冷缓存和轻量宿主执行 run 与 stream。四组输出的形状及各
32 个值与 Torch 参考完全一致。这是部署独立性检查，未验证真实负载下的性能门槛。

## 单会话解码的候选分数校验

2026-12-21，RTX 5060 Ti 上的 [双入口复测](../replays/evidence/graph-checkpoint/ranked-scores/)
覆盖两种 BF16 模型、ONNX 和 torch.export。三种执行计划在 1,224 个预测位置的前八名及分数
均与各自对照一致。只改动第八名分数的负例被 AxonMill 55766ad 淘汰。
本项只比较 MuxRT 内部计划，发布仍需独立验证任务准确率和外部引擎性能。

## 不覆盖部署配置的双参考验收

2026-12-21，在 RTX 5060 Ti 上以 MuxRT 1999e52d 原生宿主和工作进程、AxonMill 979aa68
复测 Qwen3-0.6B BF16。两个前端生成的部署均设置 16 步上限、继承 CPU 范围。
性能和质量测试均移除启动参数覆盖。[原始报告和离线复算](../replays/evidence/graph-checkpoint/deployed-stream/README.md)
显示两份包逐题一致，均为 86/384，vLLM 和 SGLang 各为 87/384。
峰值显存 1634 MiB，两个参考分别为 1762 和 2358 MiB。分别核算启动顺序后，
128 和 512 token 的首词、三档解码均未通过。最差首词与解码比值分别为 0.853 和 0.859。
优化器拒绝发布，未创建发布目录。独立程序直接读取压缩证据的结果与未压缩输入一致。

## 同一基础图的多计划检查

2026-12-21，AxonMill db2cd94 和安装版 MuxRT 通过[分组检查与发布复验](../replays/evidence/graph-checkpoint/plan-groups/README.md)。
5 份计划逐项与分组检查返回完全相同的报告。ONNX 总耗时中位数从 635.8 ms 降到 158.6 ms，
Torch 从 630.7 ms 降到 161.6 ms。每种方式各测两次，交换执行顺序，仅作离线构建诊断。
原生检查会拒绝无效的中间候选。静态候选按组检查，自适应搜索沿用已验证的观测。
相同预算下两种来源的历史选择、状态回退和原生执行输出一致。外部推理性能和准确率仍须独立验收。

## Torch 和 ONNX 共用权重读取路径

2026-12-21，移除 Python 图构建器的整份可变权重副本，命令行、直接调用和手工图共用一个 Graph。
[对照 f666d39c 的原始记录与命令](../replays/evidence/graph-checkpoint/weight-readers/README.md)
覆盖 483 个节点、269,038,208 字节的同一组权重。三种来源分别与旧版逐文件核对，部署文件摘要全部相同。
跨来源的执行清单、权重和工作进程一致，来源映射允许不同。
直接导入并计算摘要的峰值 RSS 中位数，Torch 从 1212.8 降至 957.6 MiB，外置 ONNX 从 317.3 降至 60.6 MiB。
内嵌 ONNX 和已采用分块写入的命令行变化较小。以上结果仅适用于构建阶段。

RTX 5060 Ti 上执行 builders.graph 的 check、check_prefix、check_generation 和
replays.benchmarks 的 graph_window、graph_ring，后四项使用 AxonMill a16e489 的 prefix.py。
双入口前向、增量、重算、窗口和环形历史验证通过。故意改写掩码并更新摘要后，原生检查仍会拒绝非法计划。

## 直接流的物理核复核

2026-12-21，在 RTX 5060 Ti 上用同一迭代图分别从 ONNX 和 Torch 导入。
[安装版原始记录和复算方法](../replays/evidence/graph-checkpoint/stream-profiles/README.md#physical-core-verification)
覆盖筛选、独立复测和正反启动顺序。8 次 pair 运行都在同插槽的两个不同物理核上。
将第二份报告中一条记录的两个核心改成相同编号，AxonMill a16e489 拒绝选优。
旧报告仍可单独复算。该测试仅验证部署配置和内部对照，通用引擎发布验收仍待完成。

## 实测直接流配置随部署交付

2026-12-21，AxonMill caefd9c 和 MuxRT 安装版对同一图的连续步数和 CPU 放置进行联合选优。
[两类负载和原始结果](../replays/evidence/graph-checkpoint/stream-profiles/README.md)均可用独立优化器复算。
小型矩阵迭代图选择最多 16 步并使用两个物理核心，留出集最低速度比 1.086。
解码器保留默认设置，因为两种候选的首 token 都变慢。单会话配置不影响共享服务调度。
原生 CLI、Rust SDK、可选 Python 目录工具和策略校验均已验证。尚未通过通用引擎发布验收。

## 单会话连续步统一完成检查

2026-12-21，CUDA 图工作进程在单请求直接流内按命令检查完成状态。迭代矩阵、逐行输出、
按长度路由和常驻组共用这一边界。调度预算、逐步调试和多会话批处理仍逐步执行。
AxonMill 565c4db 在发布迭代图的原生替换区域前，将原图、候选图的连续步结果与原图单步结果比对。

[实测与复算](../replays/evidence/graph-checkpoint/command-fence/README.md)覆盖两种前端、两种启动顺序、
普通图和自定义区域。固定 CPU 亲和性后，16 至 33 步的小型矩阵图耗时中位数之比为 1.197 至 1.558，
单步为 0.971 至 1.006。不能据此判断完整扩散模型、解码吞吐或外部发布达标。

## 统一图回放的进程管理与双入口选优

2026-12-21，安装版测量、批量回放、流式验收和质量对照共用二进制逐行读取与进程退出检查。
每条回复有完整行时限，未完成的行、多余输出、退出失败和显存采样异常均不能用于验收。
图构建与回放共 156 项测试通过，包含原生动态行检查。AxonMill 49464d3 的相关测试 43 项通过。

[安装版双入口测量](../replays/evidence/decoder-verification/selection/README.md)中，使用
`--min-speedup 1` 允许性能持平。较小工作区计划在留出集的首 token 与后续 16 token
最差比值分别为 0.954 和 0.966，两种前端均保留原计划。这项内部选优不改变外部引擎验收结论。

## 双前端独立验收

2026-12-21，MuxRT 复核两份权重、计划和选优摘要，在原生启动前再次核对工作进程、清单与权重。
AxonMill 29d083a 的独立解码器检查与混合服务检查共用同一套双入口判定。
[固定计划、反馈和外部策略](../replays/evidence/decoder-verification/README.md)均通过冷启动、重复、分段输入和续写检查。
外部策略将计划工作区从 4,136,704 字节降至 1,602,304 字节。尚需单独通过质量、显存和速度对照。

## 执行阶段复用临时存储，在最后一次读取后移交状态

2026-12-21，原生执行计划、Torch 和 ONNX 图回归通过。AxonMill eebf18a 校验两个前端的设备和计划摘要。
64、256 组状态的宿主测试中，每步耗时中位数分别下降约 28%、33%。单组差异很小。
[双前端对照记录](../replays/evidence/graph-checkpoint/phase-handles/README.md)显示新旧工作进程输出一致，峰值显存相同，首 token 与解码均未稳定加速。发布条件仍未满足。

## 外部验收与部署选择使用同一设备和计划身份

2026-12-21，MuxRT 记录设备队列摘要和物理计划摘要，采集前后复核环境与制品。
AxonMill d466549 对外部验收通过的部署同时写出 graph-decoder-v1 策略。
合成测试通过独立优化器和安装版选择命令，分别替换权重、清单、工作进程或压低预算均被拒绝。
旧报告仍可复算。MuxRT 154 项、AxonMill 124 项相关测试通过。

Qwen3-0.6B BF16 两份真实部署的身份与选择接口一致。两个前端各答对 86/384，
vLLM 与 SGLang 各为 87/384。三档解码均未达标，最差启动顺序的首 token 与
解码比值分别为 0.849 和 0.854。双对照拒绝发布。
[原始数据与复算](../replays/evidence/graph-checkpoint/device-bound/README.md)。

## 安装版图测量与独立优化器

2026-12-21，修复图构建器归档漏装 libraries.py 和 bindings.py 的问题。
静态图、增量解码、并发解码和动态矩阵测量统一到安装版 `import --graph --measure`。
移除回放目录中原有的并发协议实现，源码入口复用安装版代码。读取响应、核对批量输出和
NVML 采样各保留一份实现。AxonMill 46017bb 默认经命令行使用安装版，也支持外部测量回调。

正式打包脚本与隔离安装测试通过。AxonMill 在无法导入 MuxRT 源码的临时目录中，
用 Torch 和 ONNX 独立构建并测量四类候选。错误自定义算子在计时前被拒绝。
八份原始报告复算出四份与归档逐字节相同的策略。MuxRT 153 项、AxonMill 119 项相关测试通过。
[实测与复算](../replays/evidence/graph-checkpoint/installed-measurement/README.md)仅验证交付路径，
外部 BF16 性能和准确率仍未达标。

## 完整历史的可选连续布局

2026-12-21，AxonMill 34c240f 提供可组合的连续布局变换，MuxRT 在同一预留上限内
按行直接读取完整历史，有限窗口仍按原计划回收。默认按需分页。原生测试覆盖跨页回滚、
旧视图边界、分配次数、会话计费与形状复用。MuxRT 81 项、AxonMill 117 项相关测试通过。

在 RTX 5060 Ti 上，Torch 与 ONNX 分别导入 SmolLM2-135M-Instruct 和 Qwen3-0.6B。
两种布局的回放输出一致。各模型 24 组解码比值的中位数为 1.018 和 1.008，
留出集最小值为 0.989 和 0.998。首 token 也有回退，两份策略均保留分页布局。
[原始计时、参数和独立复算](../replays/evidence/graph-checkpoint/history-layout/README.md)。
这次内部比较不改变外部发布结论。

## 独立复算与算子库槽位核对

2026-12-21，AxonMill 3fd786c 的独立工具在临时目录直接读取 8 组压缩报告，
复算的策略与归档逐字节一致。覆盖 region-competition、library-slots、mixed-regions、
scheduler-binding、matrix-batching、iterations 和 plan-competition 的两个检查点。
MuxRT 选择图部署时核对全部算子库槽位。AxonMill 116 项、MuxRT 81 项相关测试通过，
含未声明库拒绝和 CUDA 自定义算子样例。[离线复算命令](../replays/evidence/graph-checkpoint/plan-competition/README.md#offline-replay)。
此次复算复用已有计时，不改变性能和准确率结论。
## 批量检查图计划与跨前端选优

2026-12-21，AxonMill 99f23c8 负责提出和筛选候选，MuxRT 对同一权重批量检查计划。
Torch 与 ONNX 导入的两个检查点均选中组合方案。容量 160 的内部留出集首 token
和解码均快于原计划。容量 640 的 Qwen3-0.6B BF16 外部对照未通过，两个前端均答对
86/384，vLLM、SGLang 各为 87/384。三个输入长度的解码均慢于两个基线，
长输入首 token 也有回退。未生成发布包。
[原始记录与离线复算](../replays/evidence/graph-checkpoint/plan-competition/README.md)

## 直接流的预测 ID 合并校验

2026-12-21，MuxRT 与 AxonMill 9db4891 完成[同部署替换执行器及双引擎复验](../replays/evidence/graph-checkpoint/prediction-window/README.md)。
在同为 16 步上限时，小图 96 token 请求中位数由 1.64～1.87 ms 降至 0.90～0.97 ms。
20 组非有限值均在交付结果前被拒绝。Qwen3-0.6B 的 Decode 未获得一致提升。
同卡 BF16 对照下 MuxRT 峰值 1634 MiB，低于 vLLM 的 1762 MiB 和 SGLang 的 2358 MiB。
128、512 token 的首 token 延迟和三档 Decode 仍落后。384 题中双入口各答对 86 题，
两套参考引擎各答对 87 题。未通过发布检查，保留默认单步。

## 同图多原生库的选择与部署

2026-12-21，MuxRT 与 AxonMill 2d34852 完成[双库回放](../replays/evidence/graph-checkpoint/library-slots/README.md)。
Torch 和 ONNX 直接绑定以及从单库基础包追加第二个库得到相同的部署文件。
错误候选被拒绝，正确候选在本次小图测试中通过 1.03 门槛。移走源包与构建库后，
独立包的 3 组留出结果与 PyTorch 一致。缺库和库顺序错误均被拒绝。此记录不覆盖通用引擎性能。

## 保留原生调用并优化前后子图

2026-12-21，MuxRT 与 AxonMill f05b8de 完成[混合图回放](../replays/evidence/graph-checkpoint/mixed-regions/README.md)。
Torch 和 ONNX 入口在同一原生调用前后各替换一段标准子图。错误实现未进入计时，
有效候选的最低加速比为筛选 1.004、留出 1.024，低于 1.03，保留原部署。
移走源部署及构建库后，独立包的 3 组留出输出仍与 PyTorch 相同。当前只支持同一库内的组合。

## 直接保留图中自定义调用

2026-12-21，AxonMill 6e666bf 与 MuxRT 完成[原始 Torch、ONNX 图直接绑定](../replays/evidence/graph-checkpoint/direct-bindings/README.md)。
无需源算子分解规则，两种入口的 18 次 CUDA 输出均与 PyTorch 一致。另一路先分解再替换，
得到的原生包与直接路径逐文件相同。错误实现通过了形状检查，但被离线输出对照拒绝。
验证范围为同形纯函数 BF16 矩阵，未测试性能或带状态算子。

## 直接流的有界连续执行

2026-12-21，MuxRT 与 AxonMill b58491a 完成[单会话连续步数对照](../replays/evidence/graph-checkpoint/stream-turns/README.md)。
Torch 和 ONNX 入口在 16、128、512 token 三档均缩短了首 token 后 15 个 token 的耗时，
输出不变，峰值均为 1634 MiB。首 token 收益不稳定，保留单步默认值。两种入口在 384 题中均答对 86 题，
vLLM 和 SGLang 均答对 87 题，三档 Decode 仍落后于两个引擎，未发布。

## 同一 BF16 生成部署对照 vLLM 和 SGLang

2026-12-21，AxonMill 0d88c13 和 MuxRT 完成[同卡双入口、双参考引擎对照](../replays/evidence/graph-checkpoint/dual-reference/README.md)。
Qwen3-0.6B 的 311 个参数经核对，Torch 与 ONNX 部署逐文件相同。384 题两种入口分别答对 86 题，
vLLM 0.35.0 和 SGLang 1.0.0 均答对 87 题。显存峰值低于两者，512 token 的首 token 延迟及全部三档
Decode 吞吐未达标。独立发布工具返回 1，拒绝产生发布目录。该路径的 BF16 发布条件尚未满足。

## 动态矩阵自定义调用的离线分解与部署范围

2026-12-21，AxonMill dedcf50 对显式注册的自定义调用执行离线分解，保留 Torch 和 ONNX 的行数范围。
MuxRT 构建器拒绝扩大部署范围。两种来源在标准图和原生替换图上分别生成相同的包，
[36 个 CUDA 输出](../replays/evidence/graph-checkpoint/dynamic-custom-import/README.md)均匹配 PyTorch。
该结果仅覆盖已提供等价实现的自定义调用。

## 有界迭代与原生子图替换

2026-12-21，MuxRT 按会话管理同形 BF16 矩阵的轮间状态，AxonMill 339dae7 校验替换前后的状态声明和结果，并按相同轮数评估批宽。
[Torch 与 ONNX 回放](../replays/evidence/graph-checkpoint/iterations/README.md)中四种部署的 24 个结果与 PyTorch 完全一致。双会话方案未通过延迟和 P95 门槛，保留单会话。通用引擎对标仍需独立验证。

## 动态行跨请求合批与实测回退

2026-12-21，AxonMill 3772222 在 [Torch、ONNX 双入口评测](../replays/evidence/graph-checkpoint/matrix-batching/README.md)
中比较 1、2、4 个会话。小矩阵的宽批方案延迟和 P95 均退化，发布单会话部署。
独立 CUDA 轨迹显示 4 个不同长度请求共享逐点计算，其中 3 个共享投影，12 行请求独立投影。
原生子图替换前后输出与 Torch 一致。该测试未覆盖有状态自定义算子。

## 有界动态行与原生子图

2026-12-21，AxonMill 5bec31e 与 MuxRT 在 [Torch 和 ONNX 双入口](../replays/evidence/graph-checkpoint/dynamic-rows/README.md)
验证了 BF16 矩阵首维 1 至 8 行的动态执行。原图和自定义算子替换图的 36 次响应均与
参考一致。缓存键包含实际行数。越界、残行、区间内部不支持的原生调用和行轴转置均被拒绝。
本项不覆盖有状态自定义算子和多维动态形状。

## 原生服务自动读取合批调度器

2026-12-21，AxonMill 0e7318f 与新版宿主通过 [双入口部署验证](../replays/evidence/graph-checkpoint/scheduler-binding/README.md)。
部署文件保存调度器，选择命令校验文件摘要。取消两个调度环境变量后，
原生 run 的 16 条请求和 serve 的一条请求均匹配对照。显式冲突在启动前被拒绝。
未绑定调度器的旧部署保留环境变量覆盖与默认行为。

## 增量解码自动构建与发布

2026-12-21，AxonMill d563b76 在 [Torch 和 ONNX 双入口](../replays/evidence/graph-checkpoint/decoder-competition/README.md)
完成单会话续写和多请求合批两种发布。前者保留 32 行分块，后者选中双会话。
独立逐条生成和发布后的原协议回放都与实测对照一致。两份策略可由归档报告独立复算。
这里只验证 MuxRT 内部对照，未覆盖外部引擎的发布门槛。

## 同一子图的多库竞争与单份部署

2026-12-21，AxonMill c75f138 在 [双入口 CUDA 验证](../replays/evidence/graph-checkpoint/region-competition/README.md)
中剔除输出错误的实现。两个合格库均未满足筛选组 1.03 倍门槛，保留原图。
删除临时候选后，安装版 MuxRT 独立校验最终目录，留出组输出与两个原始部署一致。

## 自动识别静态原生子图

2026-12-21，AxonMill 2275ffd 使用同一个离线提供方从 Torch 和 ONNX 归一图
自动定位两个区域。[安装版复验](../replays/evidence/graph-checkpoint/native-regions/README.md)
的区域边界和输出摘要与手写方案相同。MuxRT 只接收具体区域与显式指定的库，
独立检查依赖和存活值。测试覆盖非连续区域、相邻调用以及跨区域引用隐藏值的拒绝。

## 多请求解码的调度与批宽选择

2026-12-21，AxonMill 7b5b1cc 在 [Torch 与 ONNX 回放](../replays/evidence/graph-checkpoint/burst-selection/README.md)
中选中双会话。相对 MuxRT 单会话，留出组最小整批吞吐比为 1.453，
请求完成时间 P95 至少下降 33%，生成 ID 一致。四会话因采样显存峰值增加被拒绝。
该结果只覆盖同时到达的请求，通用引擎对照仍需独立验收。

## 增量解码多候选的分阶段测量和设备校验

2026-12-21，AxonMill 0e70eeb 使用 [Torch 与 ONNX 实测](../replays/evidence/graph-checkpoint/decoder-variants/README.md)
在三种提示分块中保留 32 行原计划。两次运行均检查首个 token 和续写 16 个 token，
两种候选的会话预留更低，延迟未达替换门槛。输出一致，采样峰值均为 514 MiB。
实际部署入口拒绝预算不足和清单变更。此项只对比 MuxRT 内部计划。

## 静态原生图候选按硬件实测选择

2026-12-21，AxonMill 68e84c4 与 MuxRT 的 [联合复验](../replays/evidence/graph-checkpoint/region-selection/README.md)
比较原图、替换一个区域和替换两个区域。独立运行同一组制品时，两区域方案的最差留出速度比分别为
1.019 和 1.080，未在两轮均达到本实验的 1.03 替换门槛，联合策略保留原图。
设备摘要或共享库变化后本机选择失败。此项验证选择机制，未对比通用推理引擎。

## 原生 CUDA 子图与标准节点混合执行

2026-12-21，AxonMill 87b5da7 生成区域提案并复验，MuxRT 构建器校验边界和文件身份，
CUDA 图工作进程管理共享库，张量执行器管理输入输出与生命周期。
[安装包结果](../replays/evidence/graph-checkpoint/native-regions/README.md)显示，
Torch 和 ONNX 两种入口均用外部库替换两个区域并保留末端标准节点，三组输出与原图一致。
错误 ABI、输入数量、未注册调用和数值错误的反例均未发布。21 项构建器测试通过。
新版工作进程的常规生成追加和回放各前端各 6 例、141 个位置，最大误差均为 0。
原生扩展本身仅覆盖静态前向图，尚未对比推理引擎性能。

## 两种图入口共用离线算子注册接口

2026-12-21，AxonMill c308091 使用同一提供方转换两份包含两处自定义调用的图。
[安装包对照](../replays/evidence/graph-checkpoint/custom-import/README.md)中，工作进程、
非空 BF16 权重、部署清单的摘要逐项一致。每种入口的 run 和 stream --reuse 各验证三组输入。
ONNX 逐个核对调用结果，后续乘零掩盖错误的反例也被拒绝。此项未测量性能。

## 自定义 Torch 调用的离线转换

2026-12-21，AxonMill 0a2e1f1 的外部规则将测试图里的 `demo::square` 展开为乘法，
以 torch.square 为参考。错误规则及重复注册均被拒绝。memory 安装包导入转换后的图，
在 CUDA 上通过 run 和 stream --reuse 分别执行三组 2×4 BF16 输入，结果与参考一致。
该验证覆盖静态单输出样例，未加载第三方原生内核。

## 组合策略与固定计划联合验收

2026-12-21，[安装包对照](../replays/evidence/pipeline-mixed/README.md)使用 AxonMill 5235692。
两种图入口均选择组合后的生成计划和原始扩散计划，分别完成四组交错请求。
输出与固定方案一致，合计常驻显存均为 1378 MiB。交换程序顺序、篡改候选摘要均被拒绝。

## 缓存计划在执行前检查分页写入范围

2026-12-21，版本 `eca8ad4d` 运行新增的 [跨请求回归](../tests/fixtures/execution_plan/paged_rows.cpp)
时，在页内位置 3 追加两行会先启动前序节点，再报告越界。修改后，页宽 4、容量 7 的缓存计划
在位置 3、6、7 均提前拒绝两行写入，启动计数和存活字节数不变。位置 3 和 6 可重试单行。
ASan 和 UBSan 下通过 paged_rows、profiles、recurrent_input、incremental。
重建 CUDA worker 后，check_generation 的 Torch 和 ONNX 追加、回放各覆盖 6 例、141 个位置，最大误差均为 0。

另用 AxonMill `ec07082` 的 decoder-v1 和本机配套图导入器验证两种前端。
一条路线由两个外部程序依次写入和移除临时标记，另一条返回 null 跳过。
各前端选中完整路线，生成 33 和 1 个 token 的两例最大误差均为 0。
该检查只验证组合接口和部署，未测量相对通用引擎的性能。

## 私有张量历史移除重复页索引

2026-12-21，对照版本 `bd5d4f02`。执行器的 [PagedRow](../src/platform/native/include/muxrt/tensor_pages.hpp)
取消每组私有历史的空闲页列表和恒等映射。实际页记录按需增长，同一存储只接受一个待提交写入。
共享物理池的 PageTable 保留。设备目录、页大小和会话额度不变。
[主机和 CUDA 记录](../replays/evidence/graph-checkpoint/page-history/README.md)显示，
容量 131072 行的单行历史，主机标量 new 请求总量从 491932 降到 384 字节。
追加 512 行时，分配次数从 1070 降到 556。该数据不代表 GPU 显存。
ASan 和 UBSan 下通过 paged_rows、blocks、native_pages/pages、incremental、profiles 和 recurrent_input。
CUDA 生成复验中，Torch 和 ONNX 的追加和回放路径分别覆盖 6 例、141 个位置，最大误差均为 0。
AxonMill 对两组不同输入和各自反向顺序核验通过，未观察到可重复的端到端加速。

## 实测筛选拒绝两份未达标的图制品

2026-12-21，AxonMill `2e389e3` 的独立工具用原始答题和计时记录复算，外部选择器只能看到合格候选。
[固定方案与外部方案对照](../replays/evidence/graph-checkpoint/decoder-promotion/README.md)使用同一检查点和设备。
固定方案的计划摘要与上轮候选中的初始计划一致。两种方案的 384 个预测逐项一致，均比 vLLM 少答对一道。
固定方案在 128 和 512 词元输入下首词更快，两种方案的解码均未通过，未发布任何候选。
性能回放新增部署入口核对，确保实际启动的是接受审计的包和 worker。

## 安装包图制品首次双入口外部策略对照未通过

2026-12-21，RTX 5060 Ti，MuxRT memory 发行包，AxonMill `024cb23`。
图导入回归和图性能回放迁移至 `muxrt stream --reuse`，删除了依赖源码树 SDK 示例的启动分支和重复计划解析。
独立 SDK 示例仍用于图以外的接口测试。新记录的 sdk_sha256 指向执行流式会话的主程序。
[双入口记录和复验方法](../replays/evidence/graph-checkpoint/external-frontends/README.md)覆盖同一 BF16 检查点、
两次独立权重审计、两种启动顺序以及每个入口正反两轮的 384 道题。两入口部署清单、工作进程、权重一致。
外部显存策略选择的制品答对 86 道，vLLM 答对 87 道，丢失 2 道、增加 1 道。
峰值较低，但长输入首词和所有长度的解码未达标。检查点服务的校准结果不计入此项。

## 外部策略和固定方案的混合服务复验

2026-12-21，RTX 5060 Ti，MuxRT memory 安装包和图构建包，AxonMill `c9812cf`。
[固定与外部策略原始记录](../replays/evidence/external-mixed/README.md)覆盖 Torch 和 ONNX。
外部程序对两种任务各提供三个候选，解码器采用第三个，去噪器保留原方案。
两种格式分别完成四对交错请求、输入续传、生成续传和复用，输出与固定方案一致。
工作进程常驻合计均为 1,378 MiB，已观察到释放。本项未测通用引擎吞吐或峰值显存。

## BF16 校准后的两组分阶段对照通过

2026-12-21，RTX 5060 Ti，MuxRT `8a4179a8`。宿主按实测耗时与常驻额度选布局，不读取模型名称。
可选的 [prefer_memory](first-chat.md#optional-layout-calibration) 在满足阶段和期限条件后，
优先选择完成时间距最快值不超过指定比例的最小常驻布局。默认策略保持不变。

[原始记录和复验命令](../replays/evidence/calibrated-stages/README.md)覆盖 Qwen3-0.6B、BF16、四路并发和两种进程顺序。
此前优先首输出的校准在 vLLM 反向顺序下超出对照 76 MiB。新策略使用相同的 2% 校准容差，发布门槛仍为持平。
冻结部署并更换全部 32 个提示后，相对 vLLM 输入提升 34.19% / 48.71%，Decode 提升 10.52% / 8.06%。
相对 SGLang 输入提升 49.48% / 51.73%，Decode 提升 8.62% / 5.03%。采样峰值均较低。
双方各答对 18/32，正确集合一致，分别有一道错误答案在 EOS 前出现差异。
同日使用相同安装包和校准策略复验第二种架构，见[联合记录](../replays/evidence/calibrated-stages/README.md#second-architecture-and-prior-answers)。
SmolLM2-1.7B-Instruct 在首组请求中相对两套基线的 Prefill 至少提升 11.51%，Decode 至少提升 14.96%，
两种预算下均保留历史对照答对的所有请求。第二种架构没有独立的新留出集。
这些结果仅覆盖已校准的检查点服务，未验证默认安装、外部图优化器的性能或 FP4。
同日重新运行 [SGLang 多模态注册表检查](../replays/evidence/sglang/README.md)，两个结果与原始记录逐字节相同。
指定 Omni 和扩散检查点仍无对应原生入口，未计入通过项。

## 独立规划工具与替换验证

2026-12-21，主包和图构建包来自 MuxRT `5f323fc2`，离线工具来自 AxonMill `9604be0`。
联合验收移除了仓库内规划脚本路径、算法模块名、候选参数和手工拼装的重复导入流程。
[新接口](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#独立优化器接口)以单文件工具为输入，固定方案与反馈搜索共用检查后的部署流程。
[两轮混合服务和替换试验](../replays/evidence/portable-optimizer/README.md)保留了新旧部署对照。
两个前端每轮各完成 4 对交错请求，进程常驻显存合计均为 1,378 MiB。
另用独立脚本在同一宿主重放冻结的解码计划，两种格式的单独执行结果与固定方案相同。
本次替换只覆盖解码器，未引入第二个独立的优化算法。

## 安装包与独立搜索方案联合复验

2026-12-21，RTX 5060 Ti，MuxRT 主包及图构建包来自同一提交 `0fc3891b`，AxonMill `35baa1d`。
[固定方案](../replays/evidence/feedback/fixed.json)和[反馈搜索](../replays/evidence/feedback/adaptive.json)
分别通过 ONNX 和 Torch 两个入口，每个入口完成 4 对文本与图像交错请求，覆盖流式输入续传、生成续传和复用。
离线阶段由 AxonMill 选择方案，原生运行阶段的 PATH 仅含宿主与 CUDA 探测程序。
解码器每会话工作区从 4,136,704 降至 2,447,104 字节，扩散保留原方案。
两组进程常驻显存均为 1,378 MiB，验证的 token 和 RGB 摘要一致。
[首次试验](../replays/evidence/feedback/diagnostic/without-incumbent.json)漏掉已有扩散方案，常驻显存为 1,410 MiB，
[当时的固定对照](../replays/evidence/feedback/diagnostic/first-fixed.json)为 1,378 MiB。保留两份旧记录供诊断。
本项验证部署选择与运行结果，未测吞吐，也未覆盖 SGLang-Omni 或 SGLang Diffusion。[复验命令](native-comparison.md#offline-search-control)。

## 安装包分阶段验收未通过

2026-12-21，RTX 5060 Ti，Qwen3-0.6B BF16，四路并发，[两种启动顺序的记录](../replays/evidence/installed-stages/summary.json)。
相对 SGLang 1.0.0，首 token 输入吞吐提升 72.67% / 59.31%，Decode 提升 6.97% / 5.82%。
相对 vLLM 0.35.0，输入提升 81.36% / 65.54%，Decode 下降 4.68% / 3.72%，端到端下降 2.80% / 2.23%。
各组均答对 17/32，EOS 前输出一致，MuxRT 采样显存峰值均较低。
vLLM 初测峰值 2232 MiB 超过旧上限 2060 MiB，保留在 diagnostic/over-budget。
后续双方上限均为 2304 MiB，diagnostic/probe 为补充运行时精度记录前的试跑。
SGLang 组双方上限均为 6144 MiB。[复验说明](native-comparison.md#installed-bf16-stage-check)。
本项仅覆盖原生文本路径，SGLang-Omni 和 SGLang Diffusion 仍需独立验收。

## 加载后封闭的 CUDA 固定池

2026-12-21，RTX 5060 Ti，MuxRT `9752aa63` 对应的主包和图导入器 `pool`，AxonMill `af4370a`。
[公共设备插件](model-packages.md)允许加载期间完成全部分配的执行器选择 LoadOnly。
`python3 -m tests.plugins.native_cuda_workspace` 在真实 CUDA 上检查空池拒绝、封闭后禁止新增分配、
零工作区调用、默认池隔离和动态池在压力下的回退。

[混合服务回执](../replays/evidence/graph-checkpoint/release-parity/pool/media.json)显示语音和扩散启用封闭模式，
文本与 Omni 仍使用动态池。语音固定池物理分配 160 MiB，进程就绪占用 288 MiB，
加上仍保留的 315 MiB 等于独占额度 603 MiB。扩散池物理分配 2528 MiB，进程就绪占用
2656 MiB，独占额度 2980 MiB。节省的物理显存没有再次分配给其他实例。

[五对交替进程的常驻复算](../replays/evidence/graph-checkpoint/release-parity/pool/resident.json)
按 20 ms 采样，取五次进程组峰值的中位数。`check_archive.py --require-pass` 通过。

| 负载 | MuxRT | 对照 | 峰值 MiB（MuxRT / 对照） | 质量 |
| --- | ---: | ---: | ---: | --- |
| FP16 语音，11 秒 | 13.46 ms | faster-whisper 18.19 ms | 290 / 300 | 双方每次词错率均为 0 |
| BF16 文本，256 输入、128 输出 | 380.92 ms | vLLM 458.13 ms | 2318 / 12510 | 双方每次均答对 5/5 |

与上次同协议回放相比，语音峰值下降 96 MiB。
[双入口回放](../replays/evidence/graph-checkpoint/release-parity/pool/graph.json)通过续传和交错执行检查。
本次通过范围为上述常驻负载及功能回归。独立的预填充和解码、SGLang、SGLang-Omni 与
SGLang Diffusion 等条件对照仍需逐项验收。

## 同一发布包的常驻对照和离线复核

2026-12-21，RTX 5060 Ti，主包和图导入器从 MuxRT `e946a203` 打包，测试版本 `gate`，
AxonMill `af4370a`。按[对照协议](native-comparison.md)运行五对交替进程，逐进程测量三次常驻请求。
[原始记录和复算结果](../replays/evidence/graph-checkpoint/release-parity/bound/resident.json)
中的峰值为每进程组按 20 ms 采样所得峰值的中位数。

| 负载 | MuxRT | 对照 | 峰值 MiB（MuxRT / 对照） | 质量 | 判定 |
| --- | ---: | ---: | ---: | --- | --- |
| BF16 文本，256 输入、128 输出 | 378.29 ms | vLLM 458.32 ms | 2318 / 12510 | 双方每次均答对 5/5 | 常驻通过 |
| FP16 语音，11 秒 | 13.51 ms | faster-whisper 18.15 ms | 386 / 300 | 双方每次词错率均为 0 | 显存未通过 |

[图回放](../replays/evidence/graph-checkpoint/release-parity/bound/graph.json)通过双入口的常驻续传与交错调度。
[原生媒体回放](../replays/evidence/graph-checkpoint/release-parity/bound/media.json)包含输入文件、
三组扩散结果与两组混合服务输出。插件摘要和检查点清单来自同一主包。
对照数据绑定具体设备与各自的测量环境，历史缺失绑定的记录仅可用于诊断。
`check_archive.py --require-pass` 复算后因语音显存超标返回 1。
文本常驻总时间不能代替分阶段对照。SGLang 系列的等条件比较仍待完成。

## 扩散图复用离线策略接口

2026-12-21，RTX 5060 Ti，MuxRT `090cd6ac` 测试包 `plan-api`，AxonMill `af4370a`。
按 AxonMill 的 `docs/strategies.md` 执行外部生成器与选择器示例。
[策略回放](../replays/evidence/graph-checkpoint/release-parity/denoiser-strategies/choices.json)
分别从 ONNX 和 Torch 导入基础包和两种候选。两个候选均预留两个会话，每槽 27 MiB，
基础包为每槽 31 MiB。内存策略在平局时保留首项，另一个选择器取末项。
两者的物理节点数分别为 225 和 228，跨前端同方案清单摘要一致。
ONNX 入口将总会话预算降至 53 MiB 时拒绝两种候选，未生成部署目录。

六份部署各处理五次请求，逐请求比较原始 RGB 字节，全部相同。
[同版本整包回归](../replays/evidence/graph-checkpoint/release-parity/denoiser-strategies/graph.json)
使用相同扩散图文件，五个输出摘要与策略回放一致。两个图入口都通过混合调度与常驻续传检查。
这里仅验收策略交接、会话预留和固定输入的输出一致性，未测跨引擎速度或显存峰值。

## 外部候选生成与选优策略

2026-12-21，RTX 5060 Ti，MuxRT `a6494594` 测试包 `graph-selection`，AxonMill `e6fd465`。
按 AxonMill 的 `docs/strategies.md` 把两个生成函数和一个选择函数放在仓库外。
对同一权重的 ONNX 和 Torch 导出分别运行两种策略。
[四次原生执行](../replays/evidence/graph-checkpoint/release-parity/strategies/plans.json)
均输出相同的四个 ID，同一策略跨前端的清单摘要相同。优先原计划时检查到每槽工作区
4,136,704 字节，最小工作区策略选中 1,602,304 字节的候选。此数值是计划的工作区大小，未测进程峰值。

对[同一份交替请求回放](../replays/evidence/graph-checkpoint/release-parity/strategies/batch.json)，
AxonMill 的[速度策略](../replays/evidence/graph-checkpoint/release-parity/strategies/speed.json)
和[显存策略](../replays/evidence/graph-checkpoint/release-parity/strategies/memory.json)
分别选择批宽 2 和 1。安装版 `import --graph --select` 以 64 MiB 会话上限分别定位到对应部署。
两者使用原有协议，MuxRT 没有加载策略代码。此项只验证策略替换和交接，不判定外部引擎性能。

## 图策略选包和回放共用原生设备探测器

2026-12-21，RTX 5060 Ti，测试包 `native-probe`，AxonMill `1691ef3`。
在 PATH 中无 `nvidia-smi` 的条件下，[安装包回放](../replays/evidence/graph-checkpoint/release-parity/native-probe/graph.json)
通过 AxonMill 的 `check_mixed_graphs --require-stream`。ONNX 和 Torch 各完成四组文本与图像交错请求、
常驻流式续传和退出释放检查。两组常驻进程采样均为 1378 MiB。

AxonMill 对[同图批宽 1 和 2 的实测](../replays/evidence/graph-checkpoint/release-parity/native-probe/batch.json)
执行 `select_batch --max-session-mib 64`，两次生成的[策略](../replays/evidence/graph-checkpoint/release-parity/native-probe/policy.json)
逐字节一致。MuxRT 在候选顺序颠倒、本地会话预算降至 8 MiB 后仍选中批宽 2。
预算降至 7 MiB 或改写硬件标识时拒绝选包。会话预算仅覆盖会话预留。
这里比较的是同一引擎的两个部署方案，跨引擎性能与质量仍需独立验收。

## 发布包内的常驻 SDK 与分块续传

2026-12-21，RTX 5060 Ti，MuxRT 主包和图构建器测试版本 `auto-history`，AxonMill `1691ef3`。
主包只含原生运行入口。独立 SDK 示例与 `muxrt stream` 共用 JSONL 读写逻辑。
两个入口按会话复用同一执行器，多计划目录必须显式选定计划。共享服务仍使用 `run` 或 `serve`。

[解压后回放](../replays/evidence/graph-checkpoint/release-parity/stream/graph.json)中，
ONNX 和 Torch 各自先经共享服务运行两次，再用同一个常驻 SDK 进程完成生成续传、提示续传和完整请求。
每次收到中间回执后才发送下一块。两种入口各保留五条回执，AxonMill 使用
`check_mixed_graphs --require-stream` 核对位置、顺序和完整 ID。
各入口另完成四组文本与图像交错请求，观察到退出时资源释放。

[同一归档的自动计划回放](../replays/evidence/graph-checkpoint/release-parity/stream/fork.json)
覆盖增量执行与非因果回退，两种格式的参考误差均为零。
两份报告中的主程序和图 worker 摘要一致。运行目录只需主程序、探测器和生成的模型包，
无需另行编译 SDK 示例。此次验证功能与发布包边界，未重测外部引擎基线。

## 固定原生执行器后接入共享分数的双分支图

2026-12-21，RTX 5060 Ti，MuxRT `1f6eb909`，AxonMill `c60918f`。
验证程序只提供 BF16 前向、权重和测试输入。
两个分支共享分数矩阵，各自使用不同掩码和值投影，汇合后再和输入相乘。
两种导出格式通过相同的 MuxRT 安装目录和原生 worker，未增加插件和算子。
AxonMill 根据实际掩码与原生检查结果生成计划。运行时将主程序、CUDA 探测器和
Rust SDK 复制到独立目录，PATH 只保留该目录。分别经共享服务与 SDK 运行。

| 输入图 | 工作区字节 | 会话预留 | 实际路径 |
|---|---:|---:|---|
| 1057 行、128 列，完整历史对照 | 1,107,968 | 2 MiB | 1 MiB 上限拒绝发布该包，放宽后作为数值对照 |
| 同一图，自动选择 | 311,296 | 1 MiB | 增量追加，保留两个分支需要的 5 行与 21 行，共享部分保留 21 行 |
| 97 行、32 列，一个分支允许未来输入 | 69,632 | 1 MiB | 完整重算，报告不满足因果条件的节点 |

[实测报告](../replays/evidence/graph-checkpoint/history-choice/fork.json)包含程序摘要、计划和权重摘要、输入长度与回退原因。
两个入口在每种图上的计划相同，所有输出相对 PyTorch BF16 参考的最大绝对误差为零。
因果图覆盖跨页、满容量以及随后短请求。工作区减少 71.9%，尚未测量整进程显存峰值和通用引擎吞吐。
测试使用独立构建的原生程序及按安装布局放置的构建器，发行归档仍需另验。

## 阶段计划缓存与状态布局

2026-12-21，以 `b35c5292` 为对照。使用同一份 [CPU 基准](../replays/benchmarks/phase_lookup.cpp)
和两版头文件，g++ -O3，绑定 CPU 2，每轮 20000 次命中，ABBA 重复三次。
[原始记录](../replays/evidence/graph-checkpoint/phase-bank/lookup.json)中每版六轮中位数如下。

| 已提交状态数 | 顺序分配，旧 → 新（ns） | 逆序访问，旧 → 新（ns） |
|---|---:|---:|
| 1 | 37.4 → 25.5 | 38.1 → 25.6 |
| 61 | 457.6 → 250.4 | 445.2 → 369.0 |
| 129 | 959.6 → 469.8 | 936.9 → 785.8 |

别名计费、同布局异地址、空状态、步长、类型及淘汰检查通过。
RTX 5060 Ti 上，[双入口生成回放](../replays/evidence/graph-checkpoint/phase-bank/generation.txt)的增量与重算路径
各覆盖六组请求和 141 个位置，参考 logits 最大绝对误差为零。
[DDPM 五次回放](../replays/evidence/graph-checkpoint/phase-bank/dd.json)与本机已有对照 worker 的 RGB 逐字节相同。

另用 AxonMill `05412c2` 的贪心计划固定同一 ONNX 解码器、权重和部署清单，交换两版 worker。
[正序](../replays/evidence/graph-checkpoint/phase-bank/forward.json)与[逆序](../replays/evidence/graph-checkpoint/phase-bank/reverse.json)
各测 4、8、16 token 输入，每个长度 24 对样本。
[独立复算](../replays/evidence/graph-checkpoint/phase-bank/compare.json)验证输出与分数一致。
预填充速度比为 0.9817–1.0391，解码为 0.9958–1.0145。两阶段均无稳定端到端加速。
本次仅验证阶段查找开销下降，外部引擎对照仍需单独完成。

## 双向启动顺序复算

2026-12-21，AxonMill `05412c2` 与 MuxRT 从三组历史 ABBA 样本独立复算。
每组按输入长度和启动顺序分别取八次请求的中位数。下表为输入 128 token 时
vLLM 耗时除以 MuxRT 耗时，达到 1 即通过该项。首 token 延迟用作预填充的近似指标。

| 原始样本 | 首 token，MuxRT 先启动 | 首 token，vLLM 先启动 | 解码，MuxRT 先启动 | 解码，vLLM 先启动 | 复算报告 |
|---|---:|---:|---:|---:|---|
| [prefill-sweep](../replays/evidence/graph-checkpoint/prefill-sweep/abba-512.json) | 1.0840 | 0.8956 | 0.8731 | 0.8730 | [未通过](../replays/evidence/graph-checkpoint/release-parity/orders/prefill-sweep.json) |
| [quality-gate](../replays/evidence/graph-checkpoint/quality-gate/abba.json) | 0.9501 | 1.0013 | 0.9268 | 0.9210 | [未通过](../replays/evidence/graph-checkpoint/release-parity/orders/quality-gate.json) |
| [parallel-quality](../replays/evidence/graph-checkpoint/parallel-quality/abba.json) | 0.5910 | 0.6064 | 0.8769 | 0.8753 | [未通过](../replays/evidence/graph-checkpoint/release-parity/orders/parallel-quality.json) |

两项目在三个长度、两个顺序、两个阶段的 36 项比值上相符。
三组均有解码退化及准确率缺口。这次只复算历史数据，当前安装包仍需实测。

## 标准 Torch 图迁移与安装回放

2026-12-21，历史双入口回放中的两份 Torch 归档依赖私有算子注册。
AxonMill `907b1ee` 离线迁移后，原版 PyTorch 独立进程可以直接加载并执行。
[迁移记录](../replays/evidence/graph-checkpoint/release-parity/standard-torch/migration.json)
中解码器、分组归一化解码器和去噪器在保存的示例上均与重建的参考计算完全一致。
对应 ONNX 图与 Torch 图的规范化节点逐项相同，分别为 483、507、185 个节点。

[新安装包回放](../replays/evidence/graph-checkpoint/release-parity/standard-torch/graph.json)
覆盖第一种解码器与去噪器。两个入口各完成四组交错请求，常驻显存均为 1378 MiB。
与上次安装回放相比，解码器权重、计划、部署清单和输出保持一致，扩散计划和五次图像输出也一致。
分组归一化解码器只做了 CPU 验证。本次未测通用引擎性能基线。

## 同一安装包的多任务验收

2026-12-21，MuxRT `a696c04b` 干净源码，AxonMill `2f20b41`，RTX 5060 Ti。
主包和图导入器通过各自的安装检查。[双入口与混合调度](../replays/evidence/graph-checkpoint/release-parity/installed/graph.json)
覆盖图解码与 DDPM。另行解压同一主包运行[原生文件和多模型回放](../replays/evidence/graph-checkpoint/release-parity/installed/media.json)，
用途为检查现有原生插件。Omni、Whisper 和 SD 1.5 在这里直接使用检查点，未验证它们的通用图导入。

- Omni 识别红色 PNG，转写四秒音频，在蓝色 JPEG 与音频联合输入中识别出蓝色和人声。
  Whisper 对独立、分帧和重复录音返回一致的完整转写，静音帧为空。
- 三张 SD 1.5 图像相对固定 Diffusers 样本的最低 PSNR 为 45.55 dB，最低 SSIM 为 0.9980。
  SD、语音和文本共同运行时，图像与本次单独运行的像素摘要一致。另一组为 Omni、语音和文本。
- [常驻回放](../replays/evidence/graph-checkpoint/release-parity/installed/resident.json)在两个引擎间交替启动五对进程，
  每进程预热后测量三次，先取进程内中位数，再取五次中位数。显存为每 20 ms 采样所得进程组峰值的中位数。

| 负载 | MuxRT 常驻耗时 | 对照常驻耗时 | 峰值 MiB（MuxRT / 对照） | 质量 | 本项判定 |
|---|---:|---:|---:|---|---|
| Qwen3-0.6B BF16，输入 256，生成 128 | 440.68 ms | vLLM 0.35.0，457.86 ms | 1892 / 12510 | 每轮双方 5/5 | 整请求通过 |
| Whisper-tiny FP16，11 秒录音 | 13.57 ms | faster-whisper 1.2.1，17.87 ms | 386 / 300 | 每轮双方词错率 0 | 显存未通过 |

vLLM 采用 0.80 的显存利用率配置，峰值包含预留缓存。这里的文本性能来自原生检查点插件和同源码 SDK，
不能归因于 AxonMill 图计划，也不能替代单独的 Prefill 和 Decode 验收。ASR 高出 86 MiB，
[严格复算](native-comparison.md#reproduce-the-installed-archive-comparisons)返回 1。**整体暂不发布**。
仍需完成分阶段对照、SGLang 系列基线和长时压力验证。

## 同一设备上的图任务交错执行

2026-12-21，在 RTX 5060 Ti 上从 MuxRT `bd304fc8` 干净源码构建主包与导入器，使用 AxonMill
`2f20b41` 复核[安装包回放](../replays/evidence/graph-checkpoint/release-parity/mixed.json)。
每个前端独立启动一个服务实例，预热后用两个客户端同时发起请求，轮换提交顺序。

| 前端 | 交错完成 | 文本与图像对照 | 两个进程的回放前后显存 | 服务退出 |
|---|---:|---|---|---|
| ONNX | 4/4 对 | 一致 | 514 → 514、864 → 864 MiB | 两个 PID 均离开 GPU 进程列表 |
| Torch Export | 4/4 对 | 一致 | 514 → 514、864 → 864 MiB | 两个 PID 均离开 GPU 进程列表 |

每对含 4 个文本生成轮次和 7 个扩散轮次。两个任务的首尾轮次区间交叠，轮次互不重复。
按部署清单摘要核对实际解析的包，逐对比较独立运行的 token 与 RGB 摘要。显存仅在预热结束和
全部请求结束时采样，未测量峰值。这里验证了正常退出后的进程释放，未覆盖强制中断和长时间压力。
[联合命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#从两个归档复验)仅验证功能。其他任务与匹配基线的整机比较仍待验。

## 安装包跨任务回放

2026-12-21，使用 MuxRT `77bfb167` 的干净源码和 AxonMill `1fb307b`。在 RTX 5060 Ti 上构建
Linux 主包与图导入器，通过各自的打包冒烟检查，再从两个归档解压到同一空目录。
[联合记录](../replays/evidence/graph-checkpoint/release-parity/archives.json)包含归档和模型导出摘要。

- BF16 解码器分别从标准 ONNX 和 Torch 导入并生成计划。两条路径的部署清单、权重和计划一致，首次和重复调用结果一致。
- FP32 DDPM CIFAR-10 的两个基础包与两个计划包分别完成五个请求。相同请求输出逐字节一致，四组不同输入产生四张不同图像。计划将物理节点从 240 减到 214，声明的会话预算从 31 降到 9 MiB。这是预算值，未测量显存峰值。
- 成功和校验和错误两种退出路径均未留下临时工作目录。原有私有域 ONNX 被拒绝，复验使用标准 opset 23 导出。
- [联合命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#从两个归档复验)覆盖顺序运行，尚未验证多任务共享设备争用、其他任务或通用引擎性能。未发布此验证版本。

## 双项目发布验收

2026-12-21 更新。按[发布主线](development-plan.md#发布主线)接受同条件持平。先前报告保留当时阈值。
MuxRT 的流式验收按启动顺序分别检查预填充、解码吞吐与显存。AxonMill `1fb307b`
对每个输入长度分别检查首词耗时、后续生成速率和独立的质量结果。两种检查不互相替代。

| 验收范围 | 当前结论 |
|---|---|
| [双入口安装目录回放](../replays/evidence/graph-checkpoint/release-parity/smoke.json) | 通过。现有 Linux 主程序搭配本轮重新构建的 CUDA worker 和当前导入器。标准 ONNX 与 Torch 导出文件分别导入、交给 AxonMill 生成计划、再打包。权重、计划和清单摘要一致。独立缓存下各调用两次，均生成相同的四个 token。 |
| [已有 BF16 单流数据按新规则复算](../replays/evidence/graph-checkpoint/release-parity/parity.json) | 未通过。沿用[历史部署](../replays/evidence/graph-checkpoint/prefill-sweep/answers.json)，正确数 86/384 对 87/384。128 和 512 token 首词较慢，三个长度的解码均较慢。此结果不能代替当前安装包的计时。 |
| 当前统一发布包 | 待验。尚需用同一版本完成所有声明任务的安装、共享设备资源回收、质量及外部引擎对照。 |

[复验命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#安装目录联合检查)。双入口测试只证明给定导出对能在本机运行且结果一致，
不能单独证明任务准确率、全部拓扑支持或相对通用引擎的性能。

## 投影遍历顺序

2026-12-21，在 RTX 5060 Ti 上固定下节的 Qwen3-0.6B BF16 512 行计划和权重，
对比 `2fd3bdf3` 与本次 CUDA 执行器，使用 AxonMill `a5c7335` 核验。
在八输出布局的四组投影中，当输入至少 3072 维、至少需要 16 个 32 行块且输出面板数可放入网格 Y 时，
让相邻线程块处理同一权重面板的不同输入行。保留原有归约顺序和校准候选槽位。
每个顺序预热 4 对、交替测量 24 对。加速比为旧版首词耗时中位数除以新版中位数。

| token 数 | 正序 | 反序 | 新版胜出 | 独立 GPU 回放中改变的投影总时长 ms |
|---:|---:|---:|---:|---:|
| 16 | 0.9959 | 0.9981 | 24/48 | 未采集 |
| 256 | 0.9991 | 0.9996 | 24/48 | 未采集 |
| 480 | 0.9975 | 1.0013 | 24/48 | 未采集 |
| [481](../replays/evidence/graph-checkpoint/column-grid/result-481.json) | 1.0113 | 1.0165 | 48/48 | 3.096 → 2.812 |
| [511](../replays/evidence/graph-checkpoint/column-grid/result-511.json) | 1.0134 | 1.0205 | 48/48 | 3.182 → 2.837 |
| [512](../replays/evidence/graph-checkpoint/column-grid/result-512.json) | 1.0142 | 1.0227 | 47/48 | 3.180 → 2.838 |

三组 CUPTI 记录中仅 3072→1024 的预填充投影换用 `column_block<4>`。
[独立 CUDA 验证](../replays/evidence/graph-checkpoint/column-grid/verification.txt)逐位对照 375 组八输出形状及尾部哨兵。
两个执行器短输入的完整 logits、六个长度的 17 个生成 ID 和前八项分数一致。
解码加速比为 0.9992–1.0010，全长度预填充和解码均未达到持续提升要求。
本轮为执行器内部比较，未重跑 vLLM 和有标签题集。默认分块仍为 128，发布状态不变。
见[复验步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#投影遍历顺序复验)。

## 预填充分块对照

2026-12-21，MuxRT 执行器基于 `2f792a51`，AxonMill `01f567d`。沿用下节的 RTX 5060 Ti、
Qwen3-0.6B BF16、容量 640 和 vLLM 配置。两份部署均校验 311 个参数及旋转表。

[同进程对照和独立部署汇总](../replays/evidence/graph-checkpoint/prefill-sweep/summary.json)。
固定 512 行上限的包和 83 MiB 会话预算，每个顺序在同一进程内交替给出 64、512 行请求限制。
固定 CPU 3，每个长度预热 4 对，测量 24 对。短输入 17 个位置的完整 logits、各长度的前八项及生成 ID 均一致。
表中为 64 行首词中位耗时除以 512 行首词中位耗时。

| 输入长度 | 分块数变化 | 正序 | 反序 |
|---:|---:|---:|---:|
| 16 | 1 → 1 | 1.001 | 1.000 |
| 65 | 2 → 1 | 1.543 | 1.543 |
| 128 | 2 → 1 | 1.491 | 1.491 |
| 257 | 5 → 1 | 2.178 | 2.185 |
| 512 | 8 → 1 | 2.465 | 2.466 |

后续 16 步的耗时比为 0.9998–1.0090。独立部署的会话预算从 76 增至 83 MiB，不能据此推算显存峰值。
以下为两轮独立 ABBA 对照，vLLM 一列取 512 行方案的配对基线。解码只计首词后的 15 个 token。

| 输入长度 | 64 行首词 ms | 512 行首词 ms | vLLM 首词 ms | 512 行解码 token/s | vLLM 解码 token/s |
|---:|---:|---:|---:|---:|---:|
| 16 | 4.548 | 4.576 | 7.426 | 252.47 | 287.70 |
| 128 | 12.016 | 7.981 | 7.472 | 250.55 | 286.98 |
| 512 | 50.360 | 20.146 | 16.432 | 235.51 | 275.80 |

两种分块生成序列相同，与 vLLM 有 7/24 条不同。[冻结题集判定](../replays/evidence/graph-checkpoint/prefill-sweep/result.json)
中 512 行未融合与融合均答对 86/384，vLLM 答对 87/384。三组逐题结果均与 64 行一致。**拒绝发布，默认仍为 128 行**。

独立 CUPTI 回放中，512 token 预填充的 GPU 时间跨度从 49.210 降至 19.724 ms，投影从 39.723 降至
14.277 ms，注意力从 4.777 降至 3.699 ms。512 行方案后续 16 步解码占用 67.615 ms，其中投影 52.984 ms。
分块同时改变启动次数和内核选择，无法将收益归给单个内核。[复验步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#预填充分块复验)。

## 联合投影的外部基线与分歧复算

2026-12-21，MuxRT 执行器源码 `f63a2e59`，AxonMill `39bcbe7`，RTX 5060 Ti。
同一 Qwen3-0.6B BF16 检查点，逐项核对 311 个参数和派生旋转表。
两份原生包从同一容量 640 的 ONNX 基础图生成，预填充块 64，单会话贪心，
比较未融合与 SiLU 乘法、RMS 旋转和同源投影联合启用。vLLM 0.35.0 使用 BF16 权重、KV 和输出头，
捕获大小 1、16、128、512。双方关闭前缀复用和投机解码，不剪枝、不量化。

**拒绝发布**。[联合判定](../replays/evidence/graph-checkpoint/parallel-quality/result.json)绑定融合包的准确率和性能记录。
[冻结的 384 道题](../replays/evidence/graph-checkpoint/parallel-quality/answers.json)正反序结果一致。
原生两包逐题相同，均答对 86 题，vLLM 答对 87 题。与此前容量相同、预填充块 512 的历史回放相比，
三组各自输出全部一致。两次回放还改变了执行器和融合策略，无法单独归因于块长。

[原始前八项分数](../replays/evidence/graph-checkpoint/parallel-quality/scores.json)覆盖全部 23 道分歧题。
两份原生包在这 23 题上逐项一致。14 题出现最高分并列，MuxRT 5 题，vLLM 9 题。
下表分差为第一名减第二名的原始 logits，另 20 题两边都答错。

| 题号 | 正确选项 | MuxRT 选项及分差 | vLLM 选项及分差 | PyTorch 全前缀 |
| --- | --- | --- | --- | --- |
| 715 | G | A，0 | G，0.125 | A |
| 6828 | B | D，1.25 | B，0 | D |
| 7682 | B | B，0.375 | D，0.25 | D |

[独立 BF16 复算](../replays/evidence/graph-checkpoint/parallel-quality/control.json)使用 PyTorch 2.14.0、Transformers 5.25.1、
eager 注意力、关闭缓存。23 题中与 MuxRT 一致 12 题，与 vLLM 一致 10 题，另 1 题选择第三个答案。
该结果只能排除本次融合改变这些题目的输出，尚未确定首个数值偏差算子。

[ABBA 测量](../replays/evidence/graph-checkpoint/parallel-quality/abba.json)每条生成 16 个 ID，首个 ID 为预填充代理，
解码计其余 15 个。速度比为 vLLM 中位耗时除以 MuxRT 中位耗时。此处固定 64 行以复验前一轮候选。

| 输入 token | MuxRT 首个 ID 毫秒 | 首个 ID 速度比 | MuxRT 解码 token/s | 解码速度比 |
| --- | ---: | ---: | ---: | ---: |
| 16 | 4.59 | 1.425 | 251.90 | 0.875 |
| 128 | 11.91 | 0.592 | 250.88 | 0.876 |
| 512 | 50.30 | 0.317 | 235.07 | 0.854 |

10 ms 采样峰值为 MuxRT 1474 MiB、vLLM 1762 MiB。仅 16 token 首词超过目标。
24 条计时轨迹中 7 条生成结果不同，不能用这些随机输入衡量任务准确率。
[复验步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#联合投影的外部复验)。

## 跨布局联合投影

2026-12-21，AxonMill `a75656e`，RTX 5060 Ti，36 个 SM，CUDA 13，逻辑 CPU 3。
两项验证使用不同容量的 Qwen3-0.6B BF16 制品，分开记录。

- **导入回归**。MuxRT `9e047b1e` 删除 Torch 入口两套重复分派，矩阵操作数数量由公共图层定义。
  两种来源仍分别解析各自的标量参数。对容量 64 的 ONNX、Torch 导出文件重新流式导入，
  [图与权重摘要](../replays/evidence/graph-checkpoint/mixed-projection/imports.json)分别与改动前基础包一致，均为 507 个节点。
- **执行对照**。使用已有容量 528 的基础包，预填充块 64，单会话贪心生成。
  两份计划均保留 56 处 RMS 与旋转位置编码融合，候选另合并 28 对同源投影。
  每阶段 424 个节点减至 396 个，每会话均为 78 MiB。对照与候选共用同一 worker 和权重。
  此处计时仅针对该基础包，未分别对两个入口计时。

| 回放与输入起点 | 提示长度 | 首 token 速度提升 | 后续 16 步吞吐提升 |
| --- | --- | --- | --- |
| 初筛 1024 | 16、64、128 | 2.44% 至 3.51% | 2.26% 至 2.37% |
| 留出 4096 | 17、63、65、129 | 2.22% 至 3.38% | 2.24% 至 2.35% |

每组每个长度正反各 24 对。短前缀的全词表摘要与计时形状的生成 ID、前八项分数通过一致性检查。
[离线决策](../replays/evidence/graph-checkpoint/mixed-projection/policy.json)选择合并计划，本地以 78 MiB 预算复核通过。
[独立 GPU 记录](../replays/evidence/graph-checkpoint/mixed-projection/activity.json)中 64 token 预填充投影启动从 197 降至 169，
随后 16 步从 3152 降至 2704。CUDA [独立测试](../replays/evidence/graph-checkpoint/mixed-projection/verification.txt)
覆盖两种分支顺序和不兼容网格。此处只确认引擎内收益，既有[外部准确率门槛](#同一执行包的准确率与性能联合验收)仍需重新验证。
[复验步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#跨布局联合投影复验)。

## 双向留出验证与本地选包

2026-12-21，MuxRT 执行器源码 `5e43f601`，AxonMill `6d57c74`。沿用下节的 RTX 5060 Ti、
SmolLM2-135M-Instruct、BF16 单流贪心生成条件。同一二进制、同一权重，比较独立与合并投影计划。
ONNX 和 Torch 导出图归一化后具有同一逻辑图摘要。两种入口分别回放，不代表两个模型。

初筛从 ID 1024 开始，长度 16、64、128。留出验证从 ID 4096 开始，长度 17、95、96、129，
覆盖两种 warp 配置的切换点及跨提示块执行。每个长度交换部署顺序各跑 24 对样本。
下表为留出验证中对照与候选中位耗时之比的增幅范围。全部阶段还通过了每两对一组的计时检查。

| 入口与选包决策 | 首 token 速度提升 | 后续 16 步吞吐提升 |
| --- | --- | --- |
| [ONNX](../replays/evidence/graph-checkpoint/plan-holdout/onnx-policy.json) | 4.93% 至 7.60% | 5.83% 至 6.01% |
| [Torch](../replays/evidence/graph-checkpoint/plan-holdout/pt2-policy.json) | 5.22% 至 6.85% | 5.82% 至 6.00% |

两组输入均检查前 16 个输入 token 和下一位置的全词表分数，使用计时形状另查 17 个生成 ID 与前八项分数。
25 MiB 预算下两个入口均选中合并计划，24 MiB 时本地校验拒绝。另从 ID 8192 开始，
用 33、127、257 token 输入[运行选中包与对照包](../replays/evidence/graph-checkpoint/plan-holdout/deployment.json)，
两者生成的 17 个 ID 逐项相同。这三组只验证结果，未参与计时选包。
[复验步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#双向留出验证)和[原始回放](../replays/evidence/graph-checkpoint/plan-holdout/)。
未验证真实任务准确率与外部引擎性能。

## 同源投影的多行预填充

2026-12-21，AxonMill `45d5bf2`，沿用下节单卡单流 BF16 条件，16、64、128 token，
各正反两轮，每轮每个长度 24 对样本。表中为对照中位耗时除以候选中位耗时的增幅范围。
首 token 包含预填充与采样。两组实验的对照不同，收益不能相加。

| 固定项 | 入口 | 首 token 速度提升 | 后续 16 步吞吐提升 |
| --- | --- | --- | --- |
| 合并计划，替换 `d6bba971` 执行器 | [ONNX](../replays/evidence/graph-checkpoint/parallel-prompt/workers/onnx-eval.json) | 5.25% 至 7.49% | 0.06% 至 0.29% |
| 同上 | [Torch](../replays/evidence/graph-checkpoint/parallel-prompt/workers/pt2-eval.json) | 4.81% 至 7.46% | 0.11% 至 0.28% |
| 新执行器，从独立投影改为合并计划 | [ONNX](../replays/evidence/graph-checkpoint/parallel-prompt/plans/onnx-eval.json) | 5.29% 至 7.33% | 5.68% 至 5.96% |
| 同上 | [Torch](../replays/evidence/graph-checkpoint/parallel-prompt/plans/pt2-eval.json) | 4.92% 至 7.38% | 5.69% 至 5.95% |

[固定计划的 ONNX CUPTI 记录](../replays/evidence/graph-checkpoint/parallel-prompt/activity/)逐次校验了算子顺序和模板参数。
预填充投影启动均从 211 降至 181 次，后续 16 步仍为 2896 次。128 token 时，
30 对投影的 GPU 合计耗时从 343.35 降至 208.91 微秒，整个预填充阶段从 2690.46 降至 2546.14 微秒。
解码路径沿用已有实现，未将小幅计时差异归因于预填充改动。

两种来源的 17 个位置全词表摘要、回放 ID 和前八项分数通过一致性检查。每会话仍为 25 MiB。
[CUDA 独立检查](../replays/evidence/graph-checkpoint/parallel-prompt/verification.txt)覆盖非整块行尾、不同分支宽度、
两种 warp 配置、归约深度不一致与大网格回退。当前仍需其他负载和主流引擎的公平对照。
[复验步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#同源投影合并复验)。

## 同源投影合并

2026-12-21，AxonMill `883d6e4`，RTX 5060 Ti，CUDA 13，CPU 3，SmolLM2-135M-Instruct，
单流 BF16 贪心生成。两个计划使用相同的 MuxRT worker 和权重，仅改变 `parallel_linear`。
[复验方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#同源投影合并复验)与[原始记录](../replays/evidence/graph-checkpoint/parallel-linear/)。

| 入口 | 16、64、128 token，各正反两轮，后续 16 步吞吐提升 | 首 token 速度变化 |
| --- | --- | --- |
| [ONNX](../replays/evidence/graph-checkpoint/parallel-linear/onnx-eval.json) | 5.56% 至 5.90% | −0.19% 至 0.89% |
| [Torch 导出图](../replays/evidence/graph-checkpoint/parallel-linear/pt2-eval.json) | 5.57% 至 5.85% | −0.34% 至 0.74% |

每轮每个长度 24 对样本。每个阶段的物理节点从 454 减至 424，会话仍为 25 MiB。
短序列 17 个位置的全词表 logits 摘要一致，回放生成 ID 相同。独立 ONNX CUPTI 采集中，
128 token 预填充仍有 211 次投影启动。随后 16 步从 3376 次降至 2896 次，
包括 480 次联合投影。该版多行仍分别提交，首 token 未稳定提速。默认关闭。
以上衡量同一引擎内计划差异，尚需主流引擎对照和任务级精度验收。

## 单行投影完整归约

2026-12-21，对照 `53bbe99b`，AxonMill `379da48`，RTX 5060 Ti，36 个 SM，
CUDA 13，逻辑 CPU 3。单流 BF16 增量图沿用八输出权重布局、FP32 累加顺序和会话额度。
当输入宽度为 576 且网格不超过每个 SM 四个 warp 时，单行投影默认一次展开 36 个 K 片段。
其余网格仍默认按 4 个片段循环。宽度为 512 时完整展开仅参与校准。
[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单行投影完整归约复验)和[测试记录](../replays/evidence/graph-checkpoint/decode-depth/)。

- [独立 CUDA 验证](../replays/evidence/graph-checkpoint/decode-depth/verification.txt)覆盖 345 组八输出形状的全部候选及尾部哨兵，另测 13 组普通投影。
  [大工作集计时](../replays/evidence/graph-checkpoint/decode-depth/panels.txt)中 512 → 1024 完整展开从约 3.74 增至 3.78 微秒。
- [未限制网格的初版](../replays/evidence/graph-checkpoint/decode-depth/unrestricted/)在独立测量中 576 → 1536 有收益，
  但整图 CUPTI 的三个长度下每 16 步均增加 10 至 16 微秒。最终本卡对该形状沿用原内核。
- [双入口 SDK](../replays/evidence/graph-checkpoint/decode-depth/eval.json)使用 SmolLM2-135M-Instruct 的 ONNX 和 Torch 包，
  每份包固定权重和清单，输入从 ID 1024 起，长度 16、128、512。交换 worker 顺序重跑，每方向每长度 24 对。
  各图生成 ID、前八候选分数摘要及短提示全词表摘要一致。下表为旧版中位耗时除以新版中位耗时。
  首词未稳定改善。两个入口来自同一模型，本轮未测外部引擎或任务准确率。

| 入口 | 首词比值 | 后续 16 步比值 | 后续 16 步更快的请求对 |
|---|---:|---:|---:|
| ONNX | 0.99579–1.00387 | 1.00467–1.00684 | 143/144 |
| Torch | 0.99674–1.00172 | 1.00489–1.00660 | 144/144 |

独立采集 [16](../replays/evidence/graph-checkpoint/decode-depth/activity-16.json)、
[128](../replays/evidence/graph-checkpoint/decode-depth/activity-128.json)、
[512](../replays/evidence/graph-checkpoint/decode-depth/activity-512.json) 输入的 ONNX GPU 活动。
只有 576 → 192 和 576 → 576 两种投影切换内核，16 步合计节省约 158 至 170 微秒。
[额外校准](../replays/evidence/graph-checkpoint/decode-depth/calibration.json)未找到相对新默认值的有效变更，没有发布缓存。

## 阶段状态写入与离线临时槽位

2026-12-21，RTX 5060 Ti，CUDA 13，逻辑 CPU 3。通用 PlanModel 复用加载时验证过的有序写入集合。
一个阶段只为未覆盖的状态组复制旧句柄，提交前所有节点仍读取原状态。缓存失效只遍历写入组。
[回归用例](../tests/fixtures/execution_plan/incremental.cpp)覆盖 5 组状态的乱序完整写入、
非连续局部写入、拒绝非法转换后重试。旧实现触发共享句柄引用计数断言，新实现通过。
原生 CPU、CUDA 执行计划、张量合批和图相关 96 个 Python 测试均通过。

SmolLM2-135M-Instruct 的 ONNX 和 Torch 两份图均有 454 个节点，预填充与解码均写入全部
61 个状态组。每个后续解码步省去 61 次旧句柄复制。未改变 KV 页数据或 GPU 工作区额度。
按[已有 worker 对照方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md)固定同一部署清单与权重，对照
`86d57669`，输入 ID 从 1024 开始，长度 16、32、64、128，两个 worker 交换顺序，各长度每方向
24 对。两个入口诊断 logits、生成 ID 与前八名分数摘要一致。表中为旧版中位耗时除以新版中位耗时。

| 入口 | 首词 | 后续 16 步 |
|---|---:|---:|
| ONNX | 0.99891–1.00503 | 0.99964–1.00067 |
| Torch | 0.99459–1.00555 | 0.99981–1.00061 |

[原始记录和复核结果](../replays/evidence/graph-checkpoint/state-writes/)显示两个阶段均未达到稳定加速。
在证据目录下用 AxonMill 的 `python -S -m axonmill.compilers.compare_workers new-ab.json new-ba.json --peer-graph pt-new-ab.json pt-new-ba.json` 复核，需将 AxonMill 根目录加入 PYTHONPATH。

AxonMill `bd5e158` 对不超过 4096 个节点的阶段以位掩码判断临时张量生存期重叠。
两份 SmolLM2 图、Qwen3 和 DDPM 的离线槽位规划中位耗时下降约 28% 至 32%。
槽位编号及字节数完全相同。此结果仅覆盖离线 pack_bounds，详见 AxonMill 的
`evidence/phase-memory-masks.json`。

## 双图服务故障恢复

2026-12-21，RTX 5060 Ti，AxonMill `d085a6f`。[故障回放](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#双图故障回放)
在下节两个部署包上分别启动独立的测试宿主。每次先完成一对参考请求，再提交两个生成上限为
128 的请求。两个会话均收到首次确认且实例忙时，终止该测试宿主的 CUDA 子进程。
两个请求均返回 `worker_failure`，两个槽位释放，退避期间同 ID 重试均被拒绝。
退避结束后使用相同 ID 从原始提示重新提交，宿主按需加载新进程。两任务交错完成，状态回到
`ready`，连续故障记录清空。每组故障前后共 68 个 ID 全部匹配单模型独立回放。

| SmolLM2 来源 | 进程组显存，故障前 → 退出后 → 恢复后 | 中断到两个新请求完成 |
|---|---|---:|
| [ONNX，64](../replays/evidence/graph-checkpoint/resident-recovery/checked.json) | 1794 → 0 → 1794 MiB | 837 ms |
| [Torch，32](../replays/evidence/graph-checkpoint/resident-recovery/torch-checked.json) | 1794 → 0 → 1794 MiB | 841 ms |

每个入口各取一次完整记录。耗时含中断前的进程身份核对、状态查询、默认首次退避、
显存采样、重载和重新推理。0 表示该测试进程组在采样时没有 CUDA 计算进程。
共驻会扩大单个进程故障的影响范围。该回放不覆盖原会话续算、宿主退出或整卡故障。

## 双图服务性能

2026-12-21，RTX 5060 Ti，驱动 595.112.07，AxonMill `2cdf772`。
[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#双图服务对照)对下节的两个 BF16 贪心图包进行同宿主对照。
每轮独立、共驻、共驻、独立，分两轮复验。每个服务进程预热 4 对，计时 32 对，
每对同时提交两个请求，交替提交顺序。共 512 对，17408 个生成 ID 均与原独立回放一致。
两个入口输入长度不同，表中只比较同一行内的部署方式。

| SmolLM2 来源及长度 | 独立吞吐，token/s | 共驻吞吐，token/s | 独立整对 P95，ms | 共驻整对 P95，ms |
|---|---:|---:|---:|---:|
| [ONNX，64](../replays/evidence/graph-checkpoint/resident-service/summary.json) | 319.12–324.11 | 320.91–327.54 | 109.49–112.03 | 107.22–109.05 |
| [Torch，32](../replays/evidence/graph-checkpoint/resident-service/torch-summary.json) | 319.28–322.70 | 323.34–338.94 | 108.41–111.31 | 104.73–108.10 |

独立与共驻的 GPU 预留分别为 2425 和 2012 MiB。各进程预热后和计时结束后由
nvidia-smi 读取本服务进程组内的 CUDA 进程，独立合计 2020 MiB，共驻 1794 MiB，
均节省 226 MiB（11.2%）。快照不覆盖加载和计时期间的瞬时峰值。

每对从最早客户端调用计至最后响应，吞吐按 34 个生成 ID 除以平均整对耗时计算。
首步及后续 16 步分别使用宿主调度至完成的区间，包含通信开销。
八次相邻对照中整对 P95 均降低，但 ONNX 第一轮反序吞吐下降约 0.15%，
两个入口都出现过单模型阶段中位耗时上升。维持显式选择。此项未对标外部引擎。
[原始记录](../replays/evidence/graph-checkpoint/resident-service/)保留两轮采样。
首轮没有单列归一化图摘要，复核时仅在两轮解析出的清单与制品哈希完全一致时从第二轮关联。

## 双图服务验证

2026-12-21，在 RTX 5060 Ti 上使用下节的两个 BF16 解码器，按
[双图部署步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#双图部署)运行实际宿主。SmolLM2 分别从
[ONNX](../replays/evidence/graph-checkpoint/resident-deployment/service.json) 和
[Torch](../replays/evidence/graph-checkpoint/resident-deployment/torch-service.json) 导入，Qwen3 包固定。
每组先拒绝未知任务和非法 token，再向两个会话槽同时提交四个请求，最后单独提交跨模型请求对。
输入长度为 32 和 64，各生成 17 个 ID。两组各 102 个 ID 全部匹配独立运行。
最后一对的调度轮次交错。该验证只覆盖指定输入与贪心序列。

AxonMill `c5c4372` 复算源图计划摘要、校验权重和历史回放输出，见
[ONNX 核验](../replays/evidence/graph-checkpoint/resident-deployment/checked.json) 和
[Torch 核验](../replays/evidence/graph-checkpoint/resident-deployment/torch-checked.json)。
GPU 预留为常驻 1842 MiB、会话 2 × 77 MiB、工作区 16 MiB，共 2012 MiB。
该值来自部署清单。下节的进程、额度和回放方式不同，服务吞吐、实际峰值和故障恢复仍待测。

## 两个独立解码器共驻实验

2026-12-21，AxonMill `ea6c102`，RTX 5060 Ti，逻辑 CPU 3。SmolLM2-135M-Instruct
和 Qwen3-0.6B 均为 BF16 贪心图，容量 528，预填充块分别为 128 和 64。
沿用前轮 SmolLM2 的两份图包，Qwen3 包固定。两组输入长度不同，不能据此比较前端速度。

[原生回放](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#两个独立解码器共驻实验)先让两个模型各完成一次预填充，
再轮流执行 16 步解码。每个请求从 ID 1024 开始连续取输入，产生 17 个 ID。
每个额度下依次测独立、共用、共用、独立四轮，每轮预热 4 对、测量 32 对，轮换先执行的模型。
表中比值为共用吞吐除以独立吞吐，范围为相邻正逆序结果。P95 为按整对耗时排序的第 31 个样本。
显存取每轮结束后固定池就绪回执中的驱动读数之和。

| SmolLM2 图与长度 | 共用进程额度 | 整对吞吐比 | 驱动显存，独立 → 共用 |
|---|---:|---:|---:|
| [ONNX，64](../replays/evidence/graph-checkpoint/resident-graphs/summary.json) | 2425 MiB | 1.0191–1.0197 | 2020 → 2018 MiB |
| ONNX，64 | 2233 MiB | 1.0192–1.0196 | 2020 → 1826 MiB |
| [Torch，32](../replays/evidence/graph-checkpoint/resident-graphs/torch-summary.json) | 2425 MiB | 1.0185–1.0187 | 2020 → 2018 MiB |
| Torch，32 | 2233 MiB | 1.0183–1.0198 | 2020 → 1826 MiB |

共 512 对计时请求。每个模型的生成 ID 均与独立宿主一致。两种额度下整对耗时中位数和 P95
均下降，两模型各阶段原生命令耗时中位数均未增加。每轮验证同一槽位拒绝重复准入，
分别取消任一会话后另一会话仍完成参考序列，随后两个槽位可重新使用。
[原始记录](../replays/evidence/graph-checkpoint/resident-graphs/)可用 AxonMill 直接读取 gzip 文件复核。

结果覆盖单卡串行交替、直接原生命令往返及固定池，未覆盖正式服务调度、动态卸载、
进程崩溃隔离或外部引擎基线。默认部署方式未改变，不能据此推断多模型服务已达到发布要求。

## SDK 进程切换对照

2026-12-21，AxonMill `407e06f`，RTX 5060 Ti，SmolLM2-135M-Instruct BF16，
逻辑 CPU 3。由 MuxRT `9f083822` 和 `c2265e62` 重新构建工作进程，沿用下节的 Torch
和 ONNX 部署、宿主、SDK 和生成配置。[复验步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#sdk-进程切换对照)
保留原始计时，在独立的第二轮为每个请求增加同进程的即时重复。使用同一新版 ONNX
部署做单进程、双进程的额外对照。两个进程始终驻留，每次只提交一个请求。

| 输入 token | 单进程首词差值 µs | 双进程首词差值 µs | 两者之差 µs | 新旧即时重复的首词比值范围 | 新版重复请求胜出次数 / 24 |
|---|---:|---:|---:|---:|---:|
| 96 | 0.11 | 107.06 | 106.95 | 1.0087–1.0095 | 24 |
| 128 | 2.80 | 107.09 | 104.30 | 1.0046–1.0067 | 22–24 |
| 512 | −0.23 | 127.45 | 127.67 | 1.0047–1.0066 | 23–24 |

[同包对照](../replays/evidence/graph-checkpoint/sdk-switches/control.json)的首词差值为切换槽位时
首个请求减重复请求的中位差，再减去未切换槽位时的中位差。两者之差包含主机调度、
GPU 状态等影响，不能单独归因于 CUDA 上下文。后两列来自[跨版本双图对照](../replays/evidence/graph-checkpoint/sdk-switches/both.json)，
比值取旧版中位数除以新版中位数，范围覆盖两种图和两个顺序。
原始首词每档仍只赢 12 对。预填充和解码都未通过严格重复提升判定。未从计时中扣除
切换开销，未重新对比外部引擎。相关变化仅涉及离线测量和审计。

## 长提示投影加载深度

2026-12-21，MuxRT 对照 `9f083822`，AxonMill `75faa3a`，RTX 5060 Ti，36 个 SM。
沿用[双 warp 投影](#长提示的双-warp-投影)的 SmolLM2-135M-Instruct BF16 双图部署，
容量 528，预填充块 128，SDK 固定 CPU 3。只替换 CUDA 工作进程，未更换权重、执行计划或解码策略。
[回放记录](../replays/evidence/graph-checkpoint/paired-depth/)中 base 对应 ONNX，pt 对应 Torch。

| 输入长度 | ONNX 正序 | ONNX 逆序 | Torch 正序 | Torch 逆序 |
|---|---:|---:|---:|---:|
| 96 | 1.0158 | 1.0067 | 1.0041 | 1.0047 |
| 128 | 1.0044 | 1.0028 | 1.0104 | 1.0037 |
| 512 | 1.0058 | 1.0034 | 1.0068 | 1.0057 |

表中为旧版首词中位数除以新版。每档 24 对，先运行的一方每次都更快，第二个位置的中位数高
1.02% 至 5.21%。新版每档仅赢 12 对。按相邻 ABBA 四次为一组，每方各占两个位置一次，
新版首词每档赢 10 至 12 组，共 12 组。解码 16 步的配对中位数比为 0.9998 至 1.0015。
两阶段均未通过原有严格多数判定。分组结果仅用于定位顺序偏差。未重测主流引擎或任务准确率。

[独立 GPU 采集](../replays/evidence/graph-checkpoint/paired-depth/check.json)每次输入 512 个 token。
仅 128 行、1536 输入、576 输出的预填充投影从 16 改用 12 个 MMA 分块，
每请求这组内核累计从 1792.48 降到 1730.11 微秒，预填充 GPU 跨度从 12.486 降到 12.414 毫秒。
四步解码的投影绑定不变。[重启校准](../replays/evidence/graph-checkpoint/paired-depth/selected.json)
恢复三个候选的计时，保留默认值，未产生通过独立 5% 筛选的替换记录。

[形状检查](../replays/evidence/graph-checkpoint/paired-depth/verification.txt)覆盖 345 组八输出形状及其全部候选，
与规范 BF16 行逐位一致，尾部保护值不变。[另一组输入](../replays/evidence/graph-checkpoint/paired-depth/tail.json)
从 ID 2304 开始连续取 127 个，两种图和新旧执行器的 128 × 49152 全词表摘要及两个生成 ID 一致。

## 解码器注意力标准算子迁移

AxonMill `ca54f9c` 移除文本导出的私有 RoPE 和因果 GQA 算子。MuxRT 在构建器中校验
完整 ATen 数据流，拒绝错误旋转方向、缩放系数、
掩码边界以及额外消费者。保留旧图读取兼容，原生 CUDA 指令和计划协议不变。

| 模型 | Torch 调用 | 私有调用 | RoPE / GQA | 逻辑节点 | 独立 Torch 前向输出 |
|---|---:|---:|---:|---:|---|
| SmolLM2-135M-Instruct | 1774 | 0 | 60 / 30 | 483 | 528 × 49152 BF16 |
| Qwen3-0.6B | 1880 | 0 | 56 / 28 | 507 | 528 × 151936 BF16 |

导出时以 0 至 527 的 token ID 对照 Transformers eager，适配器和导出程序在 CPU 上的
logits 均通过零容差检查。[独立前向](../replays/evidence/graph-checkpoint/aten-attention/standalone.json)
另以 Python 隔离模式只加载 Torch 2.14.0+cu130，未注册四个旧 schema，全部输出有限。
[回放核对](../replays/evidence/graph-checkpoint/aten-attention/logical.json)检查新旧图的原生逻辑表示相同，
两个版本的每个诊断节点均与导入器来源名称一致。

用 `.github/scripts/package-graph-builder.sh aten` 构建并核验压缩包，解压至安装版宿主目录。
在 RTX 5060 Ti 上沿用[归一化验收](#解码器归一化标准算子迁移)的两种输入格式、计划选项和生成请求。
[四次原生部署](../replays/evidence/graph-checkpoint/aten-attention/native.json)逐模型核对，
两种格式的审计、计划、部署文件、工作进程和 16 个 ID 全部相同。与前次归一化验收相比，
重新编译的工作进程摘要变化，其余记录一致。该测试未覆盖任意 Torch 图、任务精度或外部吞吐基线。

## 解码器归一化标准算子迁移

AxonMill `25d1733` 在离线导出时改用标准 ATen 归一化和乘法。MuxRT 构建器独立匹配完整子图，
沿用原生 rms 指令、计划格式和 CUDA 工作进程。保留旧 Torch 图读取兼容。

[舍入与回放记录](../replays/evidence/graph-checkpoint/aten-rms/logical.json)使用 Torch 2.14.0+cu130，
种子 123，CPU 和 RTX 5060 Ti 各生成 528 行 BF16 正态输入和一维权重，epsilon 为 1e-5。
每对计数分别为后乘权重和内置权重相对原 FP32 归一化、BF16 舍入后缩放的差异元素数。
五种宽度后乘均为零。宽度 1024 时 CUDA 内置权重有 140341 个元素不同。

| 模型 | Torch 原始调用 | 逻辑节点 | 其中普通 / 分组 RMS | 核验参数张量 |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 544 | 483 | 61 / 0 | 272 |
| Qwen3-0.6B | 732 | 507 | 57 / 56 | 311 |

新旧 Torch 图生成的原生逻辑图相同。两版逐节点核对 AxonMill 回放与 MuxRT 来源名称均通过。
按[双前端说明](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md)使用 export_decoder 的
`--capacity 528 --external-data`，分别对 pt2 和 ONNX opset 23 调用 prefix.py，
启用 `--greedy --pair-projections --fuse-rms-rotary --pack-scratch --compact-diagnostics`。
以连续 ID 1024 至 1535 请求生成 16 个 token。
[原生结果](../replays/evidence/graph-checkpoint/aten-rms/native.json)中各模型两种格式的权重审计、
计划、部署文件、清单、工作进程摘要及输出 ID 全部一致。该项只验证迁移，未评测外部基线速度或任务精度。

## 空间注意力标准算子迁移

2026-12-21，RTX 5060 Ti，Torch 2.14，ONNX 1.24，ONNX Runtime 1.32 CPU。
[回放记录](../replays/evidence/spatial-aten/)包含独立 Torch 进程、标准 ONNX、
DDPM 安装版及原生描述修改对照。当前图导入器归档通过校验和及发布冒烟测试。

- 独立进程只导入 Torch 和标准库。DDPM FP32 的 524 次函数调用含 6 次标准 SDPA，
  VAE FP16 的 167 次含 1 次。两图所有函数目标均属于 ATen。
- DDPM 以 7 为种子，时步 0、123、999 相对 Diffusers 的最大绝对误差，
  Torch 导出图不超过 2.39e-6，ONNX 不超过 6.20e-6。两种新图和旧版双图均重建相同
  185 节点描述。两个新安装包五次原生请求的 RGB 摘要与上一轮基础包一致。
- VAE 以 193 为种子，原生插件描述与两种导入结果逐字节相同。Torch CUDA 相对
  原始 Diffusers 最大误差 0.008301，ONNX CPU 相对 Torch CUDA 最大误差 0.0078125。
  原生探针调换两个残差块后，两个潜变量快照不变，RGB 改变。此项只验证描述生效。
- 两种图的参考比较均为固定输入数值检查。尚未覆盖跨引擎图像质量与性能。
  [复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#空间注意力独立回放)。

## 去噪图观测与部署核对

2026-12-21，RTX 5060 Ti，DDPM CIFAR-10 32，FP32。复用已安装的主程序，重新构建
DDPM worker 并安装当前图导入器。Torch Export 和标准 ONNX 各生成基础、算子优化和
临时槽优化三份部署。[观测、计划与 RGB 摘要](../replays/evidence/denoise-plan/verified/)
及[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#去噪图发布前检查)。

- 六份部署使用相同的五组请求，含显式噪声和重复种子。原生进程禁用 Python 路径，
  RGB 逐字节一致。另用 SDK 与历史基线复验，最终图的两步观测文件与安装版逐字节一致。
- 185 个逻辑节点保留。52 个隐式卷积、12 个通道视图和 3 个最近邻视图使物理节点
  从 240 降到 173，会话预留从 31 降到 6 MiB。再分配 172 项临时槽后仍为 6 MiB。
  这是已有优化组合的复验，预留值不能代表峰值显存。
- 只改动权重副本末尾一字节，算子和临时槽两次规划均拒绝使用原观测。
  错误节点选择不会在导入器内留下部分修改。发布检查拒绝被替换的执行器、调度配置、
  权重、计划、节点实现和缺失的去噪步骤。未作跨引擎性能或图像质量结论。

## 前缀计划与图包绑定

2026-12-21，SmolLM2-135M-Instruct BF16，容量 528，RTX 5060 Ti。
用本次构建的导入器和 CUDA worker 配合已有的原生 CLI，分别从 Torch Export 和
标准 ONNX opset 23（外部权重）生成部署。开启贪心、配对投影、临时槽规划与紧凑诊断。
[交接记录](../replays/evidence/graph-checkpoint/plan-binding.json)中双入口的基础图摘要一致，
计划、清单、worker、权重、启动配置五个文件的摘要逐项一致。来源映射可因前端命名不同而不同。
两包各自通过 272 份参数核对，临时槽分配表各有 333 项。以 1024 起的 512 个连续 ID
生成 16 个 ID 完全一致。此项只验收制品一致性。

导入和只读检查分别拒绝拼错的 prefil_rows、过期图摘要和缺少权重摘要的映射。
离线规划也拒绝后两种映射，八次失败均无输出。check_prefix 与 check_generation 通过
双入口增量及重算回放。旧 muxrt.graph 私有域 ONNX 文件仍需从源模型重新导出。

## 长提示的双 warp 投影

2026-12-21，RTX 5060 Ti，SmolLM2-135M-Instruct BF16，单流贪心，容量 528，
预填充块上限 128。以 ec243327 的 CUDA worker 为对照，SDK 固定逻辑 CPU 3，
两端使用相同宿主、权重与部署配置。[回放和诊断](../replays/evidence/graph-checkpoint/paired-prompt/)
的 base 对应 ONNX，pt 对应 Torch。下表为每档 24 对首词时间之比（旧版除以新版）。

| 输入长度 | ONNX 正序 | ONNX 逆序 | Torch 正序 | Torch 逆序 |
| --- | ---: | ---: | ---: | ---: |
| 16 | 1.0014 | 0.9923 | 1.0036 | 1.0049 |
| 96 | 1.0622 | 1.0608 | 1.0570 | 1.0682 |
| 128 | 1.0614 | 1.0569 | 1.0632 | 1.0583 |
| 512 | 1.0548 | 1.0544 | 1.0542 | 1.0544 |

独立采集的 ONNX 512 输入预填充 GPU 跨度均值 13.127 → 12.448 毫秒。
四组投影从 8.375 降至 7.696 毫秒，其余解码投影绑定不变。全部解码比值略低于 1，
最大减速约 0.15%。两阶段均未通过全档重复提升判定。本轮没有重跑外部基线。

322 组八输出形状的两个候选均与参考 BF16 逐位一致，尾部保护值不变。
另取从 1024 起的 97 个连续 ID，双图新旧执行器的 98 × 49152 全词表输出摘要与两个生成 ID 一致。
该检查覆盖不完整的最后八行，任务准确率仍需单独评估。

## 解码步间等待与 CPU 放置

2026-12-21，Linux，RTX 5060 Ti，SmolLM2-135M-Instruct BF16，容量 528，
预填充块 128，单流贪心，无剪枝、前缀复用或投机解码。
[原始记录与离线选择](../replays/evidence/graph-checkpoint/worker-turns/)分三组。

1. 服务诊断以 64 个输入、16 步解码采集 4 轮共 60 个相邻步间隔。
   从回复序列化完成至下一条命令解析完成，继承、双核、单核的中位耗时分别为
   454.8、64.3、13.2 微秒。此段包含进程通信、唤醒、调度与解析。
   三者 GPU 时间跨度分别为 34.205、29.188、30.258 毫秒，局部最优不保证端到端最优。
2. 无探针 SDK 按继承、双核、单核及其逆序独立启动，逐轮预热 6 次、计量 24 次。
   16、128、512 输入下，ONNX 包单核相对继承的六组解码吞吐均提升至少 10.48%，
   生成 ID 一致。Torch 包解码也都提速，但一轮 16 输入首词中位数从 2.18 增至
   2.22 毫秒，保留继承。默认策略不变。
3. ONNX 单核与 vLLM 默认 CPU 调度同机对照，按上述长度顺序，首词毫秒分别为
   2.211/5.661、3.105/5.647、13.005/6.494，解码 tokens/s 为
   636/730、626/728、567/715。采样峰值显存 546/628 MiB。
   24 个随机输入中 7 个输出有差异，尚不能判定质量无损。长输入首词与各档解码均未达标。

## 短归约投影的设备分派

2026-12-21，对照 40be3be4，RTX 5060 Ti，SmolLM2-135M-Instruct BF16，
上下文容量 528，预填充块 128，单流贪心。输入宽度在 [512,768) 且满足原对齐约束时，
CUDA 设备后端允许原 16 输出网格每个 SM 最多三个块采用八输出布局。
其余宽度保留两个块上限，不改变磁盘格式、会话预算或图导入。
[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#短归约投影复验)和[归档](../replays/evidence/graph-checkpoint/short-reduction)。

[CUDA 正确性](../replays/evidence/graph-checkpoint/short-reduction/verification.txt)包括 280 组八输出形状、
两种候选和尾部哨兵。[单行独立计时](../replays/evidence/graph-checkpoint/short-reduction/panels.txt)
在 36 个 SM 上覆盖输入 512、576、768，输出 1184 到 1760 的五档。768 和 1760
也有局部收益，缺少对应的整机验证，未继续放宽分派。

[双图 SDK](../replays/evidence/graph-checkpoint/short-reduction/comparison.json)按 16、128、512 个输入，
每长度两个启动方向、每方向 24 对计时，生成 ID、各位置前八候选摘要及独立短提示的全词表摘要一致。
ONNX 解码提升 1.25%～4.15%，111/144 对更快。Torch 提升 2.26%～3.14%，127/144 对更快。
首词没有稳定提升。两份包来自同一模型，不能证明跨架构收益。

AxonMill 用硬件、宿主、计划、权重和执行器摘要核对独立的 ONNX 活动记录。
在 [16](../replays/evidence/graph-checkpoint/short-reduction/activity-16.json)、
[128](../replays/evidence/graph-checkpoint/short-reduction/activity-128.json)、
[512](../replays/evidence/graph-checkpoint/short-reduction/activity-512.json) 输入下，
576 到 1536 的投影在 16 步解码中的合计分别从 5998、6002、5988 降到
5237、5238、5229 微秒。128 输入新版一次采集因事件重叠被拒收，重新采集通过。
步间等待有较大波动，不能把内核节省时间直接当作端到端收益。

[外部 ABBA 复测](../replays/evidence/graph-checkpoint/short-reduction/external.json)
核对 272 个参数，vLLM 0.35.0 捕获 1、16、128、512，关闭前缀复用和推测解码。
对应三个长度，MuxRT 首词为 2.37、3.23、13.77 ms，对照为 5.46、5.38、6.34 ms。
解码为 563、558、508 token/s，对照为 729、730、714 token/s。
10 ms 采样峰值 546 对 628 MiB。24 条随机请求有 7 条跨引擎序列不同，
该面板没有任务标签，无法据此判断准确率。未达到发布目标。

## 短上下文直接注意力

2026-12-21，在 RTX 5060 Ti 上与 92d7b6f2 对照。
[复现实验](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#短上下文直接注意力)使用 SmolLM2-135M-Instruct，
BF16、容量 528、预填充块 128。CUDA worker 先选择分组或共享内存暂存，
仅对剩余的头宽 64、可见长度不超过 128 的直接读取使用编译期宽度和寄存器 Softmax。
单行长度达到 128 时本卡已选择暂存。其他宽度、合批内核和长上下文分派保持原样。
AxonMill 核对实际启动的模板、头宽、位置与次数，独立统计直接读取和暂存。

[CUDA 对照](../replays/evidence/graph-checkpoint/short-attention/verification.txt)逐一检查
1 到 128 个可见位置的非连续 KV 页，输出与通用实现逐位相同，另测多行尾部及越界回退。
以下为 ONNX 部署每请求 16 个解码步的注意力内核合计，单位微秒，一次预热后测四次。
CUPTI 若给出重叠时间区间则整次拒收并重新采集，未调整阈值。

|输入长度|旧版|新版|耗时变化|
|---:|---:|---:|---:|
|16|2156.6|1903.4|−11.7%|
|63|3224.7|2635.3|−18.3%|
|64|3302.6|2665.0|−19.3%|
|112|4299.3|3257.0|−24.2%|
|128|2267.4|2279.4|+0.5%|

[原始记录](../replays/evidence/graph-checkpoint/short-attention)包括独立的 SDK 实测。
采用相同权重、宿主和 SDK，每包每长度互换 worker 顺序各测 24 对。
两种图的生成 ID、Top‑8 分数摘要及短提示的 17 个位置全词表摘要一致。
[首轮](../replays/evidence/graph-checkpoint/short-attention/comparison.json)使用起始 ID 1024，
输入 16、64、112、128。112 的两份部署和两个方向解码均快 2.06%～3.40%，
其余长度未全部通过，128 作为暂存对照。

[独立复测](../replays/evidence/graph-checkpoint/short-attention/hold/comparison.json)改用起始 ID 2304，
输入 32、80、104，各步都在直接读取范围。ONNX 的解码提升 0.95%～4.17%，
120/144 对更快，Torch 提升 1.01%～3.41%，112/144 对更快。
首词未稳定提升。保留此条件分派，以上结果不能证明全长、跨模型或相对 vLLM 的收益。

## 张量阶段缓存与状态计费

2026-12-21，与 bc69c178 对照。[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#张量阶段缓存与状态计费)。
执行计划仍由加载后的阶段持有。缓存键保留不可变布局，按签名、页边界和状态序列比较，
不再逐步把布局写入字符串。会话每次重新核算有效租约，使用连续地址表排序去重，
同址只计首次出现的状态。未将会话指针保存在计划中。

[单核记录](../replays/evidence/graph-checkpoint/phase-lookup/hits.txt)每轮命中 20000 次，
两次旧新新旧，每版四轮取中位数。下表单位为纳秒，包含状态记账和查找，不含 GPU。

|已提交状态数|旧版|新版|
|---:|---:|---:|
|0|17.9|21.3|
|1|77.4|38.0|
|61|2516.7|449.1|
|129|5670.4|942.7|

无状态场景增加约 3 ns。共享租约、同形独立租约超预算、非连续布局、缺失状态、
翻页和快照恢复均有独立检查。没有减少 GPU 内核调用或设备内存需求。

[双图复算](../replays/evidence/graph-checkpoint/phase-lookup/comparison.json)使用 RTX 5060 Ti，
SmolLM2-135M-Instruct BF16，容量 528，预填充块 128。两份部署共享权重和逻辑节点，
ONNX 包启用了 last_rows，Torch 包没有。每份包内仅换 worker，不能据此比较前端速度。
16、128、512 各方向各 24 对，生成 ID 和 Top‑8 分数摘要跨包一致，独立 17 个位置
全词表摘要一致。解码速度比 ONNX 为 0.992～1.013，Torch 为 0.983～1.021。
两种图均未确认稳定的首词或解码提升。保留多状态 CPU 路径的局部优化，不计入整机收益。

## 同一执行包的准确率与性能联合验收

2026-12-21，RTX 5060 Ti，Qwen3-0.6B 原始 BF16 权重，单请求贪心，
容量 640，预填充块 512，关闭前缀复用和推测解码。参见
[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#同一执行包的联合验收)、
[逐题输出](../replays/evidence/graph-checkpoint/quality-gate/answers.json)、
[逐请求数据](../replays/evidence/graph-checkpoint/quality-gate/abba.json)与
[离线判定](../replays/evidence/graph-checkpoint/quality-gate/result.json)。

Torch 未融合与 ONNX 融合两份包在 384 道题上逐题一致，均为 86/384，
vLLM 0.35.0 为 87/384。跨引擎有两题由对变错，一题由错变对。按零退步要求拒绝候选。
单次对照同时改变导入来源和融合策略，不能单独归因于其中一项，也不能推断完整任务集成绩。

下表使用同一 ONNX 融合包。比值为 vLLM 中位耗时除以 MuxRT 中位耗时，越大越快。
首词包含客户端开销，只作预填充代理。解码测余下 15 个 ID。

|输入长度|首词比值|解码比值|跨引擎生成序列不同|
|---:|---:|---:|---:|
|16|1.661|0.929|2/8|
|128|0.985|0.924|2/8|
|512|0.904|0.903|3/8|

每个引擎两轮内部复现一致。10 ms 采样的进程峰值为 1474 对 1762 MiB。
仅短提示首词超过 1.10，解码各档均低于 1.15。随机序列差异单独记录，
不能用于计算准确率。本次限定 CUDA Graph 捕获尺寸，还需保留默认配置对照。

## 基础包只读检查与真实 BF16 外部复验

2026-12-21 在 RTX 5060 Ti 上复验 SmolLM2-135M-Instruct，容量 528。
[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#只读检查临时空间)与
[制品核对](../replays/evidence/graph-checkpoint/inspect-plan/summary.json)。
MuxRT 检查外部前缀计划时直接读基础包。ONNX 方案检查报告 143022 字节，
省去生成中间部署时另写 269165184 字节权重及 worker 的步骤。仍需读取权重计算摘要，
最终独立部署仍包含完整权重。Torch 和 ONNX 的源节点名称不同，最终清单、
权重和 worker 逐字节相同。AxonMill 核对了 272 份参数。

| 步骤 | 工作区字节 | 每会话预留 MiB | 诊断分块行数 |
| --- | ---: | ---: | ---: |
| 初始计划 first | 64310016 | 62 | 512 |
| 只规划临时槽 packed-only | 64310016 | 62 | 512 |
| 从完整部署压缩诊断 packed | 15551232 | 15 | 6 |
| 从 Torch 基础包检查 optimized | 15551232 | 15 | 6 |
| 从 ONNX 基础包检查 direct | 15551232 | 15 | 6 |

三份压缩诊断的计划相同，生产预填充上限保持 512 行。14 MiB 预算拒绝发布。
[SDK 对照](../replays/evidence/graph-checkpoint/inspect-plan/paired.json)在 16、128、512 行输入下，
初始与最终计划生成 ID、各步前八项分数一致，短提示 17 个位置的完整词表摘要一致。
只读检查改进的是离线打包流程，诊断分块带来的预留下降也可由旧的多步流程实现。

[外部对照原始记录](../replays/evidence/graph-checkpoint/inspect-plan/abba.json)使用相同的最终包与
vLLM 0.35.0 单流 ABBA 回放。原始未剪枝权重，BF16 计算及 KV，关闭量化、前缀复用和投机解码。
vLLM 捕获尺寸 1、16、128、512。每次启动 6 次预热后测 24 条随机提示，各生成 16 个词元。
首词计时包含请求和采样开销，后续速度按 15 个词元计算。

| 输入词元 | MuxRT 首词 ms | vLLM 首词 ms | MuxRT 后续词元/s | vLLM 后续词元/s |
| --- | ---: | ---: | ---: | ---: |
| 16 | 2.275 | 5.178 | 560.6 | 731.6 |
| 128 | 2.783 | 5.171 | 559.4 | 731.2 |
| 512 | 6.993 | 5.928 | 512.1 | 715.4 |

NVML 每 10 毫秒采样，峰值分别为 546 和 628 MiB。各引擎内部重复生成一致，
跨引擎 24 条中 7 条轨迹不同。随机输入不能证明任务准确率。512 行首词与全部解码
未达到发布目标。未通过调整参考归约方式消除分歧。

## 注意力窗口计划的硬件筛选与回退

2026-12-21 在单张 RTX 5060 Ti 上复用下节双分支 BF16 合成图。容量 1025，
词表 64，每个请求生成 17 个词元，单会话预算 1 MiB。对照启用环形历史，
候选另启用紧凑分数。两者使用相同的权重、原生 worker、SDK 与硬件。
重新构建的 Torch 与 ONNX 两对部署各自的权重、worker 和清单逐字节一致，
因此只对一对部署计时。复验命令见[窗口计划选择](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#窗口计划选择)。

[筛选](../replays/evidence/graph-checkpoint/window/selection/panel0.json)循环使用词元 0 至 31，
[复验](../replays/evidence/graph-checkpoint/window/selection/panel32.json)循环使用 32 至 63。
每个长度预热四对，交替测量 24 对。校验短提示完整 logits、每次生成的词元和
全部 17 步的前八项分数。下表为 SDK 请求耗时中位数的对照值除以候选值。
首词元包含预填充和首次采样，后续 16 个词元在同一会话内生成。

| 输入长度 | 筛选首词元 | 筛选后续 16 词元 | 复验首词元 | 复验后续 16 词元 |
| --- | ---: | ---: | ---: | ---: |
| 32 | 1.111 | 1.312 | 0.889 | 1.059 |
| 511 | 0.806 | 1.230 | 1.005 | 1.268 |
| 1009 | 1.225 | 1.448 | 1.058 | 1.344 |

[候选策略](../replays/evidence/graph-checkpoint/window/selection/screened.json)仅在长度 1009 时切换。
服务在同一 worker 中共享权重并分别绑定临时空间。实测三种输入组合，每种交替十对。
[第一轮](../replays/evidence/graph-checkpoint/window/selection/trial1.json)中 511、1009、1009
组合仅赢五对。[第二轮](../replays/evidence/graph-checkpoint/window/selection/trial2.json)中
1009、32 组合耗时比为 0.908，也仅赢五对。两轮的路由和生成结果均正确。
[最终策略](../replays/evidence/graph-checkpoint/window/selection/final.json)选择固定环形历史，
MuxRT 按摘要和预算选中原部署，包括从 ONNX 重新导入的相同制品。
结果仅用于验证选择与回退，不代表应用流量或外部引擎基线。

## 按掩码缩小注意力临时张量

2026-12-21 在 RTX 5060 Ti 上使用 BF16 合成图验证 `--compact-scores`。
先运行下节的 graph_ring 用例，再用相同的宿主、SDK、图 worker 和外部计划生成器复验双分支。

```sh
python3 -m replays.benchmarks.graph_score_window "$host" "$worker" "$axonmill/axonmill/compilers/prefix.py"
```

[四路请求回放](../replays/evidence/graph-checkpoint/window/ring.json)比较窗口回收、
环形预留、只缩小分数矩阵以及后两者同时启用。对 513 行、宽 1024 的图，
分数、偏置和概率各自的临时张量上限从 17664 降到 2304 字节。每步检查实际行宽、
首列和输出。其他张量决定了可复用空间的大小，总工作区没有进一步缩小。

[双分支回放](../replays/evidence/graph-checkpoint/window/scores.json)使用容量 1025、
宽 32、最大块 128 的图。同一个分数矩阵分别加上跨度 17 和 41 的掩码。
第二个掩码在加法左侧，包含空洞和有限偏置。声明跨度 17 的计划被拒绝。
两个候选都使用相同环形历史，紧凑计划把分数、偏置和概率的最大列数从
1025 降到 199。单个临时张量上限从 262400 降到 50944 字节，
总工作区从 832000 降到 197632 字节。两种图均逐行对照 Torch 全前缀参考，
生成词元一致，最大 logits 绝对误差为 0。双分支两种计划均通过 Rust SDK 和服务回放。

下表为热进程完成单请求的耗时中位数，单位毫秒。每次生成 17 个词元。
每个输入长度做三轮，每轮两次预热后交替执行十次，合并 30 个样本。

| 来源 | 输入词元 | 环形历史 | 环形历史加紧凑分数 |
| --- | ---: | ---: | ---: |
| Torch | 32 | 0.986 | 0.960 |
| Torch | 511 | 1.314 | 1.258 |
| Torch | 1009 | 1.871 | 1.595 |
| ONNX | 32 | 0.877 | 0.888 |
| ONNX | 511 | 1.420 | 1.292 |
| ONNX | 1009 | 2.001 | 1.631 |

[首次单轮探针](../replays/evidence/graph-checkpoint/window/scores-first.json)中，
ONNX 的 1009 词元请求从 2.7505 毫秒回退到 4.7485 毫秒。计时有波动，
保留显式选择。此处没有分离预填充与解码时间，也没有与外部引擎对照。

## 双入口投影对齐

2026-12-21 在 RTX 5060 Ti 上复验下节的 graph_ring 用例。此前选用 514 行掩码以避开错位。改回 513 行时，原先按首次使用顺序写入的 BF16 掩码占 526338 字节，后续输出投影无法四字节对齐，旧包检查结果为 `address_alignment`，四路配置因没有可合批投影而被拒绝。

现在两个前端都在读取数据前调整投影位置，检查器给出 `packed`。权重文件均为 788482 字节，未插入填充。Torch、ONNX 各自的流式命令行导入与内存导入生成相同的权重文件和模型清单。旧基础包可直接重新绑定旧布局的计划，新图会拒绝旧摘要。使用 `python3 -m builders.graph.check "$host" "$worker"` 另验原生布局、投影边界和分组注意力。

## 环形历史预留

2026-12-21 在 RTX 5060 Ti 上比较同一份 BF16 合成图的两种预留策略。
容量 513，特征宽 1024，窗口和最大预填充块均为 17，页宽 16。
[回放记录](../replays/evidence/graph-checkpoint/window/ring.json)包含计划、会话额度和输出摘要。
在仓库根目录用已构建的宿主、同目录下的 examples/stream_input 以及新版 worker 复验。

```sh
python3 -m replays.benchmarks.graph_ring "$host" "$worker" "$axonmill/axonmill/compilers/prefix.py"
```

| 每会话 | 按窗口回收 | 固定环形区 |
| --- | ---: | ---: |
| 共享 K/V 的预留页数 | 33 | 6 |
| 状态字节含 33 个目录项 | 1081608 | 196872 |
| 工作区字节含对齐 | 1160448 | 275712 |
| 调度预留 MiB | 2 | 1 |

四个请求分别提交 497、489、482、465 个输入词元，每次最多处理 17、16、7、13 行，
各生成 17 个词元。此次单次投影最多合并两个请求。Torch 与 ONNX 的两种计划
生成词元及逐行 logits 一致，对 Torch 全前缀参考的最大绝对误差为 0。
环形计划另通过首个请求的 Rust SDK 回放。伪造 5 页、7 页或指定采样状态均被拒绝。
原生分页测试覆盖 30 组窗口与分块组合、旧视图阻塞、放弃写入和重试。

固定环形区在首次使用时整块分配，短提示可能增加实际在用字节。上述差值仅为
工作区预算，未计模型、设备池和宿主开销，也未验证吞吐或外部基线提升。

## 按消费者回收历史页

2026-12-21 在 RTX 5060 Ti 上使用同一份 BF16 合成解码器，比较完整重算、
保留全部历史的增量计划和显式设置 `--window-history` 的增量计划。
[双入口记录](../replays/evidence/graph-checkpoint/window/retention.json)包含实际计划、
原始交替计时、输出摘要和单独的内存探针。可用下节的 graph_window 命令复验。

窗口 17，页宽 16，输入 256 个词元，生成 17 个词元，每轮预填充最多 16 行。
最终解码步在同一分数算子处记录以下数值。K 和 V 共用一个生产者，仅计一次。
Torch 与 ONNX 包读数相同。

| 测量项 | 完整历史 | 有界历史 |
| --- | ---: | ---: |
| 首个可读页号 | 0 | 15 |
| 可读页数 | 17 | 2 |
| 共享状态含目录的分配字节 | 9216 | 1536 |
| 会话分配器在用字节 | 276736 | 269056 |

释放的 7680 字节可在原会话内复用。绝对页目录、会话预留额度和设备池容量
不变。多页共用一块分配，较早快照或连续预填充块可能延迟实际释放。
`paged_rows.cpp` 在 CPU 和 CUDA 编译下通过快照持有、放弃写入、页号越界、
连续追加 80 行和释放后归零测试。图计划仍采用 replay 恢复，不允许截断恢复
已回收的页。超出证明范围、采样状态和跨无限制 GQA 读者的声明均被拒绝。

两种来源、三种执行方式在 15 和 34 个提示词元的逐位置诊断中与 Torch
参考最大绝对误差均为 0。32、128、256 个提示词元下计时请求的生成词元
与参考一致。相对保留全部历史的增量计划，耗时中位数比值为 0.33 到 1.65，
存在回退。计时含多页预填充，不能作为默认加速或外部性能达标的依据。

## 静态滑动窗口的增量执行

2026-12-21 在 RTX 5060 Ti 上验证 BF16 显式注意力。原有检查要求下三角全部
有限，滑动窗口会触发完整重算。新检查允许历史键被负无穷屏蔽，同时要求所有
未来键不可见、每行至少一个有限值。共享权重只在一次分析或装载内复用检查结果。
设备装载按最多 256 KiB 的整行块读回掩码，取代逐行同步复制。

[双层前缀回放](../replays/evidence/graph-checkpoint/window/prefix.json)覆盖严格因果、
有限偏置、无掩码和窗口宽 4。35 个位置逐前缀测试中，窗口模型每层累计的
分数元素从 14910 降到 630，单步分数缓冲从 2450 降到 70 字节。Torch 与 ONNX
对两种执行方式和原始参考的最大绝对误差均为 0。伪造未来可见、可见区域含
NaN 或正无穷、整行被屏蔽的增量声明均被拒绝。

[合成解码器计时](../replays/evidence/graph-checkpoint/window/paired.json)使用相同
权重、worker 和输入，容量 513，窗口 17。先用服务和 Rust SDK 核对两组
逐位置全词表输出及 7 行分块预填充，再用常驻服务各预热两对、交替运行十对。
下表为单请求生成 17 个词元的端到端中位数，单位毫秒，所有生成词元与
Torch 完整前缀参考一致。Torch 包先启动重算进程，ONNX 包反向启动。

| 提示长度 | Torch 重算 | Torch 增量 | ONNX 重算 | ONNX 增量 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 2.197 | 1.127 | 1.945 | 0.801 |
| 128 | 6.638 | 1.622 | 6.470 | 2.001 |
| 256 | 19.845 | 2.856 | 18.597 | 3.831 |

这些差异包含预填充分块和跨步复用，不能归因于窗口内核或外部引擎对比。
当前执行仍保留全部历史并遍历当前前缀。复验可在 MuxRT 根目录执行以下命令。

```sh
planner="$AXONMILL/axonmill/compilers/prefix.py"
python -m builders.graph.check_prefix "$HOST" "$WORKER" --optimizer "$planner"
python -m replays.benchmarks.graph_window "$HOST" "$WORKER" "$planner"
```

## 转置权重与旋转位置编码分块

2026-12-21 对照 1d1e6acc。移除 Torch 解码器整块转连续、空间模型独立分片和
ONNX 外置参数整表解码分支。Torch 两个任务复用同一个读取器，ONNX 半表展开
复用外置矩阵的文件版本和范围检查。旋转位置编码按行复制原始字节。
内嵌 ONNX 参数仍需框架解码，Torch 导出图仍需加载原程序。

[完整导入记录](../replays/evidence/graph-checkpoint/import-stream/rss-strided.json)
使用 128 MiB BF16 转置权重和同一个 CUDA worker。两轮互换顺序，每次重启
Python。进程峰值 RSS 中位数从 906.5 降到 787.1 MiB，五个部署文件逐字节
相同。这个负载专门覆盖非连续权重，不能外推为常规模型或推理显存收益。

复验时将 WORKER 指向同一个可执行文件。以下命令从 MuxRT 根目录运行。

> Historical example retired. See revision 795d1c3a for the original procedure.

SmolLM2-135M-Instruct（容量 35）经 Torch 与外置 ONNX 两种来源、新旧导入器
四次生成相同的 483 节点图及 269038976 字节权重。新包的两份 AxonMill 增量
计划一致。RTX 5060 Ti 上关闭 Python 搜索路径后，8 个请求共 58 个位置的
全词表诊断与生成词元一致，非法词元请求不影响其余请求。
DDPM CIFAR-10 的两个入口与检查点逐块比对后均得到相同的 185 个节点。

## 共享表的投影与动态转置

2026-12-21 在 RTX 5060 Ti 上用 BF16 验证 35 个位置、48 个词元和 16 维
特征的因果注意力样例。输入嵌入和输出头共享一份 1536 字节的权重。
`builders.graph.check_generation` 的 `transposed_head_check` 比较 Torch
导出图和标准 ONNX 的完整前向，再经 AxonMill 生成计划，分别走服务和 Rust SDK。
另用 AxonMill 的 opset 23 外置权重导出器复核显式 Transpose 与 MatMul。

两种来源均得到 7 个节点、2 个常量（嵌入表与因果掩码）。仅保留动态键转置
n1，历史引用 n0，末行投影为 n6。两组提示长度为 3 和 18，分别生成 25 和
13 个词元。外置权重回放中，完整前向及 57 个前缀位置的全词表 logits 与
Torch 参考最大绝对误差均为 0。此结果只覆盖当前样例。

共享表投影不再执行独立的常量转置。其他消费者仍可读取同一份转置结果。
移除没有调用方的物化图 `Graph.bind`，延迟读取归 `SourceGraph` 管理，
物化图保留 `weight` 和 `bind_chunks`。回归覆盖超出投影行数限制、非单位
缩放和第三个输入。旧包的版本和装载路径不变。

本轮 `builders.graph.check` 与 `builders.graph.check_generation` 均通过。
后者另用 6 组生成输入，对两个来源分别运行增量和重算，每种组合检查
141 个位置，最大绝对误差为 0。外置 ONNX 导出器对应 AxonMill 3555f5b。

## 固定计划与混合计划联合验收

2026-12-21 在 RTX 5060 Ti 上对照 815c9763 与一个实验版本。实验把只依赖
输出形状的合批判断缓存到计划里。CPU 和 CUDA 行隔离测试通过，诊断的全词表
输出与各批生成结果一致。交换进程顺序后收益不稳定，已撤回实验代码。
初测期间有编译和测试任务，下面只列独立复测的[原始数据](../replays/evidence/graph-checkpoint/planned-group/)。

固定 SmolLM2 BF16 权重、4 个会话、每会话 4 MiB。每组 8 个请求，预热两对，
交替运行十对。表中为旧版与实验版整批耗时中位数之比，括号中为实验版获胜次数。
混合组按初始长度 5 和 10 选择候选计划，每个 worker 都须实际跨计划合批。

| 负载 | 旧版先启动 | 实验版先启动 |
| --- | ---: | ---: |
| 单计划，生成 16 个词元 | 0.9543 (0) | 0.9929 (7) |
| 单计划，生成 8 个词元 | 0.9994 (5) | 0.9442 (0) |
| 混合计划，2 比 2 | 1.0001 (8) | 1.0272 (6) |
| 混合计划，1 比 3 | 0.9945 (4) | 0.9940 (5) |

在 AxonMill 中令 D 指向上面的数据目录，运行以下命令。每组在两个方向都要求
比值大于 1 且胜场过半。本次未通过。这是内部回归检查，不能推断相对其他引擎
的 prefill 或 decode 提升。

```sh
python -m axonmill.compilers.compare_workers "$D/pbase.json" "$D/pnew.json" \
  --routed "$D/mbase.json" "$D/mnew.json"
```

## 只读复用已提交状态

在 RTX 5060 Ti 上固定 DDPM CIFAR-10 权重、240 个物理节点、FP32、4 个会话与相同输入，对照 97c92fac 和新版 worker。串行与四路合批的 [8 个请求共 20 步](../replays/evidence/denoise-plan/recurrent-input/states.json)逐步 FP32 latent 哈希和最终 RGB 完全一致。另用 SDK 和共享调度器验证了 5 个请求。CPU 回归覆盖缓存计划、不同请求、失败重试、快照恢复和不兼容形状。

[两步记录](../replays/evidence/denoise-plan/recurrent-input/pressure.json)显示每个请求从第二步开始省去一次 12,288 字节的设备内复制。首步仍需初始化。AxonMill 4030dcc 估算续步临时张量峰值减少同样的字节数，每会话预留保持 31 MiB。

下表为旧版和新版交替运行各 10 次的四请求总耗时中位数，单位为毫秒。

| 合批宽度 | 各请求步数 | 旧版 | 新版 |
| --- | --- | ---: | ---: |
| [1](../replays/evidence/denoise-plan/recurrent-input/batch1.json) | 4、3、1、2 | 215.13 | 216.28 |
| 1 | 3、3、3、3 | 259.32 | 259.64 |
| [4](../replays/evidence/denoise-plan/recurrent-input/batch4.json) | 4、3、1、2 | 119.59 | 119.46 |
| 4 | 3、3、3、3 | 115.55 | 115.79 |

三组略慢，一组略快。未证明端到端提速或显存峰值降低。本次仅比较 MuxRT 的两个版本，尚未对比 SGLang Diffusion。

## 连续首段免建页表

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#首段历史直接寻址)使用 RTX 5060 Ti、BF16、同一组权重和执行计划。基线为 7df52f69。AxonMill f2cec25 从实际分块和状态组数计算每轮应有的建表内核次数，用 CUPTI 逐轮核对，包含一次预热和四次正式请求。下表记录每个请求预填充阶段的调用数。每个页面含 16 行，一次新分配可以覆盖多页。

| 部署 | 8 token 旧版 → 新版 | 144 token 分块 | 144 token 旧版 → 新版 |
| --- | ---: | --- | ---: |
| [SmolLM2-135M Torch](../replays/evidence/graph-checkpoint/direct-first-run/smollm-torch.json) | 61 → 0 | 128、16 | 122 → 61 |
| [SmolLM2-135M ONNX](../replays/evidence/graph-checkpoint/direct-first-run/smollm-onnx.json) | 61 → 0 | 128、16 | 122 → 61 |
| [Qwen3-0.6B ONNX](../replays/evidence/graph-checkpoint/direct-first-run/qwen-onnx.json) | 57 → 0 | 64、64、16 | 171 → 114 |

后续 12 步解码均只在跨页时执行一次每状态组的映射，旧版与新版每步调用数一致。目录空间仍按容量预留。另有[四路合批对照](../replays/evidence/graph-checkpoint/direct-first-run/batch.json)覆盖跨页和未跨页请求混合执行。

通用矩阵乘的回归曾发现连续历史起点被当前块地址覆盖。修复后 `builders.graph.check_generation` 在 Torch、ONNX 两种输入的增量和重算路径各验证 6 个样例、141 个位置，对参考模型的 logits 最大绝对差值为 0。另测了非对齐暂停、继续、取消、错误回滚及首段包含多页时的映射重试。此数值结论限于测试图。

SDK 另以 8、16、128、512 token 做双向计时，每个方向各测 24 对。旧版与新版的全词表短输入诊断、各长度的生成 ID 和前八候选分数一致。预填充加速比范围 0.949 至 1.065，解码 0.987 至 1.020。SmolLM2 Torch 的 16 token 预填充分别为 0.949 和 1.053。顺序变化可使结论反转，未证明端到端稳定提速。测试没有与外部引擎比较。

## BF16 短提示与尾块投影校准

[实验与验收摘要](../replays/evidence/graph-checkpoint/short-prompt-depth.json) · [复现入口](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单流-bf16-投影的八输出布局)

在 RTX 5060 Ti 上先测试强制加深加载的实验 worker。每种部署交换新旧顺序，在 16、128、512 token 下各测 24 对。16 token 的 Qwen3-0.6B 预填充加速比分别为 1.037 和 1.006，SmolLM2-135M 的两份部署均出现正反方向结论不一致。该实验 worker 未作为默认实现发布。

最终 worker 保留原默认深度。对照旧版核对三份部署的 17 个位置全词表 logits 和 8、16、17、144 token 输入各 17 个生成位置的前八项及生成 ID，结果一致。另有 220 组八输出投影形状的两种候选通过逐位和边界检查。记录中 logical_graph_sha256 来自 mapping.json，工作进程对照的 graph_sha256 来自归一化部署清单。

用 AxonMill f016164 验证 10 组校准。SmolLM2 的 ONNX 部署测 2、4、16 token，Torch 部署测 16。Qwen3 的 ONNX 部署测 2、4、8、16、17、144。144 分为 64、64、16 行，末块 3072 到 1024 的投影累计从 818.14 微秒降至 779.53 微秒，未达到独立核验要求的 5% 降幅。10 组均未发布缓存。未证明整体吞吐提升。

## 外置 ONNX 大矩阵分块导入

固定同一个 CUDA worker，对照 be56763a 和新版构建器。AxonMill 5cb9b09 导出容量 528、BF16、opset 23 的两个解码器。按旧、新、新、旧顺序分别在独立 Linux 进程导入。[原始峰值、制品摘要和检查点核对记录](../replays/evidence/graph-checkpoint/external-chunks.json)覆盖模型图、外部权重和部署包中所有文件。两版输出逐文件相同。

| 模型 | 旧版峰值 RSS 中位数 | 新版峰值 RSS 中位数 | 核对的检查点参数张量 |
| --- | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 110.5 MiB | 60.8 MiB | 272 |
| Qwen3-0.6B | 353.7 MiB | 61.0 MiB | 311 |

核对参数时单独标记了旋转位置编码的 cos 和 sin 派生表。两表参与文件摘要，未独立验证生成公式。RSS 仅覆盖导入进程，排除原生检查子进程。未测推理速度或 GPU 显存。[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#外置矩阵分块导入)

## 双入口直接写入部署权重

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#按首个消费者装入权重)。固定 cd181bab 的 CUDA worker，比较该提交与新版构建器。SmolLM2-135M-Instruct，BF16，容量 528。用 AxonMill 导出 Torch 图和带外部权重的 ONNX，再把同一份 ONNX 合并为内嵌权重对照。每个输入按旧、新、新、旧顺序在独立 Linux Python 进程运行。下表为构建器自身峰值常驻内存中位数，不含子进程和 GPU 显存。

| 输入及逐次记录 | 原版 MiB | 新版 MiB | 降幅 |
|---|---:|---:|---:|
| [Torch 导出图](../replays/evidence/graph-checkpoint/import-stream/rss-pt2.json) | 1177.5 | 920.8 | 21.8% |
| [ONNX 内嵌权重](../replays/evidence/graph-checkpoint/import-stream/rss-inline.json) | 825.8 | 570.1 | 31.0% |
| [ONNX 外置权重](../replays/evidence/graph-checkpoint/import-stream/rss-onnx.json) | 315.0 | 110.6 | 64.9% |

每种输入各自的新旧部署逐文件相同。三种输入的原生图和权重摘要一致。AxonMill c4a380e 在单次顺序读取中核对 272 个检查点参数，把两个派生旋转表计入摘要。相同的贪心计划启用 `--skip-prompt-logits`，分别从 Torch、外置 ONNX 和未优化基础包生成部署。使用从零递增的 16、128、257、512 个提示 ID，每次生成 17 个 ID。[部署清单和生成摘要](../replays/evidence/graph-checkpoint/import-stream/identity.json)一致。

[原生回归](../replays/evidence/graph-checkpoint/import-stream/graph.log)和[前缀回归](../replays/evidence/graph-checkpoint/import-stream/prefix.jsonl)通过。独立 ONNX 输入删除外置文件后仍可通过服务和 SDK 执行。DDPM CIFAR‑10 的 Torch 和 ONNX 两种输入均重建出与原模板逐字节相同的 185 节点描述。该检查只覆盖去噪图导入。

[另一次容量 32 的检查点回归](../replays/evidence/graph-checkpoint/import-stream/checkpoint.json)在两个子进程中分别禁用另一套框架，使用正式导入器生成部署。两种来源、增量和重算四条执行路径对齐 128 个位置，原生路径之间最大绝对误差为零。与默认 Torch 参考相比，有 1 个位置的首选 ID 不同，8 个提示有 1 条生成序列不同。仍需独立验收模型精度。

## 按输入宽度选择单流投影

以 a234c4d8 为对照。设备后端根据输入宽度、输出网格和多处理器数选择投影布局。八输出布局现在也覆盖能被 192 整除的输入宽度，最低宽度降至 512。单行默认加载组从 16 个片段改为 4 个。打包不改变模型文件和线上接口。[CUDA 检查](../replays/evidence/graph-checkpoint/decode-grid/verify.log)逐位核对 220 种八输出形状、两种候选与行尾保护值。另验证 13 种原有投影形状。[生成回归](../replays/evidence/graph-checkpoint/decode-grid/generation.log)覆盖两种来源的追加与重算。

[复现方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单流-bf16-投影的八输出布局)。RTX 5060 Ti，BF16，容量 528，SmolLM2 上限 128，Qwen3 上限 64。每份部署只替换执行器。提示从 ID 1024 递增，长度为 16、128 和 512。正反启动各测 24 对。AxonMill 78a2fab 逐对复算，下表为六组后续 16 词元的吞吐提升范围。每组用对照与新版耗时中位数之比计算。

| 制品 | 解码提升 | 新版解码更快的对数 | 计时样本 |
|---|---:|---:|---|
| [SmolLM2-135M ONNX](../replays/evidence/graph-checkpoint/decode-grid/summary.json) | 8.1%～11.1% | 144 / 144 | [正序](../replays/evidence/graph-checkpoint/decode-grid/forward-verified.json) · [反序](../replays/evidence/graph-checkpoint/decode-grid/reverse-verified.json) |
| [SmolLM2-135M Torch](../replays/evidence/graph-checkpoint/decode-grid/pt-summary.json) | 8.7%～10.5% | 144 / 144 | [正序](../replays/evidence/graph-checkpoint/decode-grid/pt-forward-verified.json) · [反序](../replays/evidence/graph-checkpoint/decode-grid/pt-reverse-verified.json) |
| [Qwen3-0.6B](../replays/evidence/graph-checkpoint/decode-grid/qwen-summary.json) | 2.1%～2.7% | 141 / 144 | [正序](../replays/evidence/graph-checkpoint/decode-grid/qwen-forward-verified.json) · [反序](../replays/evidence/graph-checkpoint/decode-grid/qwen-reverse-verified.json) |

每份制品的新旧生成 ID 和各生成位置 Top‑8 分数一致，独立短提示的 17 个位置全词表摘要一致。首词耗时均未通过全部长度、两个方向同时改善的检查。SmolLM2 ONNX 单独采集 512 词元的 CUPTI 记录，核对每次投影启动。16 步解码投影合计从[22.03 毫秒](../replays/evidence/graph-checkpoint/decode-grid/old-profile.json)降到[18.89 毫秒](../replays/evidence/graph-checkpoint/decode-grid/new-profile.json)。

[外部复验](../replays/evidence/graph-checkpoint/decode-grid/external.json)使用下节同一随机输入和 ABBA 配置。三个提示长度下新版分别为 549、548、503 词元每秒，vLLM 为 729、729、715。峰值采样仍为 546 / 628 MiB。24 条生成序列与上次 MuxRT 记录完全一致，仍有 7 条与 vLLM 不同。512 词元的首词为 13.87 / 6.15 毫秒。长提示、解码与任务精度的发布门槛仍未通过。

## 中间提示块的词表投影

[外部基线](../replays/evidence/graph-checkpoint/prompt-logits/external.json)使用 MuxRT 534a0fd2 与 vLLM 0.35.0。RTX 5060 Ti，SmolLM2-135M-Instruct，单流，BF16 权重和 KV，核对 272 个参数，未剪枝、未量化、未启用推测解码。运行 `replays.benchmarks.graph_baseline` 并启用 `--capture-lengths`。按 ABBA 顺序启动，固定随机种子，每次预热后计时 24 条请求。首词包含客户端和引擎开销，解码按后续 15 个词元计。

| 提示长度 | 首词 ms，MuxRT / vLLM | 解码词元每秒，MuxRT / vLLM |
|---:|---:|---:|
| 16 | 2.42 / 5.56 | 501 / 729 |
| 128 | 3.32 / 5.66 | 504 / 730 |
| 512 | 13.89 / 6.47 | 461 / 716 |

两次启动的峰值采样均为 546 / 628 MiB。各引擎内部生成稳定，跨引擎有 7 条序列不同。随机提示仅检查生成差异，无法证明任务准确率。长提示首词及全部解码指标均未达标。

另用同一新版执行器比较默认计划与 AxonMill 02f4a3b 的 `--skip-prompt-logits`。容量 528，块上限 128，会话预留均为 25 MiB。运行 `graph_layouts --compare-plans 16 128 512`，三轮分别指定下表的 `--token-start`。各组生成 ID 和生成位置 Top‑8 完全相同，另核对短提示 17 个位置的完整词表。下表为长度 512 的中位数。

| 起始 ID | 首词 ms，默认 / 候选 | 后续 16 词元 ms，默认 / 候选 |
|---:|---:|---:|
| [0](../replays/evidence/graph-checkpoint/prompt-logits/sdk0.json) | 14.16 / 13.62 | 34.77 / 34.76 |
| [1024](../replays/evidence/graph-checkpoint/prompt-logits/sdk1024.json) | 14.26 / 13.85 | 34.76 / 34.84 |
| [2048](../replays/evidence/graph-checkpoint/prompt-logits/sdk2048.json) | 14.05 / 13.74 | 34.93 / 34.88 |

用 AxonMill 的 `graph_profile --prompt-tokens 512 --decode-steps 16 --verify-projections` 单独核对 CUPTI。[默认](../replays/evidence/graph-checkpoint/prompt-logits/control-profile.json)与[候选](../replays/evidence/graph-checkpoint/prompt-logits/skip-profile.json)的词表投影在预填充时由 4 次降到 1 次，合计从 556 降至 139 微秒。解码均为 16 次。三份报告交给 `select_decoder --max-session-mib 25 --route-lengths --shared-worker`，两阶段没有持续共同改善，保留默认计划。[生成回归](../replays/evidence/graph-checkpoint/prompt-logits/generation.log)覆盖跨页续传、同批中部分请求跳过投影、诊断恢复和非法计划。

## 跨请求分页注意力

以 d57959a6 为对照。CUDA 图执行器复用单请求的因果注意力计算，每个请求继续拥有自己的页表、有效长度、起点和输出地址。同一节点的八查询块与尾部按实际参与请求分别组织，最多两次启动。合批使用直接读取页表的路径，单请求仍可按上下文长度在共享内存中暂存 V。未增加会话预留。

RTX 5060 Ti，BF16，四路合批，每组八个请求。每个模型保持权重、逻辑图、部署配置和宿主一致。Torch 制品先启动旧版，ONNX 制品先启动新版，每个负载预热两对，之后交替测量十对。下表是预热后整批请求的耗时中位数。两个生成长度使用的提示集合不同。

| 检查点与来源 | 生成 16 个词元，原版 → 新版 ms | 生成 8 个词元，原版 → 新版 ms |
|---|---:|---:|
| [SmolLM2-135M Torch](../replays/evidence/graph-checkpoint/batch-attention/pt2.json) | 92.13 → 79.94 | 48.41 → 41.39 |
| [SmolLM2-135M ONNX](../replays/evidence/graph-checkpoint/batch-attention/onnx.json) | 91.82 → 81.09 | 47.74 → 41.36 |
| [Qwen3-0.6B Torch](../replays/evidence/graph-checkpoint/batch-attention/qwen-pt2.json) | 168.97 → 158.13 | 89.83 → 83.58 |
| [Qwen3-0.6B ONNX](../replays/evidence/graph-checkpoint/batch-attention/qwen-onnx.json) | 169.50 → 158.78 | 88.95 → 84.49 |

AxonMill 对 [SmolLM2](../replays/evidence/graph-checkpoint/batch-attention/summary.json) 和 [Qwen3](../replays/evidence/graph-checkpoint/batch-attention/qwen-summary.json) 分别复算，80 对中新版全部更快。按下节 graph_batch 的命令复现。另用相同请求和绑定跟踪采集 SmolLM2 的 CUPTI 记录。AxonMill 2df5877 的 batch_attention 将实际启动次数与各节点的参与数及输出摘要核对。[两种入口的活动统计](../replays/evidence/graph-checkpoint/batch-attention/activity.json)均显示，两个负载的注意力启动次数分别由 3870 降至 990、1980 降至 510。采集过程未计入上表。

[长提示复验](../replays/evidence/graph-checkpoint/batch-attention/long.json)使用 SmolLM2、容量 528、默认贪心计划、四个请求。按 graph_batch.paired 正反启动各测十对。提示长度 509、510、511、512 时，生成 17 个词元的两轮耗时比分别为 1.089 和 1.101。长度 16、128、257、512 混合时分别为 0.983 和 1.006，未能稳定提速。以上只比较同一引擎的版本，未分离首词和解码耗时，不作为外部性能门槛的证明。

[生成回归](../replays/evidence/graph-checkpoint/batch-attention/generation.log)通过 builders.graph.check_generation 核对 64 和 128 两种头宽。每种头宽测试 12 个不同提示，长度从 3 到 1022，每个生成 4 个词元。逐位置完整 logits 和生成结果与串行一致，覆盖跨页、完整块与尾部同时出现以及最后一页。Torch 与 ONNX 在追加和回放模式下各验证 141 个位置，最大绝对误差为零。

## 通用执行器的主机调度开销

以 b817dee3 为对照。合批参数和默认分组的容器由一次调度持有，空形状与显式分组仍分开。阶段首次使用缓存时建立页宽和可复用槽索引，后续按不同页宽分别判断边界。会话内存区间保存持有者计数，删除每次分配单独创建的 Lease。缓冲持有共享的会话存储，最后一个引用释放才归还区间。沿用工作进程序列化操作和释放的约定，设备后端负责流顺序。

[主机测试](../replays/benchmarks/dispatch.cpp)使用两个固定槽和 256 个整数加一节点，每次求值检查终值。GCC 12.3，分别使用基线和当前版本的头文件编译同一测试。两版交替先后运行 12 对，每组预热 10 步、计量 500 步。[原始数据](../replays/evidence/graph-checkpoint/dispatch/cpu.jsonl)统计 Linux 链接器捕获的标量 operator new 次数及每轮平均耗时，下表给出各轮中位数。

| 合批宽度 | 每步调用次数，原版 → 当前 | 每步微秒，原版 → 当前 |
|---|---:|---:|
| 1 | 806 → 39 | 17.94 → 13.63 |
| 4 | 2702 → 147 | 54.33 → 41.85 |
| 8 | 4119 → 285 | 85.51 → 74.60 |

**未通过 GPU 稳定提速验收。** RTX 5060 Ti 上固定 SmolLM2 BF16 的图、权重、四路合批和每会话 1 MiB 预留。[Torch 制品正序](../replays/evidence/graph-checkpoint/dispatch/pt2.json)和[ONNX 制品反序](../replays/evidence/graph-checkpoint/dispatch/onnx.json)均各跑两种八请求负载，每种交替计时十对。生成 16 个词元的两轮耗时中位数分别从 93.19、92.40 ms 降至 88.33、91.59 ms。生成 8 个词元时分别从 48.56、48.01 ms 变为 47.21、49.37 ms。AxonMill 0a43677 [联合核验](../replays/evidence/graph-checkpoint/dispatch/summary.json)确认两轮输出、诊断和制品身份匹配，未满足每组都提速且多数配对更快的条件。主机微基准不能替代 GPU 端到端性能或外部引擎对比。

CPU 和 CUDA 均通过 tests.plugins.native_execution_plan、tests.plugins.native_tensor_batch。覆盖跨池持有、页宽 2/3/2 的边界组合、分组失败隔离和游标恢复。buffers 和 paged_rows 另通过 AddressSanitizer 与 UndefinedBehaviorSanitizer。[双入口生成](../replays/evidence/graph-checkpoint/dispatch/generation.jsonl)每种模式检查 141 个位置，最大误差为零。[DDPM](../replays/evidence/graph-checkpoint/dispatch/ddpm.jsonl)的三步 RGB 结果和尺寸保持一致。

```sh
c++ -O3 -std=c++17 -I "$SOURCE/src/platform/native/include" -Wl,--wrap=_Znwm replays/benchmarks/dispatch.cpp -o "$BIN"
"$BIN"
python -S -m replays.benchmarks.graph_batch "$HOST" "$PT2_BEFORE" "$PT2_AFTER" --compare-workers > pt2.json
python -S -m replays.benchmarks.graph_batch "$HOST" "$ONNX_AFTER" "$ONNX_BEFORE" --compare-workers > onnx.json
PYTHONPATH="$AXONMILL" python -S -m axonmill.compilers.compare_workers pt2.json onnx.json
```

## 末端投影分支候选

**保留默认计划。** AxonMill a01dab9 的 `--terminal-projections` 可继续将末行需求传至最后一个注意力输出投影和后续门控前馈分支。MuxRT 根据逻辑图检查依赖与历史边界，再绑定实际融合后的算子。当前在 RTX 5060 Ti 上没有一个测试长度能在三组输入中重复通过首词和后续生成两项筛选。

- 按下节回放方式增加该开关。与删除整个 `last_rows` 字段对照，SmolLM2-135M-Instruct、Qwen3-0.6B 的 Torch 与 ONNX 包各有 9 个实际执行节点从 136 行降到 16 行。[四组回放](../replays/evidence/graph-checkpoint/terminal-projections/rows.jsonl)各覆盖 272 个采样位置，生成 ID 与前八名分数相同。只比较采样位置，不代表完整词表的数值都相同。
- 性能对照使用同一 SmolLM2 BF16 基础包，容量 528，按默认贪心计划和增加开关的计划分别打包。均保留末行词表投影，默认计划也保留末端残差与 RMS 缩减，每会话均预留 25 MiB。[整次请求正序](../replays/evidence/graph-checkpoint/terminal-projections/timing0.json)和[反序](../replays/evidence/graph-checkpoint/terminal-projections/timing1.json)使用 graph_batch.paired。每个长度分别生成 1 和 16 个词元，预热两对后交替测量十对。128 词元输入、生成 1 个词元时两轮均为默认计划更快。
- 原生 SDK 另测首词和随后 16 个词元。每个长度每组交替 24 对，依次使用[起始 ID 0](../replays/evidence/graph-checkpoint/terminal-projections/sdk0.json)、[1024](../replays/evidence/graph-checkpoint/terminal-projections/sdk1024.json) 和 [2048](../replays/evidence/graph-checkpoint/terminal-projections/sdk2048.json)。512 词元时三组首词分别快 14、15、17 对，后续生成分别快 14、14、8 对。三组联合筛选不生成路由。所有测量仅比较 MuxRT 内部计划。

```sh
for start in 0 1024 2048; do
  python -S -m replays.benchmarks.graph_layouts "$HOST" "$CONTROL" "$CANDIDATE" \
    --compare-plans 16 128 512 --token-start "$start" > "sdk$start.json"
done
PYTHONPATH="$AXONMILL" python -m axonmill.compilers.select_decoder \
  sdk0.json sdk1024.json sdk2048.json --max-session-mib 25 --route-lengths --shared-worker
```

最后一条命令在本组证据上应拒绝候选并提示保留对照。

## 贪心生成末行依赖

AxonMill 0e97ac1 逆向分析词表投影之前的逐行依赖，MuxRT 验证并绑定 `last_rows`。仅从相同计划中移除此字段作为对照，两个版本都保留末行词表投影。RTX 5060 Ti、BF16、合批上限 4，提示长度依次为 1 到 16，各生成 17 个词元。在原生运行时使用 bindings 记录实际行数。[四组结果](../replays/evidence/graph-checkpoint/terminal-rows.jsonl)中，SmolLM2-135M-Instruct 的 n480、n481 和 Qwen3-0.6B 的 n504、n505 分别从 136 行降到 16 行。两个模型各自在 Torch 与 ONNX 下的输出摘要一致，且与对应对照一致。行数只统计末端残差与 RMS 两个算子，不能据此推算端到端加速比。

复现时用各来源未应用计划的基础包和相同 worker，按来源填写 pt2 或 onnx。

```sh
python -I "$AXONMILL/axonmill/compilers/prefix.py" "$BASE" "$PLAN" --greedy
python -S -m replays.benchmarks.graph_terminal_rows "$HOST" "$WORKER" "$BASE" "$PLAN" --source "$SOURCE"
```

另由 builders.graph.check_generation 检查空列表、非连续节点、错误顺序和非法算子拒绝，在单请求和四路合批下核对跨页末行及完整诊断。Torch 与 ONNX 两类入口在追加和回放中各检查 141 个位置，最大绝对误差为 0。

## CUDA 权重上传

[设备层实现](../src/plugins/devices/cuda/native/include/muxrt/weight_upload.cuh)统一分块、文件排序与暂存。图执行器、DDPM、SD15、Dense 和复用 Dense 的 Omni 最多使用四个读取线程，单块上限依次为 256 KiB、1 MiB、2 MiB、4 MiB、4 MiB。Whisper 串行读取普通主机内存块并在设备端转换。上限仅指传输缓冲。[设备测试](../src/plugins/devices/cuda/native/tests/weight_upload.cu)覆盖多文件、非连续区间、尾块、强制页锁定分配失败、越界、目标重叠与截断。

以 07445377 为对照，RTX 5060 Ti 上六个检查点的检查结果、步数和输出摘要与前次记录相同。[三组生成结果](../replays/evidence/graph-checkpoint/weight-upload/native.jsonl)及[三组加载计时](../replays/evidence/graph-checkpoint/weight-upload/paired.jsonl)均由 checkpoint_reader.py 生成。计时组选用 --profiles whisper ddpm sd15 --load-pairs 10。先核对输出，再交替先后顺序，每次启动新进程，固定池准备后从 load 到 fixed_ready 计时，包含进程通信。未清理系统文件缓存。以下为中位数。

| 检查点 | 原版 ms | 当前 ms | 当前更快的对数 |
|---|---:|---:|---:|
| Whisper Tiny | 45.61 | 45.01 | 5/10 |
| DDPM CIFAR-10 | 49.64 | 39.24 | 10/10 |
| Stable Diffusion 1.5 | 386.75 | 266.61 | 10/10 |

Whisper 首轮使用页锁定内存时从 43.96 增至 48.02 ms，改回普通内存后未见稳定差异。上述数据仅衡量加载。未据此判定预填充、解码或相对 SGLang 的性能。

[图回归记录](../replays/evidence/graph-checkpoint/weight-upload/graph.log)覆盖 Torch 与 ONNX。两种来源各在追加和回放模式下核对 141 个位置。SmolLM2-135M-Instruct 的两个 BF16 包分别以长度 1 至 16 的提示各生成 17 个词元，输出与[已有记录](../replays/evidence/graph-checkpoint/shared-worker/replay.json)一致。AxonMill 独立保存离线参数校验证据，见其 ad063a9 提交中的 evidence/checkpoint-memory。

## 分片权重与双入口制品核验

[四组核验记录](../replays/evidence/graph-checkpoint/indexed-weights.jsonl)。以 SmolLM2-135M-Instruct 的原始单文件检查点为对照。按参数名称排序，将偶数和奇数位置分别写入两个临时 SafeTensors 分片并生成索引。AxonMill 6cea495 分别对 Torch 和 ONNX 导入的 BF16 增量包逐张量核验，MuxRT 的 graph_baseline.check_package 在容量 32 下独立复算检查点、配置、逻辑图和制品权重摘要。四组均覆盖 272 个参数。不同分片布局产生不同检查点摘要，制品的图和权重摘要不变。此处只验证输入与制品的对应关系。

另对 c8fbb02f 的原生读取器运行 Dense 的 w8_layout.py 和 mixed_layout.py。使用本机 0.2.0-rc36 的 native-chat 宿主和新编译插件，混合 BF16/W8 合成负载在短、长两种提示下各生成八个词元，与 CPU FP64 参考序列一致。没有验证 FP4 性能。

## 原生权重读取器迁移

以 85486130 为对照，从独立源码目录构建 Dense、Omni、SD15、Whisper 和 DDPM 五个 CUDA 插件。相同 RTX 5060 Ti、原始检查点及请求下，逐一比较检查结果、执行步数和完整输出的 SHA-256。回放工具在结果不一致时终止。[六组通过记录](../replays/evidence/graph-checkpoint/native-weights.jsonl)只保存匹配后的摘要。

| 检查点 | 输入 | 对比项 |
|---|---|---|
| Whisper Tiny | 一秒静音 | 词元与截断标志 |
| DDPM CIFAR-10 | 种子 42，三步 | RGB 与尺寸 |
| Stable Diffusion 1.5 | 固定文本，种子 42，两步 | RGB 与尺寸 |
| Qwen2.5-Omni-3B | 纯红图像、一秒静音和文本词元 | 生成词元 |
| SmolLM2-135M-Instruct、Qwen3-0.6B | 相同四个词元 | 八个生成词元 |

在两个源码版本下分别运行以下构建循环，令 PLUGINS 指向各自的空目录。对照时 BEFORE 和 AFTER 指向这两个插件目录。使用单卡环境，MODELS 包含回放工具列出的检查点。

```bash
for name in dense whisper sd15 ddpm omni; do
  sh "extensions/$name-cuda/build.sh" "$PLUGINS"
done
python3 -m tests.plugins.native_safetensors
python3 -m replays.benchmarks.native_stock.checkpoint_reader "$MODELS" "$BEFORE" "$AFTER"
```

CPU 测试覆盖文件长度、头部上限与对齐、重复键、整数类型、形状乘积溢出、覆盖空洞、重叠、尾部数据、类型及布局。当前读取器支持插件使用的非空、整字节元素张量，校验整个分片，包括未上传的张量。文件校验不证明任务准确率，本轮未测量加载速度或量化模型的数值一致性。

## 双入口权重绑定

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#双入口权重绑定)和[改动前、改动后及安装包记录](../replays/evidence/graph-checkpoint/source-bindings)。以 1216babb 为对照，使用相同的 Torch 导出图、标准 ONNX 图及 DDPM 检查点。分别禁用另一框架的 Python 导入，解包安装版构建工具后独立读取两类来源。三份记录逐字节相同。

| 负载 | 节点数 | 核对项 |
|---|---:|---|
| SmolLM2-135M-Instruct BF16 | 483 | 两种来源的逻辑图与权重摘要一致 |
| DDPM FP32 去噪单步 | 185 | 两种来源的完整插件描述摘要一致 |

额外构造一个只依赖非持久缓冲区和张量常量的 BF16 图。AxonMill fddf4b0 导出的内嵌及外置权重 ONNX 都与原始 pt2 生成相同逻辑图和 128 字节权重。用解包后的构建器将 pt2 和外置权重 ONNX 分别打包，原生 SDK 及服务各运行三组输入，最大绝对误差为零。安装包内 CUDA worker 通过 builders.graph.check，包括分支、逐节点输出、临时槽复用、投影边界及分页注意力。真实模型本项核验导入制品，未重测其生成性能或任务准确率。

## 开批时统一选择计算图

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#按开批请求统一选图)和[原始证据](../replays/evidence/graph-checkpoint/opening-batches)。RTX 5060 Ti，SmolLM2-135M-Instruct BF16，ONNX 基础图和 Torch 候选图。新工作进程在两轮阶段测量后筛出长度 5 和 10。两种路由共用这两份报告、权重和批宽 4。每批 16 个请求，每个请求生成 17 个词元。用 graph_batch.paired 预热两对后交替测量十对，直接对比两种路由。direct.json 保存原始毫秒值与顺序。

| 负载 | 逐条选图中位 ms | 开批统一选图中位 ms | 统一选图胜数 |
|---|---:|---:|---:|
| 长度 1 到 16 | 265.40 | 204.51 | 10/10 |
| 按图分组 | 202.59 | 198.65 | 6/10 |
| 同样长度交错 | 327.50 | 200.45 | 10/10 |

交错负载的诊断回放中，逐条选图在两张图上各观察到两路投影。统一选图让混合批全部使用基础图，投影达到四路。分组负载下两张图都执行了四路投影。三组输出与串行对照一致。

另将每种路由与固定四会话基础图各做一次配对实验。统一选图在交错负载上中位耗时为 206.10 ms，基础图为 204.14 ms，胜数 5/10。AxonMill b5bce59 对两种路由均保留固定基础图。此处改善只针对逐条路由的合批损失。旧工作进程、非法规则和单会话统一路由均未通过打包前检查。插入一个空输入后仅该请求报错，其余七个请求均生成 17 个词元。

## 双图共享权重与四会话合批

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#共享权重与多会话合批)和[原始记录](../replays/evidence/graph-checkpoint/multi-route)。RTX 5060 Ti，SmolLM2-135M-Instruct BF16，ONNX 基础图与 Torch 候选图。重新编译工作进程，使用已有图制品，将两个包的会话和合批宽度均设为 4，重新测量阶段报告。AxonMill 4f2f917 筛出长度 4、8、10。两种部署均预留 16 MiB 会话额度。每批 16 个请求，各生成 17 个词元，每种顺序交替测量十对。

| 请求顺序 | 单图四会话 ms | 双图四会话 ms | 双图胜数 | 基础图与候选图投影合批峰值 |
|---|---:|---:|---:|---|
| 长度 1 至 16 递增 | 205.20 | 292.21 | 0/10 | 4、0 |
| 两类长度分组 | 205.35 | 203.52 | 7/10 | 4、4 |
| 同一组长度交错 | 202.72 | 323.96 | 0/10 | 2、2 |

三组输出摘要均与逐条执行一致。交错请求减少单图内可合并的行，筛选结果保留四会话基础图。CPU 和 CUDA 原生测试覆盖两图交错、反序续算、重复游标、第三个程序及单图归属检查。实测未覆盖所有批宽或外部推理引擎。

## 共享计划的混合负载筛选

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#混合请求下选择部署)、[交替测量](../replays/evidence/graph-checkpoint/shared-worker/trials.json)及[选择结果](../replays/evidence/graph-checkpoint/shared-worker/decision.json)。沿用下节 RTX 5060 Ti 的原制品和两轮阶段报告。两种部署均限单会话，每批 16 个请求，每个请求生成 17 个词元。两种部署同时常驻，交替执行。下节为分别启动的独立实验，耗时不能跨实验配对。

| 长度分布 | 基础图中位耗时 ms | 共享图中位耗时 ms | 共享图胜数 |
|---|---:|---:|---:|
| 1 到 16 各一次 | 613.79 | 614.47 | 5/10 |
| 5、8、16 各四次，其余四种各一次 | 599.46 | 572.35 | 9/10 |

均匀分布下未观察到稳定收益。AxonMill a903fdc 重新检查阶段报告后选择基础图，MuxRT 按制品摘要和本地预算解析到 plain/deploy.json。两组输出均与跟踪回放一致。本项验证内部计划选择，未覆盖服务并发、峰值显存及外部引擎对比。

## 单进程双图共享权重

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单进程共享解码器权重)和[原始记录](../replays/evidence/graph-checkpoint/shared-worker)。RTX 5060 Ti，SmolLM2-135M-Instruct BF16。以新 worker 重测 ONNX 基础图及 Torch 候选图，AxonMill c36d048 在两轮独立输入上选出长度 5、8、16。每批包含长度 1 至 16 各一次，每个请求生成 17 个词元。以下为 12 批中位数。

| 部署 | 同时可用会话上限 | 批耗时 ms | 批后常驻显存 MiB |
|---|---:|---:|---:|
| 固定基础图 | 1 | 578.54 | 512 |
| 双实例路由 | 2 | 605.21 | 1024 |
| 单进程共享权重 | 1 | 602.30 | 512 |

共享方案相对双实例节省 512 MiB，相对固定基础图耗时增加 4.1%，保持显式启用。常驻采样不能代表峰值。该实验只比较 MuxRT 内部部署方式，尚未达到外部引擎性能验收条件。

三种部署输出摘要一致，跟踪确认共享方案每个请求的 17 步均使用预期图。另用原生 SDK 在首个词元后续写 16 个词元，16 种长度结果均与基础图一致。离线检查拒绝空集合、重复、乱序、非正、布尔、越界长度、错误计划、状态不匹配及旧 worker。Torch 与 ONNX 生成回归各覆盖增量和重放，每组 141 个位置，最大误差为零。

## 初始数组长度路由

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#按初始输入长度选择解码器计划)和[两轮测量、建议、混合回放](../replays/evidence/graph-checkpoint/decoder-routes)。RTX 5060 Ti，SmolLM2-135M-Instruct BF16，ONNX 基础计划与 Torch 组合计划。重新构建原生宿主与 SDK 后测量，未沿用旧宿主样本。每个长度分别使用两组互不重叠的连续词元，各交替测量 24 对。AxonMill f208ea4 只接受两轮的首个 ID 和后续 16 个 ID 中位耗时都下降且各自至少赢 13 对的长度。

| 输入长度 | 首词胜数，两轮 | 解码胜数，两轮 | 实际计划 |
|---:|---:|---:|---|
| 4 | 16、14 | 23、20 | 组合 |
| 5 | 15、13 | 21、17 | 组合 |
| 8 | 14、15 | 22、22 | 组合 |
| 10 | 12、12 | 21、22 | 基础 |
| 12 | 12、14 | 15、23 | 基础 |
| 16 | 13、17 | 22、24 | 组合 |

原生宿主在 PATH 无可执行程序时混合回放长度 1 到 16 的请求，4 个长度进入组合计划，其他 12 个进入基础计划。共生成 272 个 ID，与固定基础计划输出摘要相同。旧宿主拒绝新约束。调度器沿用初始输入检查，未添加模型分支。每份计划各预留一个会话，额度分别为 4 和 1 MiB。两实例各声明 705 MiB GPU 常驻额度，磁盘权重共用，设备侧未共享权重。此项验证计划选择和输出，未证明混合流量下的端到端加速，默认部署保持单计划。

## 单会话解码器分阶段筛选

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单会话解码器计划筛选)和[分组计时、复测及决策](../replays/evidence/graph-checkpoint/decoder-selection)。RTX 5060 Ti，SmolLM2-135M-Instruct，BF16，容量 32，贪心生成。对照为无融合 ONNX 计划。单独 SiLU 乘法融合与配对投影来自 Torch。组合计划增加临时槽复用和诊断分块，分别由 ONNX 与 Torch 构建，物理图、权重和工作进程摘要相同。每长度输入为从 0 开始的连续 ID，预热四对，交替测量 24 对。下表列出组合计划的 SDK 耗时中位数，单位毫秒，包含通信开销。括号内为候选胜数。

| 输入长度 | 首个 ID 对照 → 候选 | 随后 16 个 ID 对照 → 候选 |
|---:|---:|---:|
| 4 | 2.459 → 2.415（13） | 32.065 → 31.052（24） |
| 16 | 2.559 → 2.424（14） | 32.221 → 31.455（21） |
| 8 | 2.475 → 2.325（16） | 31.909 → 30.969（23） |
| 12 | 2.525 → 2.433（17） | 31.986 → 31.141（23） |
| 5 | 2.497 → 2.541（11） | 31.938 → 31.104（19） |
| 10 | 2.628 → 2.541（12） | 32.427 → 30.862（22） |

AxonMill 61ee865 对前四个长度分别评估三个候选。单独融合及配对投影均未通过。组合计划通过，Torch 复测也通过。每阶段节点由 484 减至 394，每会话预留由 4 MiB 减至 1 MiB。使用禁用 site 且清空 PYTHONPATH 的回放工具增加长度 5、10 后，首个 ID 分别退化 1.76% 和仅胜半数。六长度联合筛选保留基础计划，本地四包选取复核通过。没有更改默认执行策略。

各组全词表诊断的词表宽度为 49152，分别覆盖 17、13、11 个位置。配对结果的生成 ID 和生产形状下每步前八个分数相同。复测时同长度的诊断和分数摘要一致。只验证短输入上的计划等价性与本机 SDK 延迟，未作外部引擎对比或任务准确率验收。

## 同批宽去噪计划筛选

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#同批宽下筛选去噪计划)及[计时、六包状态回放、四份建议和选包后复验](../replays/evidence/denoise-plan/plan-selection)。RTX 5060 Ti，DDPM CIFAR-10 FP32，固定四会话、同一工作进程及权重。先从基础图与通道视图、隐式卷积及临时槽联合优化图中选择。每组预热两对，交替计时十对。下表为四请求整组完成耗时中位数，单位毫秒。

| 来源和批宽 | 各请求步数 | 基础图 | 组合图 | 耗时下降 |
|---|---|---:|---:|---:|
| ONNX 1 | 4、3、1、2 | 216.758 | 198.599 | 8.38% |
| ONNX 1 | 3、3、3、3 | 259.284 | 237.828 | 8.28% |
| Torch 4 | 4、3、1、2 | 119.619 | 101.165 | 15.43% |
| Torch 4 | 3、3、3、3 | 115.669 | 93.891 | 18.83% |

AxonMill aabf079 要求每组配对胜率超过一半且中位耗时比至少 1.03。第一轮 124 MiB 会话总预算下四组均胜出 10 对，选中组合图。第二轮用[上采样视图实验](../replays/evidence/denoise-plan/nearest-view)的 pair-shift1 和 pair-shift4，在 32 MiB 预算下均保留组合图。两轮同一物理图的每会话预留为 8 MiB，基础图为 31 MiB。预留量不代表实际峰值。

六个包在八个请求的 20 个 FP32 状态上逐步摘要一致，临时诊断程序与各自部署的 RGB 结果一致。四份建议通过本地复核。另取五个请求，在无 Python 可执行路径的环境中复验选中的两个包，输出与基础图逐字节相同。测试仅覆盖该去噪图，未与 SGLang Diffusion 对比。

## 最近邻上采样视图

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#最近邻上采样视图)和[两份计划、计时、拒绝检查及状态摘要](../replays/evidence/denoise-plan/nearest-view)。AxonMill bff85ef 识别 DDPM CIFAR-10 的节点 98、121、162。前两个由展开算子读取，最后一个由隐式卷积读取。每步省去 256 通道、边长 8、16、32 的三个 FP32 输出，共 1,376,256 字节逻辑写入。物理节点从 214 降至 211，每会话仍预留 8 MiB。该字节数按张量形状计算，未测量显存总线流量。

RTX 5060 Ti，四会话，固定工作进程对比两份计划。每组预热两对，交替计时十对。下表是最终移位实现的整组耗时中位数，单位毫秒。pair-shift 文件记录最终实现，pair1 和 pair4 记录首轮坐标除法实验。

| 图与批宽 | 去噪步数 | 对照 | 候选 | 候选更快的对数 |
|---|---|---:|---:|---:|
| ONNX 1 | 4、3、1、2 | 197.941 | 198.224 | 3/10 |
| ONNX 1 | 3、3、3、3 | 237.219 | 237.341 | 5/10 |
| Torch 4 | 4、3、1、2 | 101.202 | 100.625 | 6/10 |
| Torch 4 | 3、3、3、3 | 93.929 | 93.820 | 6/10 |

两种批宽和两份计划在八个请求的 20 个 FP32 迭代状态及 RGB 上摘要一致。原生检查拒绝三处各自的步幅变更、1×1 卷积、残差误用及一份旧槽位计划。首轮四组均略慢，最终实现仅宽度 4 略快，尚无稳定加速证据，保留显式选择。

## 分页与临时槽预留统一核算

[回归数据](../replays/evidence/graph-checkpoint/phase-reserve)。平台层 RowLayout 沿用 growth 的页对齐与目录计费，容量末尾的部分页按整页预留。状态描述保留未对齐的字节数。bind_scratch 在绑定算子前把选定布局的总大小加到已有工作区，拒绝溢出和未知临时输出。删除图解码器的手写分页公式以及图解码器和 DDPM 各自累加槽容量的循环。插件继续定义状态种类、形状与计算方式。

- 用 C++17 和平台头文件编译 tests/fixtures/execution_plan 下的 paged_rows.cpp 和 tensors.cpp，分别无参运行和传入同目录 tensors.json。验证逐页增长与整体预留相等、尾页、溢出拒绝、预算保持、未知输出、外部槽和自动布局。
- 重编 graph-cuda，运行 [check_generation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#解码器逐行算子合批)。Torch 和标准 ONNX 小图分别在增量和回放模式验证 141 个位置，最大绝对误差为零。[SmolLM2 复测](../replays/evidence/graph-checkpoint/phase-reserve/report.json)使用上一轮相同制品替换 worker，宽度 1、4 使用 ONNX，2 使用 Torch。与 [085782eb 的报告](../replays/evidence/graph-checkpoint/binding-width/report.json)相比，图、权重、诊断、生成结果摘要和每会话 1 MiB 预留均相同。4 MiB 预算下仍选宽度 4，制品复核通过。
- 重编 ddpm-cuda，按[空间算子流程](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#空间算子的覆盖与复测)导入标准 ONNX 宽度 1 和 Torch 宽度 4。与[前次记录](../replays/evidence/graph-checkpoint/token-batch/dd.json)相比，图、权重、诊断、两组图像摘要和每会话 8 MiB 预留均相同。
- AxonMill 1c87109 在 SmolLM2、Qwen3、DDPM 上离线计算的临时槽编号及总量与 a8ca87c 一致。此处验证资源核算和输出等价，不据此宣称推理加速。

## 解码器批宽按计时负载复核

[两轮计时、逐组回放与建议](../replays/evidence/graph-checkpoint/binding-width)沿用下节 SmolLM2 的 A、B 组和 66740c73 的宿主、工作进程、模型图与权重。宽度 1 和 4 来自 ONNX，2 来自 Torch。两轮的诊断和生成结果摘要均与下节 widths.json 相同。单位为 8 个请求整组完成耗时中位数，毫秒。

| 负载 | 宽度 1 | 宽度 2 | 宽度 4 |
|---|---:|---:|---:|
| A | 286.80 | 163.05 | 91.09 |
| B | 125.03 | 78.56 | 48.28 |
| A 复测 | 283.87 | 160.52 | 93.30 |
| B 复测 | 130.98 | 83.11 | 48.93 |

下节的 Decode 峰值 3 只适用于完整分数诊断。相同的 8 个诊断请求关闭完整分数采集，分别设 MUXRT_MEASURE_WORKER_STEPS 为 1 和 bindings，前者按单行处理提示，后者保留部署块大小，逐行算子 Decode 峰值分别为 3 和 4。[新版测量流程](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#解码器逐行算子合批)另行回放 A、B 组并核对计时输出。两轮的每组回放中，提示和解码的 RMS、旋转与残差各节点均曾达到 4。AxonMill a8ca87c 在 4 MiB 会话预算下同时要求两阶段覆盖，两轮均选择宽度 4 并通过本地制品复核。结果用于比较批宽，未改动引擎二进制，不能证明持续满批或跨引擎领先。

## 解码器逐行算子合批

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#解码器逐行算子合批)和[配对计时、复测、宽度选择和扩散回归](../replays/evidence/graph-checkpoint/token-batch)。RTX 5060 Ti，BF16，round-robin。对照 6cefcdc4，固定宿主、同宽度物理计划和参数。沿用[跨请求投影合批](#跨请求投影合批)的 A、B 两组负载，每组同时提交八个请求，预热两对，再交替测量十对。单位为整组完成耗时中位数，毫秒。

| 模型及宽度 | A 组 | B 组 | A 组复测 | B 组复测 |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct，1 | 270.43 → 281.68 | 141.26 → 142.40 | 271.27 → 259.56 | 139.65 → 139.00 |
| SmolLM2-135M-Instruct，2 | 176.82 → 165.36 | 82.95 → 84.66 | 170.77 → 163.89 | 90.37 → 83.07 |
| SmolLM2-135M-Instruct，4 | 111.07 → 91.90 | 57.69 → 47.98 | 110.82 → 93.80 | 57.54 → 49.27 |
| Qwen3-0.6B，4 | 181.50 → 165.43 | 96.71 → 87.19 | 未测 | 未测 |

两模型宽度 4 的各组每对均更快。宽度 1 未启用新路径，结果有波动。宽度 2 的 B 组首轮慢 2.07%。各档计时输出及独立诊断的逐位置全词表分数摘要与旧版相同，非法 ID 请求未影响其余请求。SmolLM2 的宽度 2 使用 Torch 基础包，1 和 4 使用 ONNX；Qwen3 使用 Torch。单独的混合长度图在宽度 1 和 8、融合开关两种设置下逐位置分数相同，覆盖位置相关常量和 8 到 9 行的切换。Torch 和 ONNX 的增量及回放小图各验证 141 个位置，最大绝对差为零。

AxonMill 4cdeb17 在 4 MiB 会话总预算下筛选 SmolLM2。宽度 4 的提示阶段 RMS、旋转和残差均达 4，解码阶段均达 3。仅要求提示阶段覆盖时选中 4，同时要求两阶段覆盖时选中 2。两个推荐均通过本地制品复核。DDPM 删除私有请求描述后，在 ONNX 宽度 1、Torch 宽度 4 上复验，两组 RGB 和诊断摘要与前次记录相同。以上不构成跨引擎或单独 Prefill、Decode 的性能结论。

## 扩散图空间算子合批

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#空间算子的覆盖与复测)及[原始计时、算子覆盖、策略和状态摘要](../replays/evidence/denoise-plan/spatial-batch)。RTX 5060 Ti，DDPM CIFAR-10 32 FP32，固定四个会话，联合计划每会话 8 MiB。对照 38088f57，保持宿主、图、计划、权重及轮转调度一致。各档预热两轮，再交替运行十对，表内为服务完成四个请求的中位耗时，单位毫秒。

| 合批宽度 | 4、3、1、2 步 | 耗时变化 | 各 3 步 | 耗时变化 |
|---|---:|---:|---:|---:|
| 1 | 196.27 → 197.72 | +0.74% | 235.42 → 234.83 | −0.25% |
| 2 | 124.33 → 115.50 | −7.10% | 148.35 → 137.61 | −7.24% |
| 4 | 110.99 → 101.39 | −8.65% | 108.58 → 94.57 | −12.91% |

宽度 2 和 4 的两种负载各十对均更快。宽度 1 的混合负载十对均更慢。AxonMill 4b72eaf 根据另一轮同版本测量选择宽度 4。每个 GEMM、分组归一化、隐式卷积、注意力、展开和最近邻上采样节点均达到该宽度。MuxRT 复核部署与预算。时间步、输入和迭代提交按请求保留。故意提交一个错误噪声张量时，其余三张图像保持一致。

原生执行共用请求绑定和同一套 CUDA 算术，删除旧的独立分组 GEMM 入口。附加的非计时检查按种子逐步比较八个请求共二十次迭代。旧版 ONNX 宽度 1、4，新版 ONNX 宽度 2、4 和 Torch 宽度 8 的 FP32 状态与最终 RGB 摘要均相同，两轮检查一致。未测宽度 8 的速度，此处没有 SGLang Diffusion 对照。

## 同一前缀的 CPU 与 CUDA 参考对照

[复现方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#配对轨迹逐节点诊断)与[逐节点和原模型对照](../replays/evidence/graph-checkpoint/smollm17-replay.json)。沿用 SmolLM2-1.7B-Instruct 的[三条请求](../replays/evidence/graph-checkpoint/smollm17-import.json)。在 RTX 5060 Ti 上用 Transformers 原始 BF16 模型、eager 注意力、完整前缀且关闭缓存，分别按默认 CUDA 和关闭低精度归约及 split-K 的 cuBLASLt 执行。两次均与原生服务和 SDK 的 24 个生成位置相同，第一条请求第 4 个位置的前八名及分数也相同。

第一条请求独立抓取两次，激活文件逐字节相同。覆盖 4 行预填充和 3 次单行解码，315 个物理节点，末端投影仅保留最后一行。两组 CUDA 逐节点回放均无可见元素差异。CPU 参考复现了先前的 198，首个局部差异在索引 2 的线性投影，共 28 个元素，最大绝对误差 0.0078125。CPU 只把线性投影提升到 FP32 再转回 BF16，首选仍为 198。只将线性投影放在 CUDA 上执行，其余保持 CPU，首选变为原生的 520，仍有 310,043 个可见元素不同。这说明该决策对线性投影的设备实现敏感，无法据此排除其他误差来源，也不能从三条请求推断任务准确率。

## 大模型双入口权重装载

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#按首个消费者装入权重)与[导入峰值、逐条输出及分歧分数](../replays/evidence/graph-checkpoint/smollm17-import.json)。SmolLM2-1.7B-Instruct 完整 BF16 检查点，容量 64。两种前端、改动前后四次独立导入均产生 387 个节点，原生权重 3,422,769,152 字节，逻辑图与权重摘要分别相同。Linux 进程峰值包含前端依赖和摘要计算，每组一次，不含打包和推理。

| 输入 | cf6f2da7 峰值 | 按需读取峰值 | 降幅 |
|---|---:|---:|---:|
| ONNX 外部权重 | 6.43 GiB | 3.28 GiB | 49.0% |
| Torch 导出程序 | 10.16 GiB | 6.97 GiB | 31.4% |

RTX 5060 Ti，同一原生 worker。4、33、56 个输入 ID 各生成 8 个 ID。增量与完整重算在 SDK 和服务的结果全部相同。后两组与 CPU PyTorch eager 逐步一致。第一组在第 4 个生成位置分歧，原生两条路径的前八名及分数相同，首选 520 得 22，次选 198 得 20.75。PyTorch 首选 198 得 22.75，次选 520 得 20.375。后续[设备对照](#同一前缀的-cpu-与-cuda-参考对照)已复现差异，任务精度仍待验证。此处的内存降幅只适用于构建机。

## ONNX 外部权重

[构建和复验](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#onnx-外部权重)与[三种格式的图和权重摘要](../replays/evidence/graph-checkpoint/external-data.json)。AxonMill 461e879，ONNX 1.24.0。使用同一份 Torch 导出程序，分别导入原始 .pt2、内嵌权重 ONNX 和外部权重 ONNX。三条路径得到相同的逻辑图。解码器用 Graph.identity() 比较原生图与完整权重的 SHA-256。DDPM 逐项比对检查点，再对排序键的节点 JSON 计算摘要。

| 模型 | 逻辑节点 | 外部模式图文件字节 | 外部权重字节 |
|---|---:|---:|---:|
| Qwen3-0.6B | 507 | 148362 | 1192235008 |
| SmolLM2-135M-Instruct | 483 | 130209 | 269034112 |
| DDPM CIFAR-10 | 185 | 117052 | 142985228 |

解压发布脚本生成的构建包，实际运行两个导入入口。SmolLM2 原生权重摘要与源代码导入相同，DDPM 插件描述与已验证模板逐字节相同。CUDA 图回归通过。缺失文件、越界路径、摘要命名文件截断和等长篡改均被拒绝。稀疏文件验证了 2 GiB 加 64 字节处的初始化器读取，完整模型的后续验证见[大模型双入口权重装载](#大模型双入口权重装载)。此项只验收格式兼容及部署独立性。

## 张量描述共享与解码间隔

[复现方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#张量描述共享与解码间隔)与[SDK 配对及跨页记录](../replays/evidence/graph-checkpoint/turn-layout)。本机 x86-64 的 TensorSpec 从 112 字节缩至 16 字节，布局本体另行分配。复制已有描述时共享只读形状与步长，新建布局仍需分配。CPU 和 CUDA 测试覆盖复制、重新赋值和独立构造的布局比较。Torch 和 ONNX 分别验证增量与回放，每组 141 个位置，最大绝对误差均为零。

RTX 5060 Ti，BF16，单请求。对照 b9c5a78e，各档 24 对交替计时。表中为后续 16 个 ID 耗时中位数，单位毫秒。两版的 17 个生成 ID 及逐步前 8 个候选得分一致。

| 模型 | 16 行 | 128 行 | 512 行 |
|---|---:|---:|---:|
| Qwen3-0.6B | 61.169 → 61.117 | 62.201 → 61.723 | 65.385 → 65.475 |
| SmolLM2-135M-Instruct | 31.539 → 30.983 | 31.706 → 31.983 | 34.711 → 34.328 |

121 行跨页采集中，每个版本每个模型的 60 个解码间隔有 4 个后接页表更新。其余 56 个间隔的中位数在 Qwen3 上从 390 增至 527 微秒，SmolLM2 从 469 降至 268 微秒。样本无法证明分页是主要瓶颈，SDK 也未显示稳定加速。本轮只验证描述复制开销和行为兼容性，不计入跨引擎性能达标。

## 单查询注意力的并行归一化

[复现方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单查询注意力的并行归一化)与[GPU 活动、SDK 配对和复测数据](../replays/evidence/graph-checkpoint/decode-attention)。RTX 5060 Ti，单请求 BF16，容量 528。对照 007c1ac8，保持清单、权重和宿主一致。512 行提示下，GPU 列为每请求 15 次 Decode 的注意力内核耗时之和，取四次请求均值。SDK 列为独立预热 4 对后 24 对交替测量的中位数，单位均为毫秒。

| 模型 | GPU 注意力 | SDK 后续 16 ID | SDK 后续 16 ID 复测 | 两轮中更快的对数 |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 6.828 → 6.169 | 66.919 → 65.717 | 66.742 → 65.742 | 44/48 |
| SmolLM2-135M-Instruct | 5.823 → 4.611 | 35.416 → 34.697 | 35.572 → 34.633 | 43/48 |

384 行复测也有改善。128 至 256 行没有稳定收益，SmolLM2 在 192 和 256 行的后续 16 ID 分别慢约 0.7% 和 0.8%。512 行首 ID 在 Qwen3 上变化不到 0.1%，SmolLM2 两轮分别慢约 1.3% 和 0.4%。复测的 192、384、512 行请求逐步比较 17 个生成 ID 和每步前 8 个候选分数，均与旧版相同。CUDA 独立检查在 64 和 128 头宽分别覆盖 15 和 22 个受支持长度，含 191、192、193 和跨页边界，与直接读取的 BF16 结果逐字节相同。Torch 和 ONNX 增量及回放各核对 141 个位置，最大绝对差为零。

[外部对照](../replays/evidence/graph-checkpoint/decode-attention/vllm.json)使用既有 512 行预填充上限的 Qwen3 包，验证 311 份参数，BF16 权重与 KV，关闭量化、投机和前缀缓存。vLLM 0.35.0 与 MuxRT 交替运行两次，各自与[历史记录](../replays/evidence/graph-checkpoint/qwen3-panel8-vllm.json)的输出逐项相同。24 个计时样本中仍有 7 个跨引擎序列不同。输入为固定种子的随机 ID，不能代替任务精度检查。

| 提示长度 | MuxRT 首 ID ms | vLLM 首 ID ms | MuxRT Decode ID/s | vLLM Decode ID/s |
|---|---:|---:|---:|---:|
| 16 | 4.670 | 6.581 | 262.00 | 287.65 |
| 128 | 8.090 | 7.408 | 259.31 | 287.17 |
| 512 | 19.155 | 15.990 | 244.73 | 275.45 |

## 门控投影的预填充分块

[复现流程](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#门控投影的预填充分块)与[测量文件](../replays/evidence/graph-checkpoint/gate-grid)。基线 bd419502。RTX 5060 Ti，原始 BF16，容量 528，固定清单、权重、宿主和生成设置。每种提示长度预热 4 对后交替执行 24 对。下表为 64 行，SDK 两列为中位数，CUPTI 为四次测量的每请求均值。

| 模型 | 门控投影总计 μs | SDK 首 ID ms | SDK 后续 16 ID ms |
|---|---:|---:|---:|
| [SmolLM2-135M](../replays/evidence/graph-checkpoint/gate-grid/small-final-sdk.json) | 516.50 → 392.96 | 2.660 → 2.536 | 32.067 → 32.267 |
| [Qwen3-0.6B](../replays/evidence/graph-checkpoint/gate-grid/qwen-final-sdk.json) | 996.45 → 929.28 | 5.667 → 5.634 | 61.444 → 61.582 |

SmolLM2 每线程束从 32 行改为 8 行，Qwen3 改为 16 行。所有配对请求生成 ID 一致。独立诊断使用从 3 开始的连续 64 个 ID，`replays.benchmarks.graph_workspace.trace` 在两版中分别核对 65 行 logits 的摘要和生成结果，均一致。16 行控制组不改变分派，首 ID 耗时在 SmolLM2 降低 2.91%，在 Qwen3 增加 0.43%。小幅差异可能来自测量波动。解码未见稳定改善，尚未验证外部基线或任务精度。

[Qwen3 校准](../replays/evidence/graph-checkpoint/gate-grid/calibration.json)重启后完整提示与解码分别恢复三项和两项计时，两者均选中默认实现，未发布缓存。四组矩阵宽度的校准回归验证 logits、损坏记录、版本隔离及尾块回退。Torch 和 ONNX 增量与回放测试各 141 个位置的最大差值均为零。

## 动态解码临时槽

[复现流程](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#动态解码临时槽)。RTX 5060 Ti，原始 BF16 权重，AxonMill acda783。比较引擎默认分配、外部临时槽和外部临时槽加紧凑诊断。三者使用同一二进制，执行图、状态布局与生产预填充上限相同。

| 模型与入口 | 容量 | 生产预填充上限 | 默认每会话 MiB | 外部槽 MiB | 加紧凑诊断 MiB |
|---|---:|---:|---:|---:|---:|
| [SmolLM2-135M-Instruct，Torch 与 ONNX](../replays/evidence/graph-checkpoint/prefix-slots-smollm2.json) | 32 | 32 | 4 | 4 | 1 |
| [Qwen3-0.6B，既有基础包](../replays/evidence/graph-checkpoint/prefix-slots-qwen3.json) | 528 | 64 | 77 | 77 | 59 |

单独分配临时槽没有降低额度。紧凑诊断将全量 logits 的每次输出限制为一行，降低了检查阶段为诊断保留的上界。两模型各五组生成的 SDK 与服务 ID 一致，诊断另测 19 行，分别比较 49152 和 151936 列，最大绝对差均为零。SmolLM2 另测并发上限 4 的配置。以上只验证样本等价和预算，不代表实际批宽、整卡显存峰值、任务精度或吞吐提升。

`builders.graph.check_generation` 覆盖非整页的 17 行诊断、非法槽号、重叠寿命及槽数不符。Torch 和 ONNX 的增量与回放各比较 141 个位置，最大绝对差均为零。

## 去噪图临时内存计划

[复现流程](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#去噪图临时内存计划)和[七个部署结果](../replays/evidence/denoise-plan/slots.json)。RTX 5060 Ti，DDPM CIFAR-10 FP32，AxonMill 1975e24。每种物理图的算子和输出形状保持不变，Torch 与标准 ONNX 使用同一份对应计划。安装版共用同一个原生 worker，部署后禁用 Python 搜索路径。SDK 与服务各执行五次请求，含一个重复种子和一次指定噪声，输出 RGB 摘要和阶段计数匹配。

| 物理图 | 节点 | 默认每会话额度 | 外部计划每会话额度 |
|---|---:|---:|---:|
| [基础图](../replays/evidence/denoise-plan/slots-baseline-onnx.json) | 240 | 31 MiB | 20 MiB |
| [通道视图与隐式卷积](../replays/evidence/denoise-plan/slots-joint.json) | 214 | 9 MiB | 8 MiB |

两份计划均使用 19 个临时槽。工作进程拒绝缺少分配项、跳号和覆盖存活输入的计划。通用张量测试在主机与 CUDA 上覆盖重复读取和按最大输出扩容。额度包含迭代状态，未测整卡峰值、吞吐或外部引擎差距。当前外部临时槽入口用于静态形状去噪阶段，动态解码图的后续进展见[动态解码临时槽](#动态解码临时槽)。

## SD15 工作区迁移

删除 SD15 私有空闲表。平台统一处理 256 字节对齐、拆分与相邻区间合并。图执行器保留最佳适配、固定槽及回收策略，SD15 保留首次适配、预算和执行顺序。模型前向仍由扩展实现。AxonMill 可离线估计存活张量对齐后的总字节数，实际连续空间能否满足申请由 MuxRT 判定。

[迁移记录](../replays/evidence/sd15/workspace.json)对照 5a24958f。使用相同宿主和原始 FP16 权重，分别构建两版插件，比较 worker 的 `--inspect` 输出。常驻申请 2964 MiB，工作申请 16 MiB，完整声明相同。按[验证流程](../extensions/sd15-cuda/README.md)运行 3 组种子和提示，普通模式 22 阶段与旧版逐项一致。新版另跑 `--cooperative` 核对 435 阶段。两种模式与独立探针的 RGB 摘要均匹配[原记录](../replays/evidence/sd15/quality.json)，探针第 1 和 20 步的平均绝对误差也与原记录一致。这些结果只验证迁移等价性。

`tests/fixtures/execution_plan/buffers.cpp` 通过主机 ASan、UBSan 和 CUDA 测试，覆盖别名、碎片、预算越界和绑定时机。重新构建 graph-cuda 后，`builders.graph.check_generation` 配合 AxonMill 计划检查 Torch、ONNX 各自的增量与回放路径，每组 6 例 141 个位置，最大差值均为 0。

## 宽投影装载与回放

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#宽投影回放)。RTX 5060 Ti，Qwen3-0.6B 原始 BF16，容量 64，提示块上限 32，28 组配对门控。对照使用 10328a35。两版复用相同权重、清单、计划和宿主，均关闭自动校准。每轮预热 4 对，交替计时 24 对，单位为毫秒。

| 候选来源与提示长度 | 首 ID 中位耗时 | 后续 16 ID 中位耗时 | 采样显存峰值 MiB |
|---|---:|---:|---:|
| [ONNX 32](../replays/evidence/graph-checkpoint/qwen3-layout-sdk.json) | 5.901 → 5.223 | 85.065 → 73.579 | 1408 → 1408 |
| [Torch 47](../replays/evidence/graph-checkpoint/qwen3-layout-holdout.json) | 11.342 → 10.068 | 85.087 → 73.271 | 1408 → 1408 |

两轮的两项指标均为 24 对中 24 对更快。逐位置对照覆盖 32 × 151936 和 47 × 151936 个 logits，最大绝对差均为 0。输入为递增 ID。显存为分开运行各进程组的 NVML 采样结果，可能漏掉瞬时峰值。[八条文本回放](../replays/evidence/graph-checkpoint/qwen3-layout-compare.json)与[原记录](../replays/evidence/graph-checkpoint/qwen3-default.json)仅 worker 摘要不同。两个前端的全量和增量 logits 仍一致，对 Transformers 默认参考的两条分歧仍在。尚未与外部引擎比较。

AxonMill `fea1415` 检查布局声明与 CUPTI 事件。[基线](../replays/evidence/graph-checkpoint/qwen3-layout-old.json)中输入宽度 2048 和 3072 的投影为行主序。[新路径](../replays/evidence/graph-checkpoint/qwen3-layout-wide.json)中对应 56 份矩阵完成分块打包。临时块为 6 MiB，装载时设备内回写 280 MiB，额外打包内核合计 0.972 ms，未计入回写和其他初始化时间。15 步解码中两组投影的 GPU 耗时分别由 10.679、18.067 降至 7.565、10.572 ms。[另行校准](../replays/evidence/graph-checkpoint/qwen3-layout-tuned.json)没有新的合格改动，未发布缓存。

合成回放覆盖 1552、2048、3072、262144 输入宽度、分块尾部和非对齐地址回退。共享词表测试检查了分块边界两侧的行索引及末行。常规矩阵乘法也读取同一份权重时仍保留行主序。

## 第二种真实解码器拓扑

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#真实-bf16-检查点回放)。RTX 5060 Ti，Qwen3-0.6B 原始 BF16，容量 64。AxonMill `7a10454` 沿用原始层和 MLP 前向，导出前对递增 ID 输入检查原模型、适配器和 Torch 导出程序的 CPU logits 完全一致。Torch 与标准 ONNX 图在隐藏 GPU 时由同一 worker 导入，两份清单及权重逐字节相同。[权重审计](../replays/evidence/graph-checkpoint/qwen3-weights.json)核对全部 311 个源张量，包括另存的输出层副本。导入后只存一次共享权重，另有一对旋转表。

507 个节点中有 56 个按头归一化节点，输入特征数 2048 或 1024，组宽 128。共用一个原生 RMS 算子和现有前缀规则，推导出 56 份历史。原生检查器拒绝缺失、布尔、零、不整除和缩放长度不符的组宽。安装版从 ONNX 基础包生成的 28 组配对计划也能部署在 Torch 基础包上。关闭 Python 搜索路径后服务生成的 8 条序列与无配对方案一致。

每个前端分别执行增量、单行提示及全量重算。两个前端的增量与重算在 8 条提示 × 16 个位置的原生 logits 最大差为 0，单行提示的生成 ID 一致。下表为与 Transformers 逐步重算的独立比较。

| 参考设置 | 固定前缀首选 ID 一致 | 自由生成序列一致 | 最大 logits 绝对误差 |
|---|---:|---:|---:|
| [默认](../replays/evidence/graph-checkpoint/qwen3-default.json) | 126/128 | 6/8 | 0.53125 |
| [偏好 cuBLASLt，关闭低精度归约和 split-K](../replays/evidence/graph-checkpoint/qwen3-serial.json) | 128/128 | 8/8 | 0.234375 |

两轮 MuxRT 输出相同。默认参考的一致性目标仍未通过。第二轮是算术诊断，未证明任务准确率或外部性能达标。[32 行校准](../replays/evidence/graph-checkpoint/qwen3-tuning.json)沿用 5% 门槛，6 种形状均保留默认实现，未发布缓存。当时输入宽度 2048 和 3072 的投影受 48 KiB 打包工作区限制，后续已完成[宽投影装载与回放](#宽投影装载与回放)。

## 预填充与解码联合筛选

[复现方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#联合筛选预填充与解码候选)。AxonMill `298234b` 使用 MuxRT 提供的计时记录标识构建临时缓存，重启后检查筛除项回退和保留项恢复，并按相同门槛复验。RTX 5060 Ti，SmolLM2-135M-Instruct 原始 BF16，容量 528，448 个递增输入 ID。两个前端重新打包后的清单及权重逐字节一致。以下为引擎内部单流对照，每轮预热四对、交替计时 24 对，括号内为更快的对数。

| 计划与部署 | 首 ID 中位耗时 ms | 后续 16 ID 中位耗时 ms |
|---|---:|---:|
| [默认 5%](../replays/evidence/graph-checkpoint/joint-default.json) · [ONNX](../replays/evidence/graph-checkpoint/joint-default-sdk.json) | 7.288 → 7.164（17） | 37.382 → 36.505（18） |
| [严格 10%](../replays/evidence/graph-checkpoint/joint-filtered.json) · [ONNX](../replays/evidence/graph-checkpoint/joint-onnx.json) | 7.283 → 7.136（17） | 37.574 → 36.244（23） |
| 同一严格缓存 · [Torch](../replays/evidence/graph-checkpoint/joint-torch.json) | 7.246 → 7.065（22） | 36.752 → 35.709（24） |
| 同一严格缓存 · [Torch 复测](../replays/evidence/graph-checkpoint/joint-long.json) | 7.256 → 7.204（12） | 36.710 → 35.833（20） |

严格试验中，448 行 576 → 576 投影由 1252.91 降至 1132.20 µs，未超过 10% 门槛。8 条记录保留 7 条，复验中 1536 → 576 的预填充投影和 576 → 1536 的解码门控均通过。另将保留记录的副本截断，SDK 回放拒绝了超出计划的未命中。默认门槛单独校准，同样两项改变分派。

Torch 复测在独立诊断进程比较 448 行提示及 4 次反馈的全部 452 × 49152 个 logits，和默认分派完全一致。ONNX 也通过相同长提示的逐位置比较。计时使用末行输出路径。首 ID 耗时的配对优势未稳定复现。仅覆盖本机这一输入分布，尚未验证相对其他引擎的收益或任务准确率。

## 单行融合门控独立校准

[命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#按实测成本选择投影)。AxonMill `eb333b9` 区分相同维度的普通投影和门控投影。MuxRT 仅对打包权重、单流、单行、输入宽度可被 64 整除的配对门控开放双线程束候选。默认关闭校准。RTX 5060 Ti，SmolLM2-135M-Instruct 原始 BF16，容量 528，448 个递增 ID。

- [联合校准的早期试验](../replays/evidence/graph-checkpoint/gate-tuning-rejected.json)中门控改善，但另一组普通投影回退，整份缓存被拒绝。一次采集因内核时间区间重叠被丢弃，重新独立采集。引擎和优化器保留原有复核条件。
- [独立门控校准](../replays/evidence/graph-checkpoint/gate-tuning-qualified.json)通过。15 步中 450 次 576 → 1536 门控投影的 GPU 总时间由 5552.24 降至 4606.21 µs，减少 17.0%。未更改其他投影。
- [ONNX 回放](../replays/evidence/graph-checkpoint/gate-tuning-onnx.json)使用首轮独立门控缓存。[Torch 回放](../replays/evidence/graph-checkpoint/gate-tuning-torch.json)复用第二轮从 ONNX 部署校准的缓存。两包权重及清单逐字节相同。每轮预热四对后交替计时 24 对。后续 16 个 ID 的 SDK 中位耗时分别为 37.266 → 36.440 ms（20 对更快）和 37.413 → 36.155 ms（21 对更快）。首 ID 分别为 7.313 → 7.317 和 7.279 → 7.304 ms，未改善。
- 两包各自比较提示长度 1、15、17 的逐位置 logits，45 个位置、每位置 49152 个值与默认分派完全相同。宽度 128 和 192 的合成图使普通投影与门控共享相同矩阵维度，验证两种候选实际运行、缓存隔离、损坏回退和重启。上述数据只比较同一引擎的绑定，未验证外部引擎精度或速度。

## 去噪图只读优化计划

AxonMill `4151aab` 删除两个直接改写插件描述文件的命令。卷积和通道视图分析只读原始图，统一输出带图与权重摘要的节点选择。MuxRT 删除独立生成描述文件的命令、源码树模板回退及构建脚本外部描述文件参数。生产导入使用安装插件的模板，原生 worker 复验实际实现。测试工具仍可构造错误描述文件验证拒绝行为。

[复现命令](../replays/evidence/denoise-plan/README.md)与[六包回放](../replays/evidence/denoise-plan/plan-only.json)覆盖未优化 ONNX、四档隐式卷积和 Torch 组合计划。组合计划使用 4 MiB 门槛与通道视图。六包使用同一 worker，五请求 RGB 摘要均与清理前相同。单独视图计划和组合计划均与旧计划逐字节相同。另一份 worker 的轨迹被拒绝，SDK 与服务复验全隐式卷积包通过。

## 扩散图跨请求合批

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#固定并发的扩散合批)使用 RTX 5060 Ti 上的 DDPM CIFAR-10 32 FP32，12 个通道视图和 14 个隐式卷积，固定 4 会话。MuxRT 使用通用逐节点合批执行器，这次历史测量只合并了该插件的 GEMM。AxonMill `b7171be` 离线比较匹配部署，不参与在线请求调度。

[实测记录](../replays/evidence/denoise-plan/batch.json)每种负载预热两轮，随后轮换顺序测量十轮，表内为整组四请求完成耗时中位数，单位毫秒。

| 去噪步数 | 宽度 1 | 宽度 2 | 宽度 4 |
|---|---:|---:|---:|
| 4、3、1、2 | 197.39 | 123.88 | 110.82 |
| 3、3、3、3 | 236.01 | 148.31 | 107.77 |

[推荐结果](../replays/evidence/denoise-plan/batch-policy.json)选择宽度 4。诊断轨迹观察到 2 和 4 路共享，错误噪声输入不影响同组其他请求。[五请求回放](../replays/evidence/denoise-plan/batch-images.json)验证原始检查点、ONNX 三档及 Torch 宽度 4 的最终 RGB 相同。ONNX 测得的策略也通过了等价 Torch 部署的本地校验。该实验衡量本引擎合批配置的整体收益，未比较 SGLang，未覆盖其他扩散架构。

## 安装版扩散图与实施计划

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#安装版去噪图导入)。AxonMill `6aea6ff` 复用已有的单消费者卷积与通道视图分析，输出与基础图和权重绑定的实现选择。MuxRT 删除构建器里重复硬编码的插件匹配条件、ABI 和任务，复用已安装的描述和原生检查流程。构建端隐藏 GPU，分别从 Torch 导出和标准 ONNX 生成 FP32 DDPM CIFAR-10 32 部署目录。每个方案的两种来源逐文件一致。六项错误导入检查覆盖图、权重、重复节点、替换 worker、改写边及不支持的实现。所有失败均未发布目标目录。

[原始结果](../replays/evidence/denoise-plan/installed.json)。仅携带主程序和 CUDA 探针，PATH 指向不存在的目录，运行普通检查点对照与六份导出包。每份部署使用相同的五个请求共 23 步，包含指定噪声和重复种子，全部 RGB 逐字节一致。普通检查点对照使用原始权重链接，六份图导入包各自持有权重副本。

| 方案 | 物理节点 | 每会话预留 |
|---|---:|---:|
| 标准插件与两种基础图 | 240 | 31 MiB |
| 12 个通道视图 | 228 | 27 MiB |
| 通道视图及 14 个隐式卷积 | 214 | 9 MiB |

预留由执行计划推导。未据此认定显存峰值下降或优于 SGLang Diffusion。该安装入口限于已支持的 FP32 去噪子集。大图、动态分辨率、扩散合批与性能对标尚未通过。

## 实测投影选择与缓存复核

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#按实测成本选择投影)。AxonMill `2fa05c6` 组织隔离校准和独立复测。MuxRT 使用原生计时器，按设备、软件版本、包身份和形状恢复候选。RTX 5060 Ti，SmolLM2-135M-Instruct BF16，容量 528，配对门控。以下仅比较同一版引擎的两种绑定。

- 128 行计划的一次早期试验中，事件计时将 576 → 192 单行投影从 12 组改为 4 组。15 步解码的该组 GPU 耗时从[默认](../replays/evidence/graph-checkpoint/tuning-fixed-128.json)的 4582 µs 增至[试验](../replays/evidence/graph-checkpoint/tuning-reuse-128.json)的 4854 µs。新增独立复核后该对照不满足发布要求。
- [448 行校准](../replays/evidence/graph-checkpoint/tuning-qualified-448.json)选择两组块投影。另起进程比较[默认](../replays/evidence/graph-checkpoint/tuning-default-448.json)和[复用](../replays/evidence/graph-checkpoint/tuning-reuse-448.json)，1536 → 576 从 1625 降至 1456 µs，576 → 576 从 1259 降至 1132 µs。预填充阶段 GPU 跨度从 6.781 降至 6.484 ms。
- [SDK 测量](../replays/evidence/graph-checkpoint/tuning-sdk.json)预热四对后交替测量 24 对。缓存方案 20 对首 ID 更快，中位延迟 7.322 → 6.994 ms，后续 16 个 ID 耗时 37.017 → 37.123 ms。生成 ID 完全相同。没有证据表明解码改善。
- 合成图输入宽度 64、128、192，每组 24 次校准。两种预填充实现和两种单行加载分组都实际执行，逐位置 logits 与固定实现完全一致。验证进程重启、17 行尾块、计划变化和截断缓存回退。AxonMill 12 项采集和资格判断测试通过。

## 生产形状与投影计时核对

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#实际投影绑定与耗时)。删除单请求与合批路径各自维护的门控、布局分派和重复对齐判断。启动入口返回实际选择的内核及模板参数。AxonMill `067e081` 在计时外单独获取生产形状、节点顺序和输出 ID，对照单流 CUPTI 事件。每轮预热一次，测量四次。一次初始 512 行采样因事件区间重叠被拒绝，重新采样。下表按请求统计，分母是该阶段首个内核开始至末个内核结束的时间，含间隙。每条请求的预填充与 15 步解码分别启动 181 和 2715 次投影。

| 提示长度与记录 | 预填充投影毫秒 / 阶段占比 | 15 步解码投影毫秒 / 阶段占比 |
|---|---:|---:|
| [16](../replays/evidence/graph-checkpoint/bindings-16.json) | 1.560 / 75.0% | 22.231 / 63.0% |
| [128](../replays/evidence/graph-checkpoint/bindings-128.json) | 1.982 / 74.1% | 22.215 / 66.0% |
| [512](../replays/evidence/graph-checkpoint/bindings-512.json) | 4.650 / 65.9% | 22.206 / 56.2% |

RTX 5060 Ti，SmolLM2-135M-Instruct BF16，容量 528，配对门控，递增 ID。512 行末层只投影一行。1536 → 576 与 576 → 1536 两组在 15 步解码内分别耗时 5.539 和 5.505 ms。形状来自单独的工作进程记录，连续相同内核符号的调用仅按执行顺序归属。数字用于定位开销，不作为端到端性能提升证据。

[单请求和批宽 4](../replays/evidence/graph-checkpoint/bindings-batch.json)的逐位置 logits 摘要、生成 ID 一致，预填充和解码均观察到四请求共用投影。双前端增量与重算各 141 个位置的生成样例误差为零。独立回归检查末行模式、全部行模式以及绑定诊断的实际行数。

## 原生投影布局能力与离线配对

[契约和复现](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#原生投影布局能力)。AxonMill `86d6bae` 删除 CUDA 对齐、面板容量和其他读取方的判断。MuxRT 用同一段原生代码检查和装载投影，把布局、配对能力及拒绝原因写入构建端映射。优化器保留共享输入、形状、唯一读者和历史依赖证明。离线能力记录不进入执行计划，也不替代实机选择或计时。

- 隐藏 GPU，使用容量 528 的 SmolLM2-135M-Instruct BF16 双格式导出。两端给出的 211 份权重记录相同。重建 512 行上限的 30 组配对候选，计划 JSON 与下节一致，部署清单逐字节一致。
- `builders.graph.check` 和 `builders.graph.check_generation` 覆盖四种拒绝原因、双拓扑、跨页和恢复。将输入宽度 17 的权重记录伪造为可配对后，生成器提交候选，原生检查拒绝并清理输出。生成样例的两种前端各自增量及重算均检查 141 个位置，最大误差为零。
- 独立安装的导入器通过无 GPU 烟测。只用标准库 Python 分别从新 Torch 基础目录和旧 ONNX 基础目录构建。旧目录提示并跳过配对。在 RTX 5060 Ti 清空运行进程的 PATH，输入 `[20,21,22]`，两者的 16 个生成 ID 一致。AxonMill 前缀、权重核对及采样分析共 24 个测试通过。

## 共享嵌入与输出投影的显存布局

[布局与复现](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#projection-weight-layout)。删除共享嵌入强制保留行主序的分支。CUDA 装载器为符合条件的权重原地重排一次，提示和反馈查表直接读取同一块显存。若还存在普通矩阵乘等消费者，整个常量回退到行主序。AxonMill `2508732` 也允许符合条件的共享门控分支参与配对。48 × 48 非对称表覆盖所有行、面板和混合消费者，逐元素误差为零。门控测试覆盖共享和独立权重。Torch 与 ONNX 的生成回放各在增量和重算下检查 141 个位置，包含跨页、续写和恢复。

[SDK 交替测试](../replays/evidence/graph-checkpoint/tied-sdk.json)固定未配对计划，16 × 49152 个 logits 完全一致，24 对请求首 ID 中位数从 2.722 降到 2.503 ms，后续 16 个 ID 从 35.791 降到 33.935 ms。[独立 CUPTI 采样](../replays/evidence/graph-checkpoint/tied-512-activity.json)使用下表的配对计划，旧新新旧顺序。512 行提示后每步 GPU 执行跨度从约 2352 降至 2250 µs，装载重排从 210 次增到 211 次，增加约 0.26 ms。该工作进程使用 sm_120 编译，未测其他硬件。

RTX 5060 Ti 上使用 SmolLM2-135M-Instruct BF16，容量 528，预填充上限 512。对照[此前配对计划](../replays/evidence/graph-checkpoint/vllm-gate-paired.json)与[本轮 ABBA](../replays/evidence/graph-checkpoint/vllm-tied.json)，图、权重、输入、策略和参考配置相同。旧版和新版各自独立跑 ABBA。下表 vLLM 为本轮结果。MuxRT 峰值 576 MiB，vLLM 628 MiB。

| 提示长度 | 首 ID 毫秒 旧版 → 新版 / vLLM | 续写 ID/s 旧版 → 新版 / vLLM |
|---|---:|---:|
| 16 | 2.578 → 2.442 / 5.598 | 453.0 → 481.6 / 729.8 |
| 128 | 3.165 → 2.947 / 5.639 | 445.0 → 472.2 / 729.7 |
| 512 | 7.611 → 7.494 / 6.497 | 401.4 → 420.1 / 715.2 |

新旧 MuxRT 的 30 条生成序列全部相同。两版与 vLLM 均有相同的 7 条序列不同。输出一致性、长提示首 ID 和各档解码性能仍未通过。

## 复用基础图生成候选

[安装与命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#使用安装包)。AxonMill `44a185b` 删除计划生成后重读 Torch 或 ONNX 的步骤。MuxRT 的检查点回放也从原先每种格式导入三次改为一次，完整重算和增量候选共用同一基础图。基础包中的 worker、旧执行计划与资源声明不参与新制品构建。[发布测试](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/.github/scripts/smoke-graph-builder.sh)移除源模型和旧 worker 后重建并逐文件对照，拒绝重复叠加计划、权重损坏及未通过检查的输出。

使用下节同一容量 528 的 BF16 导出和 512 行计划。隐藏 GPU，四种构建方式使用同一版安装包，基础目录模式使用不含 Torch 和 ONNX 的空 Python 虚拟环境。生成物逐文件一致。用 `time.monotonic` 与 Linux `RUSAGE_CHILDREN.ru_maxrss` 对每次单独启动的导入命令采样一次。仅含应用既定计划及构建制品的时间，不含首次导出、搜索或推理。

| 来源 | 重读源图 | 复用基础包 | 重读峰值 RSS | 复用峰值 RSS |
|---|---:|---:|---:|---:|
| ONNX | 1.785 s | 0.200 s | 1030.2 MiB | 19.5 MiB |
| Torch | 2.644 s | 0.199 s | 1440.6 MiB | 19.7 MiB |

容量 32 的检查点回放覆盖 16 条提示共 256 个位置。两前端的增量与重算 logits 逐值相同。与下文 FP32 串行累加的 PyTorch 参考对照，全部贪心轨迹一致，最大 logit 误差 0.4375。严格 `--require-exact-logits` 按预期拒绝此差异。与迁移前的同配置报告相比只有 worker 摘要变化。未据此判定默认算术或通用推理引擎的质量门槛通过。

## 可移除的图导入器

[安装和构建步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#使用安装包)。发布工作流单独打包导入器，在无 GPU 环境下检查缺件提示、禁止替换 worker 和 ONNX 前向包生成。基础包保持独立。

本机使用 release 主程序、原生 CUDA 探针和独立打包的导入器。隐藏 GPU 后分别导入 SmolLM2-135M-Instruct BF16 容量 528 的 Torch 和标准 ONNX 图。基础包逐文件一致。AxonMill `ded3bba` 通过公开命令生成 512 行预填充、成对门控投影的贪心候选。两端计划、清单、权重和程序逐字节一致。移走 libexec 并将 PATH 指向不存在的目录，RTX 5060 Ti 上两包输入 `[20,21,22]` 均生成 `[21,22,21,22]`。这是安装与执行检查，性能和质量仍按下节验收。

## 共享输入的门控投影

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#共享输入的门控投影)。AxonMill `5f6e4a4` 根据数据依赖筛出 30 组共享输入的投影。原生检查和加载以同一套规则复核，保留逻辑图，消去 60 个物理中间张量。每个阶段的物理节点由 454 降至 394。会话额度 64 → 62 MiB，进程采样峰值均为 576 MiB。Torch 与标准 ONNX 导入的候选清单、权重、程序及 272 个参数的审计结果一致。

RTX 5060 Ti，SmolLM2-135M-Instruct BF16，容量 528。沿用下节配置和 ABBA 协议，预填充上限 512。[控制计划](../replays/evidence/graph-checkpoint/vllm-gate-plain.json)保留 SiLU 与乘法融合，[候选计划](../replays/evidence/graph-checkpoint/vllm-gate-paired.json)额外融合两个线性投影。使用同一个原生二进制。vLLM 0.35.0 数据取候选同轮，环境报告 FlashInfer 不可用。

| 输入长度 | 首 ID 毫秒 控制 → 候选 / vLLM | 续写 ID/s 控制 → 候选 / vLLM | 独立 GPU 采集 |
|---|---:|---:|---|
| 16 | 2.618 → 2.578 / 5.426 | 442.2 → 453.0 / 731.4 | [控制](../replays/evidence/graph-checkpoint/gate-plain-16-activity.json) · [候选](../replays/evidence/graph-checkpoint/gate-paired-16-activity.json) |
| 128 | 3.607 → 3.165 / 5.294 | 435.7 → 445.0 / 729.2 | [控制](../replays/evidence/graph-checkpoint/gate-plain-128-activity.json) · [候选](../replays/evidence/graph-checkpoint/gate-paired-128-activity.json) |
| 512 | 8.183 → 7.611 / 6.376 | 392.5 → 401.4 / 715.1 | [控制](../replays/evidence/graph-checkpoint/gate-plain-512-activity.json) · [候选](../replays/evidence/graph-checkpoint/gate-paired-512-activity.json) |

独立采集每个前向少启动 60 次内核。发生时间区间重叠的采集由分析器拒绝后重新采集。SDK 与服务的门控测试覆盖输入宽度 16、32、64、192 和分块 1、7、32、65，逐位置输出与控制相等。额外读取中间值的伪造声明在打包时被拒绝。真实检查点 8 请求诊断中，控制和候选单请求、候选宽度 4 和 8 的全词表 logits 与生成 ID 摘要一致。24 条随机输入新旧结果相同，跨引擎仍有 7 条轨迹不同。该优化默认关闭，长提示、续写和质量验收仍未完成。

## 单查询注意力异步读取 V

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单查询注意力对照)。RTX 5060 Ti，驱动 595.112.07，SmolLM2-135M-Instruct BF16，容量 528，预填充上限 512，无剪枝、量化和投机解码。AxonMill `cbb11a6` 核对 Torch 与标准 ONNX 的 272 个原始参数，旋转表单列，两个入口的权重、执行清单、程序逐字节相同。按图操作数校验共享嵌入和旋转表别名。CUPTI 采集识别共享投影和 RMS 内核，按模板参数区分注意力路径。

[旧版 f509eb9d](../replays/evidence/graph-checkpoint/vllm-value-base.json)与[本版](../replays/evidence/graph-checkpoint/vllm-value-async.json)分别按 MuxRT、vLLM、vLLM、MuxRT 顺序测量，预热后每种长度各 16 条记录。vLLM 0.35.0 使用 Transformers 模型后端、FULL_AND_PIECEWISE 捕获、尺寸 1/16/128/512。环境日志报告 FlashInfer 不可用，贪心生成。表中 vLLM 取本版同轮结果。首 ID 包含预填充和客户端开销，续写速度按其余 15 个 ID 计算。

| 输入长度 | 首 ID 毫秒 旧 → 新 / vLLM | 续写 ID/s 旧 → 新 / vLLM | 每步注意力微秒 旧 → 新 |
|---|---:|---:|---:|
| 16 | 2.584 → 2.566 / 5.935 | 446.8 → 442.7 / 729.8 | [113.92](../replays/evidence/graph-checkpoint/value-base-16-activity.json) → [114.08](../replays/evidence/graph-checkpoint/value-async-16-activity.json) |
| 128 | 3.590 → 3.568 / 6.079 | 415.8 → 437.6 / 732.8 | [263.28](../replays/evidence/graph-checkpoint/value-base-128-activity.json) → [144.75](../replays/evidence/graph-checkpoint/value-async-128-activity.json) |
| 512 | 8.198 → 8.213 / 6.557 | 357.8 → 395.3 / 713.5 | [640.18](../replays/evidence/graph-checkpoint/value-base-512-activity.json) → [389.03](../replays/evidence/graph-checkpoint/value-async-512-activity.json) |

内核时间单独采集，使用递增 ID。512 输入下每步投影仍占约 1.59 毫秒。新旧 MuxRT 进程采样峰值均为 576 MiB，本轮 vLLM 为 628 MiB。两版 MuxRT 的 24 条随机输入轨迹一致，跨引擎 7 条不同。未通过长提示、续写或精度发布验收。扩展的分组查询测试覆盖 127/128/129、513、1025 等长度，各位置 logits 在单行与多种分块方式下完全一致。多页和完整重算结果一致，非对齐头宽继续走通用路径。

## 统一图打包与装载规划

[检查流程与复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#原生图检查与会话预算)。删除 Python 中重复的临时槽分配、状态页计费、融合节点改线、阶段和执行计划生成。两入口调用同一原生图检查器，与加载共用前缀验证、物理节点生成及 bind_scratch。基础图可独立运行。检查、装载各自校验因果掩码，装载再次验证执行计划、状态及额度。

- 在 CUDA_VISIBLE_DEVICES 为空时打包 SmolLM2-135M-Instruct BF16，容量 32、批宽 4。Torch、ONNX 各自的 muxrt_model.json 与迁移前相同。恢复设备后各回放 8 个请求，生成 ID 均与旧记录相同。graph_gates 用同一部署计划比较旧程序与新程序，逐位置 logits 相等。
- 槽位回归构造宽窄交替的分支图。旧版 64ef2028 打包器给出 4 MiB，新规划器复用 1,572,864 字节大槽和两个 32,768 字节小槽，合计 1,638,400 字节，准入额度 2 MiB。实际执行成功，改成 1 MiB 后装载拒绝。这是专门构造的用例，不能据此推断所有模型的显存降幅。
- AxonMill `1f9e017` 将前缀分析改为分块计算权重摘要、按行读取掩码。269,038,208 字节的权重上，两版各重复三次，输出计划逐字节一致。独立 Python 进程峰值 RSS 中位数从 280,196 KiB 降为 19,664 KiB。该数字只计离线分析进程。

## 扩散图多读取方通道视图

[复现与原始记录](../replays/evidence/denoise-plan/README.md#two-source-channel-views)。AxonMill `b3a8def` 在已启用 52 个隐式卷积的图上检查每个拼接结果的全部用途。Torch 和 ONNX 生成相同描述。对仅供组归一化或 1×1 投影主输入使用的拼接，MuxRT 直接绑定两条源边。平台张量执行器管理两块输入的生命周期，逻辑依赖不变。其余用途保留显式拼接。原生检查器拒绝包含不兼容读取方的视图。

RTX 5060 Ti，DDPM CIFAR-10 FP32。每步消去 12 个拼接节点及 24 次设备间复制，物理节点 188 → 176。临时张量累计输出 40,861,696 → 35,258,368 字节，按最后使用位置计算的同时存活峰值均为 4,732,928 字节。按执行器槽位计费的单会话预留 7 → 6 MiB。未测整卡峰值变化。

SDK 与共享调度回放的 5 个请求共 23 步，逐步潜变量和最终 RGB 与历史记录逐字节一致。预热后，12 步筛选的请求耗时中位数 195.89 → 194.70 ms，独立种子 16 步复验 260.56 → 259.33 ms，两组均为 19/20 对更快。该候选仅对本机当前制品通过筛选，保留默认描述，尚未与 SGLang Diffusion 对标。

## 离线批宽建议与原生包交接

AxonMill `48a4c48` 输出 [graph-batch-v1 建议](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#离线批宽建议契约)。使用下节两份实测记录，分别指定 4、8、16、32 MiB 会话预算。两种入口均选中原批宽 1、2、4、8 的部署文件。8 次原生运行共 64 个请求，逐请求生成 ID 与串行记录一致。重新测量 ONNX 后，以 16 MiB 预算复验选中宽度 4。离线检查共享测量工具的包摘要定义，已删除回放脚本内重复的包解析。测试覆盖宿主、硬件、图或权重不匹配、候选缺失或重复、非法宽度、预算不足与工作进程替换。

## 跨请求投影合批

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#跨请求投影合批)。RTX 5060 Ti，SmolLM2-135M-Instruct BF16，容量 32。固定图、权重、工作进程和 round-robin 调度，贪心生成，无剪枝或推测解码。每组同时送入 8 个请求，A 组提示长度为 3、4、1、7、11、4、5、6，各生成 16 个 token。B 组提示长度为 8、9、16、17、2、5、6、1，各生成 8 个 token。每组预热 2 轮后轮换顺序测 10 轮。表中为客户端写入到收完全部响应的中位毫秒数，包含调度与通信。

| 入口及原始记录 | 组 | 宽度 1 | 宽度 2 | 宽度 4 | 宽度 8 |
|---|---|---:|---:|---:|---:|
| [Torch](../replays/evidence/graph-checkpoint/batch-pt2.json) | A | 314.16 | 191.07 | 125.66 | 88.22 |
| Torch | B | 161.56 | 100.25 | 64.19 | 49.10 |
| [ONNX](../replays/evidence/graph-checkpoint/batch-onnx.json) | A | 306.79 | 192.82 | 124.39 | 90.05 |
| ONNX | B | 157.92 | 97.70 | 65.83 | 48.50 |

独立诊断中 8 个请求共 58 个位置的全词表 logits 和生成 ID 在两入口、四种宽度间一致。越界 token 仅使对应请求失败。计时关闭跟踪，各轮生成 ID 与宽度 1 一致。AxonMill 33280f0 在会话总预算 4、8、16、32 MiB 时分别选出宽度 1、2、4、8。此处比较 MuxRT 自身整批处理时间，尚不能推断独立阶段收益、单请求尾延迟或相对其他引擎的优势。下节默认参考偏差仍需单独验收。

## BF16 累加方式与逐节点误差

MuxRT `d2834e7b`、`24da5705`，AxonMill `1bdd026`。RTX 5060 Ti，Torch 2.14.0+cu130，SmolLM2-135M-Instruct BF16，容量 32。[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#bf16-节点误差定位)覆盖 16 条提示各 16 步，服务自由生成与 SDK 固定前缀回放分开检查。两种来源各测增量执行和强制重算。四条原生路径的逐元素最大差为零。原生工作进程、模型、精度及输入提示固定，参考设置独立记录。

| Transformers CUDA 参考设置 | 首选一致 | 生成轨迹一致 | 最大 logits 绝对误差 | 平均 KL |
|---|---:|---:|---:|---:|
| [默认](../replays/evidence/graph-checkpoint/arithmetic-default.json) | 254/256 | 14/16 | 0.837890625 | 0.000513 |
| [cuBLASLt 偏好，关闭低精度归约和 split-K](../replays/evidence/graph-checkpoint/arithmetic-serial.json) | 256/256 | 16/16 | 0.4375 | 0.000085 |

默认参考的严格 token 检查仍失败。第二组通过 token 检查，未通过全词表完全相等检查。两组原生自由生成 ID 相同。相对上一版，合并 RMSNorm 实现前后各自复验，已有指标和轨迹均未改变。该对照不能证明任务精度或速度达标。

[投影诊断](../replays/evidence/graph-checkpoint/arithmetic-projections.json)固定默认参考出现分歧的两个前缀，长度 17 和 18。每个前缀的首个差异均出现在节点 4 的 576×192 投影。逐个算子使用相同原生输入时，两次合计只有线性投影出现差异。默认设置下共 158,516 个元素不同。仅关闭低精度归约时为 662 个。改用 cuBLASLt 偏好并关闭低精度归约和 split-K 时，这两个前缀的 483 个节点全部一致。以上设置只表示允许使用的算法，未跟踪每次框架调用实际选择的内核。

[串行参考的残余差异](../replays/evidence/graph-checkpoint/arithmetic-rms.json)来自有非零误差的三条提示。每条取最大误差位置，局部比较分别只有一个 RMSNorm 节点的 6、3、3 个元素不同。固定输入向量重复成 8 行时，三者均与原生一致，重复成 16 行时差异重现。尝试把固定的两组部分和改为单组后，同样 256 个位置最大误差升至 0.5，平均 KL 升至 0.000139，未采用。

删除扩展内的两个重复归约实现，改由 [CUDA 设备层](../src/plugins/devices/cuda/native/include/muxrt/bf16_rms.cuh)维护统一求和顺序。未按实际行数改变归约树，避免分块改变已缓存的行。SDK 与服务覆盖 12 个特征宽度，额外使用舍入边界输入逐位核对 1、8、15、16、32 行。通用图导入、非法算子、投影尾部、布局和跨页注意力回归通过。AxonMill 的记录顺序、损坏数据和后端状态恢复测试通过。

## 标准 ONNX 双模型导入

MuxRT `4957c88d`，AxonMill `3c00143`。导出端删除两套 TorchScript ONNX 符号注册，从同一份 Torch Export 捕获写出标准域 opset 23 文件。两个检查点重复导出的 ONNX 文件摘要稳定。导入端删除原先的两个私有 ONNX 域分支，按算子语义、标量、形状及连线匹配。旧自定义域文件须[重新导出](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#标准-onnx-迁移与独立验证)。原生部署不依赖 ONNX Runtime。仅覆盖已支持的静态子集。

- DDPM CIFAR-10 32 FP32 的两个入口产出相同的 185 节点描述文件，与已发布在仓库中的描述文件逐字节一致。相同二进制的 SDK 和服务通过改图及非法输入测试。独立 ONNX Runtime 1.32 CPU 回放三个时间步，相对 Diffusers 的最大绝对误差为 6.20e-6。
- SmolLM2-135M-Instruct BF16 的两个入口产出相同的 483 节点、274 份常量和 60 份历史状态。ONNX 导入在禁用 Torch 的子进程中执行。RTX 5060 Ti 上[原生重算与增量](../replays/evidence/graph-checkpoint/standard-native.json)的 logits 最大差为零。与 Transformers 相同前缀的 256 个位置仍有 2 个首选 token 不同。未通过严格精度验收。
- [独立 CPU 检查](../replays/evidence/graph-checkpoint/standard-onnx.json)使用连续编号 0 至 31 作为另一组输入。本机 ONNX Runtime CPU 缺少 BF16 Gemm，改用 ONNX 1.24 ReferenceEvaluator 执行原始 BF16 图。位置 8、23、26 与 Transformers 的首选 token 不同，最大 logits 绝对误差为 7.515625。已验证严格检查返回失败。该结果与 MuxRT 的 GPU 回放分别统计。

普通 opset 17 矩阵图继续通过两个拓扑的逐节点验证。新增独立 opset 23 测试拒绝改动因果约束、缩放、头数、批次轴、归一化参数、旋转布局和激活输入的样例。尚未覆盖任意 ONNX 网络、动态批次和主流引擎性能对标。

## 隐式卷积候选筛选与复验

MuxRT `2fcc8c3d`，AxonMill `a57f926`。RTX 5060 Ti，DDPM CIFAR-10 32 FP32。引擎新增可选 CUDA 3×3 隐式卷积，提供从物理节点回溯到逻辑图的观测。优化器按单次消费边与展开张量大小生成四个候选，使用冻结的二进制、权重和输入比较。默认包保留显式展开路径。

[10 轮筛选与 12 轮独立复验](../replays/evidence/denoise-plan/README.md#implicit-convolution)选择 52 个卷积全部替换。20 步请求的热 SDK 中位耗时从 424.05 降至 325.18 ms，降幅 23.3%。会话预留从 31 降至 7 MiB，物理节点从 240 降至 188。服务和 SDK 的 5 个回归请求最终 RGB 与历史结果一致，23 步 FP32 潜变量逐字节相同。该结果限于 MuxRT 内部对照，尚未实测进程显存峰值或对标 SGLang Diffusion。

## 去噪图双入口导入

MuxRT `1e0b2405`，AxonMill `e5527b6`。RTX 5060 Ti、CUDA 13.0.88，DDPM CIFAR-10 32 原始 FP32 权重。AxonMill 保留 Diffusers 的 UNet 前向，外置时间编码并改写空间注意力的表示。重新读取 Torch 导出文件后，三个时间步相对未修改模型的最大绝对误差为 1.91e-6。此比较只覆盖导出端。

MuxRT 分别导入 Torch 与带自定义域的 ONNX，核对 328 个参数，生成逐字节一致的 185 节点描述文件。删除 CUDA 扩展手写的残差块、注意力连接和上下采样循环。检查与装载各自按描述文件展开为 240 个物理节点。每会话预算仍为 31 MiB。[验收回放](../replays/evidence/denoise-plan/README.md#imported-denoiser)相对 `31af52dc` 的 5 个请求、23 步潜变量和最终 RGB 逐字节一致。相同二进制关闭末次归一化的激活后输出变化，六种错误输入均被拒绝。尚未验证任意标准 ONNX、跨请求合批或相对 SGLang Diffusion 的速度与质量。

## 扩散迭代拆分与通用临时内存

MuxRT `b11defd7`、`9b2f3fb9`，AxonMill `b90a52f`。RTX 5060 Ti、CUDA 13.0.88、本机 DDPM CIFAR-10 32 原始 FP32 权重。对照为 `fd465265`，主机和 SDK 相同。

删除原有 ddpm.update 单节点、每轮重建网络、256 MiB 私有激活池和 18 MiB 独立卷积暂存。检查和装载时各构造一次[240 个节点](../replays/evidence/denoise-plan/tensors.json)。每轮由同一个原生张量执行器处理，只有 latent 跨步提交。声明的设备常驻预算从 1280 降到 1024 MiB，每会话从 1 增至 31 MiB。两会话加上一次 16 MiB 工作区的预算合计从 1298 降到 1102 MiB。这是准入额度，未实测进程显存峰值或吞吐。通用临时槽规划在栈式 59 MiB 与按大小匹配的 31 MiB 会话方案中选小者。

[对照回放](../replays/evidence/denoise-plan/README.md)覆盖 5 个请求共 23 步，SDK 与服务最终 RGB 按请求一致，SDK 每步 FP32 潜变量与旧版完全一致。服务的步号及潜变量按多重集合与 SDK 核对。交换采样输入和减少 1 MiB 会话预算均被拒绝。主机五组测试、CUDA 原生执行计划、双前端全量与增量回归通过。[BF16 文本复验](../replays/evidence/graph-checkpoint/shared-slots-reference.json)相对上一版只有工作进程摘要变化。

AxonMill [离线分析](../replays/evidence/denoise-plan/pressure.json)识别 239 个临时输出，同时存活的有效载荷最高 18,364,416 字节。最大的单次消费边从 unfold.n211 到 gemm.n212，大小为 13.5 MiB。此估计不含对齐、槽上限和持久状态。当前 UNet 拓扑仍由扩展构造，未实现该模型的双前端自动导入，未对标 SGLang。

## 装载时重排投影权重与整页读取

MuxRT `d679276b`，AxonMill `345c054`。沿用下节单卡 BF16 与 vLLM 0.35.0 对照协议。以 RTX 5060 Ti、原始 SmolLM2-135M-Instruct 权重和 528 行容量测试。两组计划分别从 Torch Export 和 ONNX 构建，权重、清单和工作进程逐字节一致，核对 272 个参数。计时为 ONNX 包下的独立进程 ABBA 中位数。每次生成 16 个 ID，首 ID 包含调度与采样。

| 512 行计划的输入长度 | 首 ID 毫秒 上版 → 本版 / vLLM | 续写 ID/s 上版 → 本版 / vLLM |
|---|---:|---:|
| 16 | 2.993 → 2.564 / 5.234 | 371.9 → 445.4 / 729.0 |
| 128 | 5.261 → 3.498 / 5.259 | 342.5 → 417.7 / 729.6 |
| 512 | 10.598 → 8.107 / 6.293 | 272.9 → 360.2 / 716.0 |

[512 行计划](../replays/evidence/graph-checkpoint/vllm-panels512.json)的峰值仍为 576 MiB，同轮对照 630 MiB。[默认 128 行计划](../replays/evidence/graph-checkpoint/vllm-panels128.json)峰值 544 MiB，512 个输入时首 ID 14.500 毫秒，续写 361.0 ID/s。AxonMill 在 270 ID/s 实验下限、550 和 630 MiB 预算下分别选中 128 和 512 行。小样本计时只覆盖本机，没有更改全局默认值。

独立 CUPTI 使用递增输入 ID。[512 行计划](../replays/evidence/graph-checkpoint/panels512-activity.json)装载期间有 210 次原地重排，GPU 内核合计 1.330 毫秒，不包含完整冷启动开销。15 步续写中 3150 次投影读重排布局，15 次共享嵌入输出投影保留行主序。每步投影从 1.987 降至 1.583 毫秒，注意力从 1.106 降至 0.636 毫秒。完整页提前读取，末页单独掩码。参见[默认分块跟踪](../replays/evidence/graph-checkpoint/panels128-activity.json)和[短输入跟踪](../replays/evidence/graph-checkpoint/panels512-16-activity.json)。输入宽度为 192 倍数的单行投影采用 12 片段预读。另测的 18 和 32 片段组合在长输入下只将单步跨度从 2.652 降至约 2.646 毫秒，未保留额外分支。

新旧工作进程在两种分块和 24 条相同输入上的生成轨迹一致。跨引擎仍有 7 条不同。[文本复测](../replays/evidence/graph-checkpoint/panels-reference.json)与上版仅工作进程摘要不同，四条原生路径对齐，参考首选仍有 2/256 处不同。新增回归逐项对照重排与行主序结果，覆盖多次读同一常量、对齐限制、48 KiB 边界、单行与多行投影。尚未通过解码、长输入和质量验收。

## 相邻查询共用分页 KV

MuxRT `02dc4bea`，AxonMill `ec223ca`。沿用下节单卡 BF16 检查点、528 行容量、随机输入和 ABBA 计时协议。两组计划均核对 Torch Export 和 ONNX 构建出的清单、权重、工作进程逐字节一致，验证 272 个参数。只在 ONNX 包计时。下表为 512 个输入、16 个生成 ID 的结果，峰值覆盖全部测试长度。

| 预填充块 | 首 ID 毫秒 上版 → 本版 | 同轮 vLLM 毫秒 | 续写 ID/s 本版 / vLLM | 峰值 MiB 本版 / vLLM |
|---|---:|---:|---:|---:|
| [128](../replays/evidence/graph-checkpoint/vllm-query128.json) | 30.046 → 22.216 | 6.253 | 273.3 / 716.0 | 544 / 630 |
| [512](../replays/evidence/graph-checkpoint/vllm-query512.json) | 18.953 → 10.598 | 6.793 | 272.9 / 716.8 | 576 / 630 |

独立 CUPTI 测量递增输入 ID。AxonMill 从符号识别实际执行的模板参数，分项已包含在同名内核总计内。[128 行计划](../replays/evidence/graph-checkpoint/query128-activity.json)每请求 120 次八行注意力，共 3.213 毫秒。[512 行计划](../replays/evidence/graph-checkpoint/query512-activity.json)为 30 次，共 1.948 毫秒，上版为 10.347 毫秒。[511 个输入](../replays/evidence/graph-checkpoint/query512-511-activity.json)前 504 行分组，剩余 7 行由单行内核处理。每层分别启动两种内核各一次。[16 个输入](../replays/evidence/graph-checkpoint/query512-16-activity.json)也走分组路径。四次测量中每请求解码均为 450 次单行注意力。

- 对齐条件为头宽是 16 的倍数，起点按 8 行对齐，结束位置不超过 1024。逐行对照覆盖 8、16、24、128、155 个输入和 1、8、23、128、155 行分块上限，每个位置的全部 128 个 BF16 输出一致。完整前向另测 1024 与 1032 行的切换边界。
- 24 条随机输入相对上版各自引擎的轨迹不变。跨引擎有 7 条不同。[短文本复验](../replays/evidence/graph-checkpoint/query-reference.json)相对上版仅工作进程摘要改变，参考首选仍有 2/256 处不同。解码未获明确收益，速度和质量条件仍未满足。保留默认 128 行，512 行为指定计划。

## 大矩阵投影复用与连续页目录更新

MuxRT `e2e98157`、`3ab2110e`，AxonMill `f0a1ead`。沿用下节的 RTX 5060 Ti、SmolLM2-135M-Instruct 原始 BF16、单流、容量 528 和 vLLM 0.35.0 捕获设置。两种块大小都分别从 Torch Export 和 ONNX 构建，核对 272 个参数及权重、清单、工作进程逐字节一致。计时使用 ONNX 包，512 个随机输入 ID，生成 16 个 ID。下表对应未挂载 CUPTI 的进程隔离 ABBA 结果。

| 块大小 | 首 ID 毫秒 上版 → 本版 | 同轮 vLLM 毫秒 | 续写 ID/s 本版 / vLLM | 进程峰值 MiB 本版 / vLLM |
|---|---:|---:|---:|---:|
| [128](../replays/evidence/graph-checkpoint/vllm-runmap128.json) | 31.086 → 30.046 | 6.593 | 275.3 / 715.5 | 544 / 630 |
| [512](../replays/evidence/graph-checkpoint/vllm-runmap512.json) | 26.567 → 18.953 | 6.343 | 272.5 / 716.4 | 576 / 630 |

独立分析用 512 个递增 ID，排除一次预热后测四次。AxonMill 按请求累计各内核时间与启动次数，在每个阶段内保留跨步间隔。以下数字是 GPU 时间线上的阶段跨度，不包含完整服务开销。

- 512 行的[旧工作进程](../replays/evidence/graph-checkpoint/slots512-activity.json)与[新工作进程](../replays/evidence/graph-checkpoint/runmap512-activity.json)预填充跨度为 26.763 和 18.542 毫秒。投影从 13.532 降至 7.100 毫秒。211 次投影中 150 次采用 32 × 32 分块，其他沿用小分块。目录更新从 1952 次降至 61 次，耗时从 1.309 降至 0.042 毫秒。注意力占 10.347 毫秒，成为最大单项。
- 128 行的[旧工作进程](../replays/evidence/graph-checkpoint/slots128-activity.json)与[新工作进程](../replays/evidence/graph-checkpoint/runmap128-activity.json)预填充跨度为 32.445 和 30.728 毫秒。小网格沿用原投影，目录更新降至 244 次。按 270 ID/s 的实验下限，550 和 630 MiB 预算分别选中 128 和 512 行。保留默认 128 行。
- 新旧两种块大小在 16、128、512 输入长度上的 24 条轨迹逐条一致。跨引擎仍有 7 条不同。[短文本复测](../replays/evidence/graph-checkpoint/runmap-reference.json)中四条原生路径相同，参考首选仍有 2/256 处不同。另用 257 × 192 输入和 1024 个输出特征验证大分块与单行执行，263168 个 BF16 结果完全一致。解码没有获得明确收益，尚未通过发布门槛。这里的阈值仅在单卡单模型上测过。

## 按临时张量生命周期复用显存

MuxRT `31a05742` 在别名消除与融合后计算最后一次读取。输出先占用独立空间，消费完成后再归还输入。每个会话的固定槽与动态页分区，仍有引用时禁止覆盖。使用下节相同的硬件、检查点、输入和 vLLM 捕获设置。两种块大小均以 ONNX 包执行 ABBA 对照，每次生成 16 个 ID。表中延迟和速率取 512 个输入 ID 的中位数，进程峰值取各长度及两轮的最大采样值。

| 预填充行数 | 会话预算 MiB 旧 → 新 | 进程峰值 MiB 引擎 / 对照 | 首 ID 毫秒 引擎 / 对照 | 续写 ID/s 引擎 / 对照 |
|---|---:|---:|---:|---:|
| [128](../replays/evidence/graph-checkpoint/vllm-slots128.json) | 98 → 25 | 544 / 630 | 31.086 / 6.762 | 274.6 / 716.6 |
| [512](../replays/evidence/graph-checkpoint/vllm-slots512.json) | 354 → 65 | 576 / 630 | 26.567 / 6.285 | 274.1 / 715.7 |

预算包含全行跟踪，普通执行可缩小末行投影。进程显存每 10 毫秒采样，可能遗漏瞬时峰值。旧版 512 行只做过单进程筛查。两组新结果的全部 24 条生成轨迹与旧版 128 行各自引擎一致，跨引擎仍有 7 条不同。[文本对齐复测](../replays/evidence/graph-checkpoint/slots-reference.json)仍有 2/256 个参考首选不同。主机五组测试、两种图入口、分页回滚和不合法计划回归通过。

AxonMill `b0f9755` 独立读取两份测量报告，检查只改变预填充行数，按输入长度、显存与最低续写速度筛选。用 270 ID/s 作为本次实验下限，550 MiB 预算选 128 行，630 MiB 选 512 行。未更改全局默认值。该下限只用于对比两种预算，性能和质量发布条件仍未满足。

## 跨页预填充与末行投影

MuxRT `56281912`、`2bd0ae6e`，AxonMill `89cc1d6`。沿用下节的 RTX 5060 Ti、SmolLM2-135M-Instruct 原始 BF16、单流 528 行容量以及调优后的 vLLM 0.35.0。相同检查点、配置、权重、随机输入和生成参数。AxonMill 的 128 行默认计划与显式指定 128 行的结果相同。两种入口生成的权重、清单和工作进程逐字节相同，核对 272 个参数。仅在 ONNX 包计时。

| 输入长度 | 原 16 行方案首 ID 毫秒 | 128 行方案首 ID 毫秒 | vLLM 首 ID 毫秒 | 续写 ID/s MuxRT / vLLM |
|---|---:|---:|---:|---:|
| 16 | 3.318 | 3.024 | 5.540 | 373.9 / 730.4 |
| 128 | 25.253 | 6.006 | 5.657 | 343.4 / 731.6 |
| 512 | 111.840 | 31.008 | 6.318 | 273.5 / 714.8 |

[原方案](../replays/evidence/graph-checkpoint/vllm-multipage.json)与[新版对照](../replays/evidence/graph-checkpoint/vllm-block128.json)为两轮独立运行。新版每轮预填充可追加多页，末端线性层只投影块末行。512 个输入从 32 轮降到 4 轮，首 ID 延迟减少约 72%。该指标包含传输、调度与采样，无法单独归因于某一项改动。解码未达到目标。进程组 10 毫秒采样的峰值从 544 增至 608 MiB，对照 630 MiB。相同新工作进程的 [512 行单进程筛查](../replays/evidence/graph-checkpoint/block512-screen.json)首 ID 中位数 26.616 毫秒，峰值 864 MiB，未选作默认值。筛查只测一次进程启动，不能替代完整的对照。

独立 CUPTI 使用 512 个递增输入 ID。每个请求的[128 行计划](../replays/evidence/graph-checkpoint/block128-profile.json)记录四个块，平均每块 GPU 跨度 7.747 毫秒，线性投影 3.948 毫秒，注意力 2.796 毫秒。[512 行计划](../replays/evidence/graph-checkpoint/block512-profile.json)记录一个块，平均跨度 26.817 毫秒。

新旧 MuxRT 对 24 条随机输入生成的 ID 相同。与 vLLM 仍有 7 条轨迹不同。[16 条文本复验](../replays/evidence/graph-checkpoint/block-reference.json)对照上次只有工作进程摘要变化，四条原生路径对齐，参考首选仍有 2/256 个位置不同。未通过任务准确率和发布验收。

多页映射中途失败、推进数不符、额度不足及回滚重试已在 CPU 夹具验证。CUDA 覆盖 1、7、16、17、32 行请求上限、半页续写、一次 32 页提交、全量投影对照及错误末节点拒绝。5 组宿主回归、3 项基准数据检查和 15 项外部分析工具单测通过。[复现入口](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单卡-bf16-的-vllm-对照)。

## 通用图执行与 vLLM 的 BF16 单流对照

**长提示和解码均未达到目标。** MuxRT `5b9bfe7d`、`6b21e9aa`，AxonMill `61748f4`、`3b749d2`，vLLM 0.35.0。RTX 5060 Ti，驱动 595.112.07，SmolLM2-135M-Instruct，原始 BF16，无剪枝、量化、投机解码或跨请求前缀复用。KV 均为 BF16、16 行一页，单卡单请求，容量 528。AxonMill 按名称、形状和原始字节核对 272 个参数张量以及共享嵌入关系，两张派生旋转表单列。Torch 和 ONNX 产出的清单、工作进程及权重文件逐字节相同。计时选择 ONNX 构建的包。

每个进程预热两轮，每轮三个长度，之后各长度 8 条固定随机 ID 输入。隔离进程按 MuxRT、vLLM、vLLM、MuxRT 顺序执行，每长度每引擎合计 16 次测量。以贪心生成 16 个 ID，不因 EOS 提前结束。首个 ID 计时包含请求传输、调度、预填充与采样。续写吞吐取 15 除以首个 ID 至最终结果的中位秒数。MuxRT 使用 Rust SDK 暂停后立即续写，vLLM 使用 AsyncLLM 连续生成，两个客户端仅回传首个及最终结果。包括本地通信和 MuxRT 的续写边界开销，不能单独证明纯预填充吞吐。

| 提示长度 | 首个 ID 毫秒 MuxRT / vLLM | 续写 ID/s MuxRT / vLLM | 续写相对速度 |
|---|---:|---:|---:|
| 16 | 3.318 / 5.482 | 371.4 / 730.5 | 50.8% |
| 128 | 25.253 / 5.561 | 344.2 / 729.8 | 47.2% |
| 512 | 111.840 / 6.364 | 273.3 / 718.3 | 38.1% |

表中采用[多页并行后的对照](../replays/evidence/graph-checkpoint/vllm-multipage.json)，vLLM 捕获大小为 1、16、128、512，使用 FULL_AND_PIECEWISE，未启用 eager。NVML 每 10 毫秒按进程组采样，观测峰值分别为 544 和 630 MiB，可能漏掉短峰值。每个引擎的两次运行各自可复现。24 个不同输入有 7 个完整输出序列在引擎间不同。随机 ID 无任务标签，不能评价准确率。另用[容量 32 的 16 条文本](../replays/evidence/graph-checkpoint/multi-reference.json)复验，两种来源的增量和重算四条路径最大差异为 0，与 Transformers 逐步重算对齐的 256 个位置仍有 2 个首选不同。

[首轮默认捕获](../replays/evidence/graph-checkpoint/vllm-default.json)与[指定捕获尺寸的旧版](../replays/evidence/graph-checkpoint/vllm-captured.json)都使用修改前的 MuxRT。指定尺寸后，512 个输入的 vLLM 首个 ID 从 7.419 降至 6.058 毫秒。随后 MuxRT 让不同 warp 负责不同的键页，权重乘值时复用页地址。512 个输入下首个 ID 从 168.938 降至 111.840 毫秒，续写从 204.4 提至 273.3 ID/s。各输入的新旧 MuxRT 生成结果相同。

独立 CUPTI 分析使用递增 ID，每次预填充处理 16 行。以下时长单位为微秒，每个预填充块和每个解码步分别取平均。512 个输入仍需 32 个预填充块。新版每块线性投影约 2300 微秒，整次预填充累计约 74 毫秒，已超过对照的完整首个 ID 延迟。

| 输入 | 注意力每块旧 → 新 | 注意力每步旧 → 新 | 采集记录 |
|---|---:|---:|---|
| 16 | 123 → 118 | 176 → 137 | [旧](../replays/evidence/graph-checkpoint/cost-16.json) / [新](../replays/evidence/graph-checkpoint/multi-16.json) |
| 128 | 607 → 204 | 659 → 357 | [旧](../replays/evidence/graph-checkpoint/cost-128.json) / [新](../replays/evidence/graph-checkpoint/multi-128.json) |
| 512 | 2366 → 580 | 2321 → 1092 | [旧](../replays/evidence/graph-checkpoint/cost-512.json) / [新](../replays/evidence/graph-checkpoint/multi-512.json) |

[复现方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单卡-bf16-的-vllm-对照)。新增 147 行的十页分组注意力用例，SDK 与服务结果一致，分页追加与连续重算逐元素相等，CPU 参考在约定容差内。完整前向、因果状态、非因果回退、生成与续写测试通过。

## 固定图和计划的 CUDA 工作进程对照

MuxRT `0c7e79f6` 与 `4cc9104b`，AxonMill `bd6d204`。RTX 5060 Ti 上使用原始 BF16 SmolLM2-135M-Instruct，容量 32，无剪枝、量化及投机解码。同一图、权重、454 节点的物理执行计划和 SDK。各进程先预热 4 次，再交替顺序测试 24 对，关闭采集工具。输入为 ID 0 至 15，首个 ID 耗时包括预填充、贪心采样及本地通信。续写在同一会话上追加 16 个 ID。表中是毫秒中位数及新版耗时更短的配对数。

| 图入口 | 首个 ID 旧 → 新 | 更快 | 续写 16 个 ID 旧 → 新 | 更快 |
|---|---:|---:|---:|---:|
| [Torch](../replays/evidence/graph-checkpoint/worker-pt2.json) | 3.829 → 3.410 | 23/24 | 53.925 → 43.705 | 24/24 |
| [ONNX](../replays/evidence/graph-checkpoint/worker-onnx.json) | 3.823 → 3.297 | 24/24 | 53.712 → 43.232 | 24/24 |

单独用 CUPTI 在共享服务记录一次预热后 4 个预填充步骤和 64 个解码步骤。[旧版](../replays/evidence/graph-checkpoint/kernel-before.json)与[新版](../replays/evidence/graph-checkpoint/kernel-after.json)每步解码从嵌入到采样的 GPU 平均跨度为 3228 → 2605 微秒。短行 RMSNorm 在寄存器中复用输入和缩放，451 → 102 微秒。分组注意力由首个 warp 生成概率，短请求分配多个 warp 并行处理输出通道，334 → 177 微秒。线性投影根据归约宽度分组读取，保持 MMA 次序，2112 → 1986 微秒。该跨度包含核间间隔，不包含宿主启动前和采样后开销。

两种来源各比较 16 × 49152 个 logits，最大绝对差为 0，连续生成相同。另用[开发组](../replays/evidence/graph-checkpoint/worker-development.json)和[新增组](../replays/evidence/graph-checkpoint/worker-additional.json)复验，四条原生路径对齐，两个报告与前次固定归约版本相比仅工作进程摘要变化。原有 2/256 个参考首选差异仍在。通过 RMS 宽度 4 至 1028 的新增边界样例及头宽 48、64、128、192、256 的投影和注意力回归。AxonMill 采集、计划和导出相关单测共 11 项通过。

[复现方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#固定执行计划比较-cuda-工作进程)。仅限该单卡、单请求短序列的内部对照，未测峰值显存，不能推断相对其他引擎的收益或任务准确率。

## 由依赖推导 SiLU 与乘法融合

AxonMill `7182f2e`、MuxRT `292ad78e`。在 RTX 5060 Ti 使用下文的 SmolLM2-135M-Instruct 原始 BF16 检查点。两种来源均由 483 个逻辑节点生成 30 对候选。两个阶段各自的物理节点数含采样从 484 降至 454。每行少写入再读取 30 个宽 1536 的 BF16 中间张量，逻辑读写量减少 184320 字节。此计算不代表实测显存流量或峰值。

对照脚本对同一份图、权重和工作进程分别加载两份计划。固定输入 ID 0 至 15，逐元素对照 16 × 49152 个 logits，最大绝对差 0。两边生成的 17 个 ID 一致。按对交替先后顺序，预热 4 对后记录 24 对。下表为 SDK 含本地通信的耗时中位数，单位毫秒。

| 来源 | 首个 ID 独立算子 → 融合 | 融合更快 | 续写 16 个 ID 独立算子 → 融合 | 融合更快 |
|---|---:|---:|---:|---:|
| [Torch](../replays/evidence/graph-checkpoint/gates-pt2.json) | 3.871 → 3.799 | 13/24 | 54.291 → 53.926 | 13/24 |
| [ONNX](../replays/evidence/graph-checkpoint/gates-onnx.json) | 3.784 → 3.771 | 13/24 | 53.925 → 53.532 | 17/24 |

[开发组复验](../replays/evidence/graph-checkpoint/gates-reference.json)相对上轮只有工作进程文件摘要变化，仍有 1/128 个首选 ID 与 Transformers 不符。共享中间值的折叠在构建期被拒绝，将 ReLU 冒充 SiLU 的计划在装载期被拒绝。反序乘法跨页测试经 SDK 与服务通过。AxonMill 导出及计划单测共 9 项通过。

收益较小且存在波动，未证明稳定加速。仅为引擎内部对照，未测峰值显存或外部引擎基线。[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单次使用的-silu-与乘法融合)。

## BF16 归约与参考自对照

MuxRT `dd6cdf49`、`c81e558c`，AxonMill `b5179d0`。同下节的 RTX 5060 Ti、SmolLM2-135M-Instruct、原始 BF16、容量 32。新导出器共享参数并保留原模型前向，保存前检查 Torch 导出程序。两轮的图、权重、原始检查点摘要及每条提示的参考 token 均核对相同。原版本使用 `07bfa011` 的 CUDA 源码，新增组重新编译。新版本删除长投影的双链分支，按固定次序累加，RMSNorm 每线程分四路归约，结果与预填充行数无关。保留并列取最小 ID 的规则。

| 提示及报告 | 首选 ID 一致 | 完整轨迹一致 | 平均 KL | 最大 KL | 最大 logits 误差 |
|---|---:|---:|---:|---:|---:|
| [开发组原版](../replays/evidence/graph-checkpoint/smollm2-135m-bf16.json) | 127/128 | 7/8 | 0.001646 | 0.015162 | 1.0000 |
| [开发组新版](../replays/evidence/graph-checkpoint/fixed-order.json) | 127/128 | 7/8 | 0.000485 | 0.006766 | 0.6875 |
| [新增组原版](../replays/evidence/graph-checkpoint/additional-before.json) | 126/128 | 6/8 | 0.001502 | 0.013902 | 0.8125 |
| [新增组新版](../replays/evidence/graph-checkpoint/additional-after.json) | 127/128 | 7/8 | 0.000541 | 0.009551 | 0.8379 |

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#真实-bf16-检查点回放)。新增组使用 `--prompts replays/benchmarks/graph_prompts.json`，在固定新实现后首次运行。两组四条原生路径逐元素一致。对照主参考逐步重算，Transformers 自身整段前向在两组分别有 4、2 个位置首选不同，启用缓存时分别有 1、3 个。自对照只刻画参考实现对执行方式的敏感度。

**严格验收仍失败。** 开发组原分歧消失，但 `A triangle has` 第 15 步出现并列。新增组算术提示第 10 步也不一致，且该组最大绝对误差上升。新增组使用 `--require-reference-match` 验证保留报告后返回失败。结果不能证明任务准确率或速度达标。

SDK 与服务通过 RMS 宽度 1、127、128、129、255、256、257、513 的零行、末位非零及稠密输入测试。双入口小图、非法形状拒绝、因果与非因果前缀、生成与续写回归通过。AxonMill 导出适配器和计划共 8 项单测通过。

## 真实 BF16 检查点双入口回放

**原生路径一致，外部参考尚未完全对齐。** MuxRT `364671fb`、`f8f2bc26` 与 AxonMill `9e9e40e`。在 RTX 5060 Ti 上测试 SmolLM2-135M-Instruct，原始 BF16 权重，30 层，9 个查询头、3 个 KV 头，词表 49152。容量 32，未剪枝、量化或使用投机解码。外部适配器读取本地检查点，冻结已有层前向，导出前检查完整输入的 CPU BF16 参考。ONNX 使用显式扩展域，单独在禁止导入 Torch 的子进程验证。两种图产生相同的图和权重摘要，共 483 个节点，274 个常量。AxonMill 从注意力依赖推导出 60 组键值历史，MuxRT 另持有采样反馈页。

测试脚本在共享服务检查贪心生成，每条提示生成 16 个 ID。在 Rust SDK 固定参考前缀，逐位置比较整个词表的 logits。参考为 Transformers 5.25.1 的 eager 模式，CUDA BF16，每步禁用缓存并完整重算。8 条提示中前 3 条参与过实现调试。测试集过小，不能衡量任务准确率。

| 检查 | 结果 |
|---|---|
| Torch 与 ONNX，增量与强制重算 | 原生 4 条路径在对齐的 128 个预测位置上最大绝对误差 0，自由生成 ID 相同 |
| 单行与分块预填充 | 两种来源的原生自由生成 ID 一致 |
| Transformers 对照 | 同前缀首选 ID 相同 127/128，连续生成完整匹配 7/8 |
| 全词表差异 | logits 最大绝对误差 1.0，平均 KL 0.001646，最大 KL 0.015162 |

未通过的提示为 `In the beginning`，第 10 步参考首选 ID 为 260，前两名分数 17.375 和 17.25。原生结果两者均为 17.375，依照既定并列规则选择 ID 253。调整长投影的 FP32 累加方式后，初始开发提示的分歧消失，扩展样例仍有以上差异。保留原始并列规则。未通过精度及发布验收，尚无相对通用引擎的吞吐结论。

[原始样本、版本及文件摘要](../replays/evidence/graph-checkpoint/smollm2-135m-bf16.json) · [复现命令和算子边界](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#真实-bf16-检查点回放)。小图完整前向、非对齐分组注意力、非法头宽拒绝、前缀重算、在线续写及分块生成回归均通过。AxonMill 计划单测 7 项通过。

## 分块预填充与单步解码

MuxRT `d5be573d`、`8627790f` 和 AxonMill `31288c6`。硬件为 RTX 5060 Ti，CUDA 工作进程按 sm_120 构建。以下为 MuxRT 内部对照。使用同一份 BF16 测试权重和固定计算图，改变单请求的提示块上限。

**正确性。** 生成回放经 Torch 与 ONNX 双入口、服务和 SDK 验证。每种来源的 6 个请求共 141 个位置，块上限 1、7、16 及强制重算逐位置 logits 相对 PyTorch 完整重算最大绝对误差为 0，生成 ID 一致。34 个提示加 2 个新 ID 分别需要 35、8、4 轮。最后一种的预填充块依次为 16、16、2，随后单步解码。在线续写另测在第 11 和 19 个位置暂停，按 11、5、3、13、2 行提交，所有位置和读页数符合预期。主机注入验证页尾、容量越界和状态行数与阶段进度不一致时回滚。主机回归 5 项、CUDA 回归 2 项、AxonMill 计划单测 6 项通过。

**延迟。** 测量脚本使用容量 144、宽度 16、词表 37 的训练样例。每种来源独立装载一次，关闭算子采样，复用同一 SDK 进程，4 对预热后轮换顺序测量 24 对。首段从写入 128 个提示 ID 到读出第一个生成 ID，续段从续写请求到读出余下 16 个 ID。两段计时均包含本地管道与 SDK 调用。每次校验全部 ID。[原始样本及摘要](../replays/evidence/graph-prefill/paired.json)包含工作进程、图与权重摘要。

| 来源 | 逐行首段中位数 | 16 行首段中位数 | 逐行续段中位数 | 16 行续段中位数 |
|---|---:|---:|---:|---:|
| Torch | 4.167 ms | 0.442 ms | 0.770 ms | 0.761 ms |
| ONNX | 4.088 ms | 0.430 ms | 0.756 ms | 0.759 ms |

这里的首段收益包含减少宿主与工作进程往返的效果。续段没有一致的加速趋势。尚未测量真实大模型峰值显存、不同请求的连续合批或相对主流引擎的吞吐。[复现入口](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#分块预填充与单步解码)。

## 在线续写与转置键复用

MuxRT `4d8d6d8b`、`e3797b4d` 和 `89a913af` 配合 AxonMill `802749f`。测试平台为 RTX 5060 Ti。复现使用[图导入与生成命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md)，固定计划和外部计划使用同一个 CUDA 工作进程二进制。

**在线续写。** 共享服务及 SDK 回放分别从 Torch 和 ONNX 导入同一个小型 BF16 检查点。一次按 14、16、3 个生成 ID 分段，另一次按 16、16、2 个输入 ID 追加提示后再预测 2 个 ID。两种请求均在已处理 16 和 32 个位置时等待输入。轨迹核对了全部 35 个位置与每个位置的 logits。每步只计算一行，注意力读页数按 1、2、3 递增，输出与不中断执行相同。共享服务另测非法序号、越界 ID、超容量续写被拒绝后原序号重试，以及取消等待会话后的单槽再准入。[主机测试](../tests/fixtures/execution_plan/paged_rows.cpp)检查拒绝后原页地址和分配次数保持不变。进程重启和跨设备恢复未覆盖。

**转置键复用。** 双层注意力回放中，35 × 8 的因果样例两层均以同一张量产生键和值。固定增量计划持有 5 组历史，调用图算子 595 次。外部增量计划持有 3 组历史，调用 525 次。二者均计算每层 630 个分数，最大绝对误差为 0。篡改第二层转置的来源为同形的第一层输入后，装载被拒绝。不同投影不能按形状合并。算子调用统计来自执行轨迹，不代表 CUDA 内核启动总数、显存峰值或吞吐收益。

主机回归 5 项、CUDA 回归 2 项、AxonMill 计划单测 6 项通过。完整前向、非因果重算和两种输入的生成回归通过。

## 双入口自回归 token 反馈

MuxRT `b1d57ea2` 和 AxonMill `f4a672a` 通过生成回放。在 RTX 5060 Ti 上，以固定种子训练一份含嵌入、因果注意力、残差和词表投影的 BF16 测试模型，容量 35，特征宽度 16，词表大小 37。先从同一权重分别导出 Torch 和 ONNX，检查无计划的完整前向，再用独立进程分别生成增量计划和强制重算计划。原生测试同时覆盖共享服务和直接 Rust SDK。

| 来源 | 执行策略 | 每入口请求数 | 每入口推进步数 | 相对 PyTorch 逐步重算的 logits 最大绝对误差 |
|---|---|---:|---:|---:|
| Torch | 增量 | 5 | 106 | 0 |
| Torch | 重算 | 5 | 106 | 0 |
| ONNX | 增量 | 5 | 106 | 0 |
| ONNX | 重算 | 5 | 106 | 0 |

每个位置的完整 logits、位置编号和生成 ID 都通过核对。最长请求用 3 个输入预测 33 个不同的 ID，第 17 和 33 步跨页。生成 14 个 ID 后将其加入原始提示，发起新请求重放并生成余下 19 个，拼接结果与连续生成一致。另测关闭采样诊断后生成、空输入、越界 ID、零生成长度和超过容量的请求。主机回归 5 项、CUDA 回归 2 项和 AxonMill 计划单测 5 项通过。

本次使用合成序列训练的小模型。续写验证重新输入已生成的前缀，未验证原地保留显存页的暂停恢复或设备故障重启。提示逐行执行，仍须验证真实检查点、批量预填充、吞吐与显存。测试方法见[生成接口](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#从整数输入生成-token)。

## 从双前端推导有界前缀状态

`ae3d81df` 和 `f9ee7012` 在 RTX 5060 Ti 上完成双层 BF16 注意力回放。Torch 和 ONNX 各生成自动选择与强制重算两种制品，通过共享服务和直接 SDK 逐一核对长度 1 至容量的全部前缀，再换一份三行输入验证会话隔离。严格因果组容量为 6 和 35，特征宽度 8。有限偏置组为 6 × 6，无掩码组为 6 × 8。全部与 PyTorch 当前长度完整重算的最大绝对误差为 0。后两组的旧行确实随前缀变化，运行时均执行重算。保留复用声明并修改未来位置的负无穷掩码后，CUDA 装载拒绝该制品。

| 单请求，35 个前缀 | 每层分数计算行数 | 每层分数元素数 | 单个分数张量逻辑字节 | 两层全程复制历史字节 |
|---|---:|---:|---:|---:|
| 重算 | 630 | 14910 | 2450 | 0 |
| 旧双缓冲增量 | 35 | 630 | 70 | 47600 |

数据来自执行器逐步报告的算子范围，未测量 GPU 指令数、进程显存峰值或吞吐。

**分页执行与跨项目验证。** MuxRT `d6069ccb`、`b8406f24`、`515f5e2f` 和 AxonMill `44b39ee` 各自独立提交。删除 MuxRT 内置的前缀分析器和逐轮复制旧矩阵的 CUDA 路径。五组历史按页追加，35 行组在第 17、33 行跨页，注意力右操作数最多访问三页。增量计算仍为每层 35 行、630 个分数元素，单个分数行 70 字节。已移除旧复制调用，未使用硬件计数器测量传输。

- MuxRT 固定计划和 AxonMill 生成计划分别通过上述四组双来源回放，最大绝对误差均为 0。独立命令行另测 17 × 8，两个来源产生相同计划。完整图 7 和 9 节点逐节点误差均为 0。错误版本、图或权重摘要不符、非法状态、缺页布局和伪造掩码均被拒绝。
- [主机故障注入](../tests/fixtures/execution_plan/paged_rows.cpp)覆盖页内失败、映射失败、跨页写入后失败、重试和预算不足。主机回归 5 项、CUDA 回归 2 项和 AxonMill 计划单测 4 项通过。未验证设备故障后的恢复、真实模型生成、连续合批或主流引擎性能门槛。[构建和测试方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#有界前缀与自动状态推导)。

## Torch 与 ONNX 图导入和原生 BF16 重放

`e897e62d` 在 RTX 5060 Ti 上通过[双前端回放](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md)。一个带因果掩码的注意力前向和另一个带 ReLU 残差分支的前向分别导出为 Torch 和 ONNX，归一后的节点、权重字节和布局逐项相同。每个拓扑各测两份 6 × 8 输入。通过逐步截取图的输出检查 7 和 9 个节点，最大绝对误差均为 0（预设绝对容差 0.0078125、相对容差 0.01）。同一 CUDA 工作进程二进制经共享服务和 Rust SDK 返回相同的最终结果。额外用禁用 Torch 导入的进程处理独立 ONNX 平方图。拒绝未知算子和篡改后的输出形状。验证了无用分支与权重裁剪。运行环境有 Python，已验证原生调用和动态链接依赖，仍需在无 Python 的干净系统上验收发布包。

`2d4703a6` 删除平台 SDK 到 CUDA 固定池的转发头及边界测试中的兼容例外，真实实现仍归设备插件。原生编译须增加设备头文件目录，见[迁移说明](../CHANGELOG.md)。模块边界、CUDA 生成、CUDA 工作区、原生执行计划、生成、步进程序与张量合批共七项回归通过。

**迁移缺口。** 上述第一批测试只覆盖完整前向。现有 Dense 分页生成和 DDPM 仍由包内代码定义计算，尚未迁移至自动导出的算子图。保留它们作为现有部署和等价性参考。待双前端增量语义、设备绑定、恢复与服务回归完成后，逐项删除重复执行逻辑。下方已有性能结果属于原生成路径。

## BF16 生成计划对照 vLLM 与 SGLang

`17a8f6eb` 增加对实际解析出的生成计划和 KV 布局的核验。RTX 5060 Ti 上用同一份 Qwen3-0.6B 做四路短提示对照，覆盖 32 道精确答案题和两种启动顺序。[原始数据、复现与限制](../replays/evidence/generation-plan/README.md)记录了两个预算档。三方均答对相同的 17 题，EOS 前 token 全部相同。输入阶段和流式解码吞吐均有提升。解码领先 vLLM 7.58% 至 8.45%，领先 SGLang 4.59% 至 5.07%。宽预算下 MuxRT 峰值高于 vLLM 520 MiB，紧预算单副本布局低于 vLLM 280 MiB。三组对照的严格验收均未通过，主要差距为解码提升不足 15%。本项不覆盖长上下文、其他并发宽度或 FP4。

## 分页生成计划与 BF16 完整生成

在 RTX 5060 Ti 上从独立源码树构建 `db7b5a75` 与 `e3c0c92c` 的 dense-cuda 工作进程，使用相同的 CUDA 13、sm_120、cuBLAS、未剪枝 BF16 权重与 BF16 KV，不启用投机解码。对照脚本接收 release 宿主、检查点和新旧两个插件目录（旧版在前），同目录下需有 `examples/stream_input`。SmolLM2-135M-Instruct 使用 plain 配置并追加 `--paged-activations`，开启 BF16 分页激活及 logits。Qwen3-0.6B 使用 qk-norm 的完整窗口实现，保留该实现的内部精度。

每个模型分别对 1、19、129、257、513 token 输入生成 41 个 token，服务和 SDK、新旧版本的 token ID 与最终缓存长度均一致。两个模型输出列表的 SHA-256 分别为 `9234240e4c87a1ff58dca004ead874d224783fb7bead3b89c3342092b50128d6` 和 `2811c7f8a9f8d18e0b351705f8d9c438a614b3cb7f06e98c12065c843db27c60`。

单请求直接调用工作进程，每次给 1000 ms 预算。19 token 提示预填充后还需解码 11 个 token。两个模型的默认调度都从 11 次调用降到 2 次（8 + 3）。显式设置单步时两版均为 11 次，显式开启自动解码时两版均为 2 次。结果仅说明计划能选择已有调度策略，未测得同策略下的吞吐增益。尚需与外部引擎同条件比较性能与任务准确率。

## 迭代模型与动态张量合批

`1a01f242` 的合批用例在 CPU 与 RTX 5060 Ti 上分别通过。实测 12 个变长请求共 78 个更新步，逐条派发启动 78 次更新，动态合批启动 27 次，出现宽度 1 至 4。输出与逐条执行及独立算术参考一致。计数只包含更新算子。未据此推算吞吐。CPU 同时通过 ASan 和 UBSan 回放。

`1fc3ea80` 将 DDPM CIFAR-10 32 完整迭代迁移到张量游标。[验证记录](../replays/evidence/denoise-plan/README.md)覆盖 FP32 旧版与新版的 SDK 和服务入口，每条路径均跑了五个请求，合计 23 个去噪步。最终图像逐字节一致。该项没有验证扩散合批、BF16 语言模型或 SGLang 性能。

## 阶段计划、形状分桶与 CUDA Graph

`c5d3bf23` 通过 CPU、RTX 5060 Ti 和 CPU ASan/UBSan 分桶用例。两条并发存活的游标交错执行，前五步共享一个阶段计划，分别捕获两个 CUDA Graph 并重放三次。覆盖切换规格、缓存淘汰、状态描述变化、绕过缓存及重新创建会话。

[投影对照](../replays/evidence/tensor-dispatch/README.md#phase-plan-and-cuda-graph-comparison)比较动态规划、阶段缓存、阶段缓存加图回放。相对动态规划，图回放模式下 Q、Up、Gate 的单步耗时中位数分别下降 0.8%、8.9%、8.8%。Q 单独使用阶段缓存更快。九轮新增检查 10,506,240 个 BF16 元素，均逐位一致。结果仅适用于本机投影回放，不代表完整模型或与其他引擎的比较。

## 张量算子实测分派

`25e01d04` 与 `98ea9ec6` 把可选计时分派接入原生张量执行器。CPU 与 CUDA 用例验证候选兼容性、测量、冻结和缓存。RTX 5060 Ti 上的[真实权重投影回放](../replays/evidence/tensor-dispatch/README.md)使用 SmolLM2-135M-Instruct 的 BF16 词嵌入和第一层 Q、Up、Gate 权重。调整采样后九轮冻结期的 350,208 个输出全部与相同归约顺序的 CPU 参考逐位一致。九轮均保留默认候选。没有证明模型级加速，尚未验收完整模型质量与吞吐。

## 动态张量与阶段规划

执行器 `fc889138` 的[动态张量用例](execution-plan.md#动态张量与阶段规划)已通过 CPU F32 和 RTX 5060 Ti BF16 验证。直接 SDK 与共享调度各完成四次 compute，最终形状均为 3 × 513。每步逐元素检查结果。GPU 在宽度 4 和 512 选择双元素实现，在宽度 7 和 513 选择标量实现。实现顺序由测试包提供，尚未比较两种实现的耗时。

负例覆盖步长重叠、大小溢出、跨内存域、无兼容实现、缓存形状变化和前一步状态占用导致的超额。直接游标验证预检失败前未执行本轮首个算子。CPU 原生张量测试通过 ASan 与 UBSan 检查。尚无真实模型吞吐、精度和整机峰值结论。

## 第二阶段的会话缓冲区与显存压力

提交 `59332b94` 通过[执行计划测试](execution-plan.md#复现)。RTX 5060 Ti 上使用 CudaResidentPool 运行七节点 BF16 向量链，单游标预留 1 MiB，连续执行四轮。512 KiB 向量在两个设备地址间轮换，在用峰值 1 MiB。启用复用时触发四次缓存清理，关闭复用时为零次，所有元素与参考结果一致。256 KiB 向量可保留种子缓存，四轮只计算一次。每个向量增加到 512 KiB 加 2 字节时无法同时容纳输入和输出，执行器拒绝越界分配。游标销毁后 CUDA 池在用字节归零。

快照测试中两个版本占满配额，第三次写入失败。释放快照后直接调用原生游标重试成功。CPU 缓冲区用例另通过 ASan 和 UBSan 检查。上述峰值仅统计受测缓冲区，不包含 CUDA 上下文、权重或进程其他分配。尚未完成真实模型和多实例竞争性能验收。

## 第二阶段的跨步复用与临时值生命周期

契约 `83494ec3` 和执行器 `0815dc03` 通过[复现用例](execution-plan.md#复现)。CPU 与 RTX 5060 Ti 的三步累加样例增加了每步固定偏置 2，结果为 12。偏置算子从 3 次调用减少到 1 次，累计结果和阶段顺序一致。原生逐步重算对照覆盖 1、2、7、8、64、257 步，七节点链随步数改变向量长度，使用两个临时句柄槽位。Rust 工作区 465 项通过。增量测试用例用 GCC 的 ASan 与 UBSan 加 `-no-pie` 连续运行 10 次通过，默认 PIE 下空程序也出现过间歇性启动崩溃。

这组数据只覆盖协议样例。尚需验证真实设备张量的物理复用、会话预算压力和 BF16 模型等价性。

## 增量执行计划与原生游标

契约 `2a607a36` 和原生执行器 `8ec48990` 已通过[接入测试](execution-plan.md#复现)。本机 RTX 5060 Ti 的 CUDA 累加与 CPU 对照均得到 6，标量迭代得到 4。直接 SDK 与共享调度的各任务阶段顺序、输出一致。覆盖非法绑定、取消隔离、失败回滚、精确恢复和混合状态拒绝截断。Rust 工作区 464 项测试通过。尚未验收真实模型的精度、吞吐、动态合批或跨请求自动复用。

## 自动解码跨时间片累计单个 token 成本

通用生成执行器 `3f184477` 在可选自动模式中允许恢复后继续解码。[双实例回放](../replays/evidence/agent-mix/shared-placement/resume-decode/README.md)中，跟踪组后台解码派发从 2040 轮减少到 1871 轮，174 次恢复后继续执行均未超过工作进程预算。普通解码有一次耗时 27.524 ms，超过 24 ms 软预算。关闭跟踪时后台完成量持平，部分前台间隔 P99 升高。未通过持续竞争验收，默认仍为单步。

## CUDA 图同步频率的自动选择

执行器 `3d2c16d8` 支持 `MUXRT_CUDA_GRAPH_SEGMENTS=auto`，用同批次宽度实测的中点耗时和近期让出记录决定是否等待第一段及第三段。[双常驻和受限预算回放](../replays/evidence/agent-mix/shared-placement/graph-auto/README.md)中，SmolLM2 后台的前台派发 P95 降低，另一个方向收益不稳定。两档预算的输出与两段对照一致，显存峰值未增长。受限预算下只有一轮多完成 4 条后台请求，部分 token 间隔 P99 上升，常驻跟踪中有一次六步提交超过 24 ms。保留默认两段。

## CUDA 图分段与持续竞争

执行器 `016c743f` 支持在可让出的全窗口 BF16 解码中设置 `MUXRT_CUDA_GRAPH_SEGMENTS=4`。[双向固定到达回放](../replays/evidence/agent-mix/shared-placement/graph-checkpoints/README.md)验证了每个分段边界的让出和恢复。两个方向的前台派发和首 token P95 降低，部分 token 间隔 P99 升高。后台一轮少完成 4 条请求，其余持平。跟踪时有两次四段执行超过 24 ms 软预算。未通过持续负载验收，默认仍在中点让出。

## 同卡自动预热与交互请求

宿主 `bfc473e4` 在本地请求准备期间及每轮回执后 8 毫秒内推迟同队列自动加载。[双向冷启动回放](../replays/evidence/agent-mix/shared-placement/queue-prewarm/README.md)记录了 4 毫秒窗口的失败样本及扩大窗口后的复测。两个计划均从本地准备时，Qwen3 后续请求最大耗时从 685–697 毫秒降至 17–20 毫秒。反向有小幅回退，后台加载最多推迟约 5.2 秒。采样峰值均为 6396 MiB。持续竞争和等待中主动切换模型仍需单独验收。

## 长提示 BF16 投影的运行时选核

CUDA 后端 `8b1365e0` 在部分长提示长度上按需比较 32 行分块与 cuBLAS。[双模型交叉回放及重启诊断](../replays/evidence/agent-mix/shared-placement/long-bf16/README.md)中，预热后第二次运行相同长度的候选组耗时增加 1.88% 至 4.92%，第 4 至 13 次合计下降 0.57% 至 1.94%。对应输出一致，采样显存峰值不变。计入校验时有一组基本持平。

## 无共享前缀时的 BF16 末行注意力

CUDA 后端 `f082f932` 在末行投影通过逐位验证后，只计算最后一层需要的查询。[双模型服务与 CUPTI 回放](../replays/evidence/agent-mix/shared-placement/terminal-attention/README.md)中，单路 960 token 输入节省约 78 和 102 μs 的最后一层注意力时间。两版输出一致，采样显存峰值相同，sm_120 工作进程增大约 433 KiB。未观察到稳定的端到端提速。

## BF16 首批中部分请求共享前缀

CUDA 后端 `6b712d84` 支持在三路和四路首次合批中选择一个共享前缀的子集。[双模型交叉回放](../replays/evidence/agent-mix/shared-placement/prefix-groups/README.md)中，四路有三路共享时整批首 token 延迟下降 27.4% 至 34.9%，两路间隔共享时下降 15.6% 至 18.1%。中断后各会话独立恢复，逐 token 输出与旧版一致。数据仅覆盖合成输入和内部版本对照。

## 原生生成循环的主机分配

[六组隔离测试和双实例 BF16 回放](../replays/evidence/agent-mix/shared-placement/generation-allocations/README.md)验证了页号数组按需扩容和批内缓冲复用。主机分配次数减少约 56% 至 63%。真机窗口完成量和采样显存峰值相同，尚未证明端到端提速。

## 原生执行器分段计时

[自动解码耗时上升时的提前让出实验](../replays/evidence/agent-mix/shared-placement/decode-guard/README.md)可在历史回放中提前结束超时轮次，但独立真机测试未观察到超时率改善，Qwen3 后台在固定窗口内的完成量下降 4.55%。候选规则已在 `5ba86bc1` 撤回。

执行器 `6bf53e34` 在启用 `MUXRT_MEASURE_WORKER_STEPS=1` 时按批次报告前向、KV 提交和采样墙钟时间。[6677 MiB 双实例回放](../replays/evidence/agent-mix/shared-placement/generation-timing/README.md)通过逐 token 核验，8537 个后台解码轮次中有一次耗时 24.386 ms，第六次前向超过剩余预算。该结果只用于定位，自动解码仍为可选策略。

## 显存受限下的取消和恢复

[6677 MiB 双实例回放](../replays/evidence/agent-mix/shared-placement/decode-pressure/README.md)验证了两种模型顺序下的活跃 KV 换出、原会话恢复、取消后复用四个槽位、卸载清零与同一服务内重启。持续负载下自动策略提高了窗口内完成量。前台部分尾延迟上升，且一批超过 24 ms 软预算，未切换默认策略。

## 非流式生成的多步解码

执行器 `9addaede` 支持 `input.decode_steps="auto"`，按调度器时间片和本轮实测成本决定是否继续。[同卡固定到达回放](../replays/evidence/agent-mix/shared-placement/decode-auto/README.md)的 24 ms 时间片下，两个方向后台窗口完成量分别提高 10% 和持平。部分前台尾延迟上升，默认仍为单步。

执行器 `6c5d035c` 可按请求设置 `input.decode_steps`，默认仍为 1。[同实例 BF16 交替回放及高优先级插队](../replays/evidence/agent-mix/shared-placement/decode-steps/README.md)中，四步上限相对单步的解码吞吐配对增益中位数为 2.25%–6.94%，单轮时间增加。六次协作让出后均在下一轮派发前台请求。该结果不计入流式或外部引擎验收。

## 原生工作进程首次合批

主机与原生 SDK `a54887a0` 在支持新命令且无竞争截止时间时合并打开会话和首次执行。四路批次从五次往返减少至一次。[两个 BF16 模型的回放](../replays/evidence/agent-mix/shared-placement/initial-batch/README.md)中，首次执行步骤中位数缩短 30–290 μs，端到端延迟变化从下降 2.93% 到上升 5.20%。456 项 Rust 测试和原生批次、显存池、生成执行器测试通过。

## 八路满并发下的调度选择

主机 `cb6eea30` 新增可选的 `interactive-resident` 策略。[BF16 双向三轮回放](../replays/evidence/agent-mix/shared-placement/full-kv/README.md)中，两个四槽实例均满载，每组等待行数从 43 降至 21，总耗时中位数下降 9.4%–10.2%。后到组的 token 间隔 P99 增加 11.8–28.4 ms，默认交互调度继续采用原有票序。455 项 Rust 工作区测试通过。

## 原生 BF16 会话分区与连续前台请求

执行器 `8a2a9d3e` 增加可选的会话级 KV 分区。[三轮双向回放](../replays/evidence/agent-mix/shared-placement/session-kv/README.md)中，两个弹性实例在同一 6677 MiB 预算下，整实例换出共触发 30 次缓存等待，分区换出为 0 次。已加载的 Qwen3 和 SmolLM2 前台请求延迟中位数分别下降 21.75% 和 12.28%。首次请求略慢。此处仅与 MuxRT 整实例换出对比，外部引擎的预填充和解码验收仍需独立完成。

## 原生 BF16 活跃 KV 换出与恢复

主机 `a48eb34a` 和执行器 `a1856552` 通过[两模型互换角色的三轮单卡回放](../replays/evidence/agent-mix/shared-placement/live-kv/README.md)。Qwen3-0.6B 和 SmolLM2-1.7B-Instruct 生成期间，64 MiB KV 换出耗时 2.646–2.991 ms，恢复后生成结果与独立固定池一致。允许卸载的前台模型首次派发为 3.870–7.104 ms，含冷加载的完整请求为 470.176–807.539 ms。永久固定额度会阻止恢复时，前台延至后台结束后加载。可选路径按实例整体等待，使用额外锁页主存。默认部署不变。

## 原生 CUDA 池的物理回收与恢复

执行器 `fa772b74` 支持复用或释放模型显式交还的空闲块。调度器 `0a083089` 排除了恢复时受到保护的缓存。[单卡四组回放](../replays/evidence/agent-mix/shared-placement/sustained/fixed/loans/README.md#原生池物理回收)中，后台进程实测分别释放 64、32、64、96 MiB，活跃数据保留，继续执行后欠额清零。未测试有效 KV 页换出或原生 Dense 固定池切换。

## 原生 C++ 可调显存池

`0ec18064` 在原生模型 SDK 增加可选的 `ResidentPool`，由 CUDA 插件实现设备分配。[四次原生服务回放](../replays/evidence/agent-mix/shared-placement/sustained/fixed/loans/README.md#c-原生可调池)使用同一个测试包。新主机按实际缺口借用 0 或 48 MiB，后台数据保持 32 MiB，恢复后另行申请和读写 96 MiB 成功。协议测试覆盖固定计划拒绝、错误域、过量回收、超额分配和分次归还。该池只出借空闲额度，未验证回收已分配的物理页。原有固定内存模型未切换分配器。

## 单卡额度回收与持续调度实测

[RTX 5060 Ti 服务回放及双模型对照](../replays/evidence/agent-mix/shared-placement/sustained/fixed/loans/README.md)验证调度器 `39b609a7` 在两种预算下将外部 CUDA 测试包的借用额度从 96 MiB 分别降至 0 和 48 MiB，后台保持驻留，续跑后无欠额。该结果针对账面额度。另用固定内存的两个原生 BF16 模型测得新旧版前台各 1024/1024 组在 24 ms 内完成，输出逐 token 一致，采样峰值 6396 MiB，后台全程吞吐未呈现一致增益。

## 跨实例借用额度和物理回收

整机调度器在发出额度回收指令前检查各内存域的缺口。未分配额度只抵扣账面占用，物理缺口仍需实际回收。若必须同时借用额度并卸载空闲实例，先申请差额，每次回执后重新决定。执行器继续持有内存池，调度器按回执和采样更新账本，协议不变。

`cargo test --offline -p dispatch` 的准入用例覆盖额度不足、另一内存域不足、可用显存不足，以及借用 10 MiB 后卸载 25 MiB 空闲实例、前台完成并续跑后台会话。测试使用模拟回执，未测量 GPU 上的持续竞争时延。

## BF16 发布的跨预算逐题复核

同一模型的四次原生执行均须保留两个对照在两个启动顺序下答对题目的并集。每组历史题也逐一检查两个部署，核对执行器、插件、精度、布局及预算。答题集合与完整 token 差异分别报告。按[批内前缀复用的复测命令](../replays/evidence/agent-mix/bf16-matrix/alternate/batch-prefix/README.md#复测)重算归档，两个 Dense 模型的当期题集均通过。SmolLM2 在 5328 和 4600 MiB 下均保留 vLLM 的 19/19，均只保留 SGLang 的 19/20，缺失 add/1。含历史题集的发布检查失败。未重测吞吐。

## 分页 BF16 激活精度的外部对照

执行器 `fefad741` 新增可选的 `paged_activation_dtype=BF16`。使用显式共享词表权重、BF16 词表输出和无损专家布局，[四路 MoE 同卡对照及三组题集复核](../replays/evidence/agent-mix/bf16-matrix/paged-activations/README.md)通过。对 SGLang 1.0.0 两个顺序的最低输入与解码吞吐增益分别为 46.15%、48.73%，对 vLLM 0.35.0 Triton 分别为 73.72%、19.45%。采样峰值为 2884 MiB，两个参考分别为 4182 和 3104 MiB。原先丢失的 copy/0 恢复，四次原生输出一致。

**适用范围仅限上述配置和负载。** 合成测试中，可选配置对内存生成参考与磁盘重载参考仍有 6/40 和 2/40 条严格 token 差异，默认配置保持不变。Dense 历史答题问题与其他架构的验收仍独立跟踪。

## 分页解码的驻留容量与外部 MoE 对照

执行器 `fe72b248` 在计划准备时查询内联追加内核的实际驻留容量。[四路同卡复测](../replays/evidence/agent-mix/bf16-matrix/resident-decode/README.md)中，MoE 长、短提示解码吞吐相对 `4aa616cb` 分别提高 1.95% 和 0.85%，短提示输入吞吐下降 2.97%。各组新旧输出一致。

**外部验收未通过。** 单独启用 BF16 词表输出与无损专家打包后，SGLang 两个顺序的速度与显存达标，但 MuxRT 丢失 copy/0。vLLM 两次反序的单 token 探测与流式首 token 不一致，两组均被拒绝。前版执行器在同一配置下输出相同，仍需排查质量差异。

## BF16 分页注意力的历史 KV 读取

CUDA 后端 `4aa616cb` 与 `67b02e70` 的[五组同卡交替复测](../replays/evidence/agent-mix/bf16-matrix/paged-history/README.md)覆盖短提示与八示例长提示。四路长提示下，Dense 和 MoE 的解码吞吐分别提升 26.84% 和 4.36%，单路 MoE 提升 13.93%。四路短提示下分别提升 3.95% 和 1.56%，其中 MoE 输入吞吐下降 1.08%。各组新旧执行器生成结果逐 token 一致，采样显存峰值不变。同一 MoE 长提示在单路和四路的 32 条输出也一致。以上均为内部对照。

## BF16 通用分页执行器

执行器 `67b02e70` 与 `afbc6073` 的[同卡交替复测](../replays/evidence/agent-mix/bf16-matrix/paged-prefix/README.md)中，四路公共前缀使 Dense 和 MoE 的客户端输入吞吐分别提升 23.19% 和 16.40%。默认 MoE 短前缀未触发复用。三组完整生成结果均与旧版一致，采样显存峰值不变。该测试没有证明解码加速，也未复测外部引擎。

## BF16 批内前缀复用后的外部对照

[双顺序测量与失败记录](../replays/evidence/agent-mix/bf16-matrix/alternate/batch-prefix/README.md)覆盖主机 `3493280c`、执行器 `afbc6073`、Qwen3-0.6B 与 SmolLM2-1.7B-Instruct。对 SGLang 和 vLLM 的八次有效对照中，客户端输入吞吐最低提升 39.03%，解码最低提升 17.06%，采样峰值均低于对照，当前题集各方同为 17/32。首次 Qwen3 对照中 vLLM 超出预算，已保留并按相同预算复测。**包含历史题集时仍未通过**，SmolLM2 未保留 SGLang 答对的 add/1。

## BF16 同批公共前缀与持续争用

执行器提交 `afbc6073`。[两组同卡回放和复测入口](../replays/evidence/agent-mix/shared-placement/sustained/fixed/prefix/README.md)固定主机、调度、权重与校准配置。四路前台提示各有相同的 24 个开头 token，合计 263 行查询压缩至 191 行，每个请求仍拥有独立 KV 页。40、30、24、20 毫秒四种到达间隔的前台 P95 均低于 24 毫秒。20 毫秒间隔下 P95 从 108.657 降至 18.809 毫秒，按时完成从 8/256 提高至 255/256，最长一组 25.085 毫秒。后台全程吞吐从 673.66 提升至 745.72 token/s，采样峰值均为 6396 MiB。

独立完整生成回归共 128 条、8192 个输出 token 均与旧版一致。CUDA 分页测试及两个模型的暂停、取消、槽位复用和乱序恢复通过。该结论限定于具有公共前缀的三路或四路 BF16 行缓存执行路径，不覆盖无重复前缀的加速或外部推理引擎对比。

## 持续过载时保护等待多轮的后台批次

调度提交 `3493280c`。同优先级的校准请求到达、加载回执复查和派发前复查都保护已等待两轮的在执行批次。更高优先级与显式时限仍可触发协作让出。调度和主机测试共 308 项通过。

[两组同卡 BF16 回放](../replays/evidence/agent-mix/shared-placement/sustained/fixed/aged/README.md)在 20 毫秒过载间隔下将上述批次的中断次数从 5/71 降至 0/69，后台最长输出间隔从 198.38 降至 113.43 毫秒。到达期间后台交付从 332 增至 356 个 token，全程吞吐下降约 0.2%。前台 P95 从 108.557 增至 109.603 毫秒。其余三个间隔均未触发保护。持续过载时的前台时限仍未满足。

## 持续争用时的交互式让出

调度提交 `a0b98bec`。[三组同执行器对照](../replays/evidence/agent-mix/shared-placement/sustained/fixed/reserve/README.md)将校准等待余量中留给派发、回传与波动的比例从十分之一提高到三分之一。按后台进度触发和固定 40 毫秒间隔的前台 P95 分别为 23.667 和 23.970 毫秒。固定 30、24、20 毫秒间隔仍超过 24 毫秒。24 毫秒间隔下，按时完成组数从 172/256 提高至 217/256，到达期间后台输出从 732 降至 716 个 token。20 毫秒过载下 P95 从 105.983 增至 106.772 毫秒。两个版本输出逐 token 相同，采样峰值相同。

## 主存和显存同时不足时保留可复用实例

调度提交 `38bf92f0`。开启 `evict_idle_fixed` 后，调度器在单个候选无法与任一其他候选共同满足多域缺口时检查互补组合。每次只发出一次卸载命令，等回执后再做决定。常规路径沿用原排序，额外搜索最坏需对空闲候选做两两比较，不保证三个及以上候选的全局最优。

`cargo test --offline -p dispatch` 通过 197 项。[四模型 CUDA 回放](../replays/evidence/agent-mix/idle-retirement/README.md)在受控双域预算下将卸载数从 3 降至 2。两个版本各运行两次，SmolLM2 回访由 257–261 毫秒降至 14–16 毫秒，逐请求输出摘要一致。该结果仅覆盖 P2 的空闲回收场景。

## BF16 双基线与历史答题回归

[同一版本的原始记录和复测入口](../replays/evidence/agent-mix/bf16-matrix/alternate/live-release/README.md)覆盖 RTX 5060 Ti 上的 Qwen3-0.6B 和 SmolLM2-1.7B-Instruct。对照 SGLang 1.0.0 和 vLLM 0.35.0，分别交换启动顺序。种子 20261229 的八次对照中，预填充吞吐最低提升 12.01%，解码最低提升 17.26%，采样峰值均较低，双方每次均答对相同的 17/32 题。两次预填充提升的配对置信区间下界低于 10%，小样本仍有波动。

**包含历史题集时未通过。** 当前两个 SmolLM2 部署在种子 20261218 下均保留 vLLM 答对的 19 题，包括此前丢失的 copy/6。种子 20261217 下仅保留 SGLang 答对的 20 题中的 19 题，仍丢失 add/1。历史回放只比较答案，不混用不同版本的计时。

## CUDA 动态形状交替选核

[共享选核器](../src/plugins/devices/cuda/native/include/muxrt/kernel_pair_tuning.cuh)按算子位置和形状分组保存已完成的计时，继续复用同一组 CUDA 事件。[GPU 回归](../src/plugins/devices/cuda/native/tests/kernel_dispatch.cu)在 RTX 5060 Ti 上用真实事件和合成核耗时交替提交两种形状，每次各执行一个核。原实现第二次访问第一种形状就重新从候选 0 开始。修复后，64 和 128 字节工作区预算分别允许 2 和 3 个候选，各自第 6 和第 9 次调用完成三轮比较，分别选中候选 1 和 2。还覆盖部分执行、取消、候选变化、重启和图捕获。该测试验证动态选核的正确性，不能推算模型吞吐提升。

工作区、24 种 SwiGLU 形状、21,627 次 BF16 矩阵比较、分块投影和预填充回归通过。未完成的计时只驻留主机内存，设备工作区和持久化格式不变。接口见[模型包文档](model-packages.md)。

### 部分权重常驻时的服务验证

[两种显存预算和四组交叉回放](../replays/evidence/agent-mix/bf16-matrix/alternate/interleaved-timings/README.md)交替提交 263 和 320 个输入 token，每个请求生成一个 token。4705 MiB 配置仅最后一层需要恢复 QKV 权重，修复后两种长度的分块投影均完成选核，各复用 51 次。4193 MiB 配置仅 7 层保留直接投影权重，单轮不足以完成 9 次采样。直接投影也改用跨轮计时后，两种长度均完成选核，各复用 61 次。两个旧版在对应位置均未留下完整计时。

所有输出逐 token 一致，两组配置的采样峰值分别保持 4526 和 4014 MiB。直接投影的两轮平均请求延迟分别减少 0.095 和 0.037 毫秒，P95 一降一升。分块投影的平均延迟分别增加 0.038 和 0.024 毫秒。此次仅验证交替负载下的选核与复用，未证明端到端稳定加速。

## 首次响应后的协作让出

[共享调度器回归](../src/platform/crates/dispatch/tests/admission/measured_order.rs)覆盖四种回执。只报告部分工作时保留首输出保护，首次 token、增量输出或输入边界结束保护。每种情形连续提交 8 个同优先级请求，检查各次让出决策、原任务恢复、最终完成与队列清空。

双工作进程回放在同一 CUDA 队列上预热两个实例，开启 `MUXRT_COOPERATIVE_YIELD=1`。两个计划的输入范围均匹配且等待余量为零，前台在后台第二轮的第一次张量更新后到达。[运行记录](../replays/evidence/agent-mix/shared-placement/opening-handoff.json)中键 0、1 表示上一轮报告的 token 数。旧版在两种情况下均连续执行 8 次更新。新版在 0 时仍连续完成 8 次，在 1 时先执行 1 次、让前台完成、再执行 7 次。两版最终计数均为 8。该测试用同步屏障控制到达顺序，不能证明实际模型的延迟达标。

### 双模型持续争用与解码中途让出

[三组交叉回放和原始记录](../replays/evidence/agent-mix/shared-placement/sustained/README.md)在 RTX 5060 Ti 上运行四路 Qwen3-0.6B 生成，逐批插入四路 SmolLM2-1.7B-Instruct 请求。两者均预热，开启交互策略与协作让出。独立负载下，24 毫秒内完成的前台组数从 1/128 提升到 125/128，P95 从 25.769 降至 23.580 毫秒，最长 29.228 毫秒。后台每版均生成 4096 个 token，吞吐从 624.31 变为 623.99 token/s。所有输出逐 token 一致，采样峰值均为 6396 MiB。仍有 3 组超时。该回放按后台进度触发请求，未验证固定到达速率下的排队上限。

### 固定间隔下的队列积压

[固定间隔回放](../replays/evidence/agent-mix/shared-placement/sustained/fixed/README.md)保持两端执行器一致，仅切换共享调度器。前台按时钟独立到达，每轮 32 组，每组 4 个请求。从计划到达算到组内最后一条响应。每 24 毫秒一组时，前台 P95 从 52.352 降至 26.371 毫秒，24 毫秒内完成的组数从 8/128 增至 56/128。到达期间后台每轮平均产出从 106 降至 81 个 token，计入后续追赶的全程吞吐为 669.50 和 669.77 token/s。两版输出逐 token 一致，采样峰值均为 6396 MiB。

每 20 毫秒一组时，两版最多都积压 5 组，后台最长输出间隔从 113.49 增至 122.15 毫秒。当前仍未满足持续负载下的延迟目标。该测试只比较 MuxRT 版本，不能证明相对其他引擎的加速。

### CUDA 协作预填充的提交与同步

[两组固定间隔交叉回放](../replays/evidence/agent-mix/shared-placement/sustained/fixed/README.md#cuda-submission-during-cooperative-prefill)保持主机和校准不变。仅在启用协作让出且没有时间预算时，用 CUDA 事件等待上一层，允许当前层仍在执行。轮询后到达的提示可能多等一层。限时任务继续按实际完成时间检查。

每 24 毫秒一组时，两次前台 P95 分别从 29.145、28.337 降至 25.403、25.554 毫秒，仍未过线。后台同期产出从 82、84 增至 89、86 个 token。每 20 毫秒一组时，新版仅处理前台就平均需要 21.432、21.441 毫秒，后台全程吞吐分别下降 0.20% 和 0.56%。逐 token 一致，采样峰值均为 6396 MiB。中断恢复测试在两个模型上连续暂停预填充三次，取消同批另一任务并复用其资源，恢复后的输出与独立运行一致，固定池用量不变。

## 通用 BF16 四路合批与 MoE 服务验收

[原始记录与复测入口](../replays/evidence/agent-mix/bf16-matrix/routed/README.md)覆盖单张 RTX 5060 Ti、相同权重、四路请求和 448 MiB 分页 KV。CUDA 执行器在已有工作区内合并独立提示，各请求单独维护 KV。合批前后 32 条输出逐 token 一致。

相对 vLLM 0.35.0 显式 Triton MoE 后端，两种运行顺序的输入吞吐分别提升 88.41% 和 62.63%，解码变化为 −0.04% 和 +0.51%。采样显存峰值为 2884 对 3104 MiB。严格判分为 13/32 对 14/32，合批前后均少答对 copy/0。**解码和质量未达标**。首次反向对照首 token 不一致，保留失败记录后重跑双方。SGLang 输出全零，无法验收。独立合成测试另有一次 BF16 最高分并列时选词不同，尚无证据将其与 copy/0 关联。

### 小批量专家投影

[新旧版本交叉测试](../replays/evidence/agent-mix/bf16-matrix/routed/README.md#interleaved-expert-projections)使用相同检查点和请求。交错访问专家权重并融合单路加权后，解码从 751.75 和 756.70 提升至 812.92 和 809.45 token/s。输入吞吐下降 0.66% 和 0.27%。两轮均保持全部 2048 个输出 token 和 2884 MiB 采样峰值。独立 GPU 测试在图重放时改变路由，覆盖 1、4、8 路选择及 64 条路由边界，与原直接投影结果逐元素相等。外部对照再次出现首 token 变化，保留原始数据，未通过验收。

[可选 BF16 专家权重无损读取](../replays/evidence/agent-mix/bf16-matrix/routed/README.md#lossless-bf16-expert-reads)在相同四路请求上与原版逐 token 一致。相对 vLLM Triton，两种顺序的解码提升 16.77% 和 16.63%，输入吞吐变化为 −17.90% 和 +7.85%。严格得分仍为 13/32 对 14/32，丢失 copy/0。索引额外占用 11.8125 MiB。综合验收未通过，默认关闭。

[分组投影复用后的交叉实测](../replays/evidence/agent-mix/bf16-matrix/routed/README.md#sharing-expert-weights-across-route-tiles)显示，普通 BF16 和可选无损读取相对各自旧版的输入吞吐提升 12.58% 和 56.76%，解码变化 −0.40% 和 +0.22%。两组各自逐 token 一致。启用无损读取与 vLLM Triton 比较，两种顺序的解码提升 15.63% 和 15.45%，置信区间下界均低于 15%。vLLM 先运行时首组孤立请求耗时 428.76 毫秒，放大了输入收益。反向顺序的输入提升为 58.24%。两轮均丢失 copy/0，严格得分仍为 13/32 对 14/32，未通过综合验收。

### 分页词表输出精度

[双面板记录与复核入口](../replays/evidence/agent-mix/bf16-matrix/routed/README.md#paged-output-precision)使用相同的 CUDA worker、BF16 输出分数和无损专家读取，在同一张 RTX 5060 Ti 上对照 vLLM 0.35.0 的 Triton MoE 后端。两个面板共 64 条不同提示，各测正反顺序。输入吞吐提升 43.55% 至 56.57%，解码提升 15.89% 至 19.57%，采样峰值 2884 对 3104 MiB。首组均为 14/32，新组均为 16/32，四次对照均保留全部原有正确答案。仅此配置通过这两组服务验收。

默认 FP32 分数路径仍通过八组随机模型回归。可选 BF16 分数路径在 64 维头、纯专家层、两会话的随机模型上第三个 token 与参考不同，暂不默认启用。旧分页记录未声明输出精度，仅用于诊断。SGLang 和其他模型的结果仍需独立验证。

### 按 L2 容量选择专家投影

在 RTX 5060 Ti 上按[测试说明](model-packages.md#routed-bf16-swiglu-experts)中的专家算子命令启用 `MUXRT_PROFILE_EXPERTS=1`。下表为 CUDA Graph 单次重放的微秒数，每个值取 7 轮、每轮 100 次的中位数。使用相同输入和完整工作区，按默认、设备、设备、默认顺序运行。各组输出均逐元素相等。

| token 数 / 每行选择数 / 专家数 | 隐藏宽度 / 中间宽度 | 默认 | 设备 | 设备 | 默认 |
|---|---|---:|---:|---:|---:|
| 15 / 1 / 4 | 1024 / 3072 | 360.52 | 184.32 | 184.33 | 360.76 |
| 32 / 4 / 64 | 1536 / 512 | 1216.11 | 619.97 | 619.89 | 1216.51 |
| 32 / 8 / 128 | 1024 / 256 | 740.22 | 441.26 | 441.07 | 740.57 |

以下三组实测使用普通 BF16 分组投影。设备计划根据 L2 和每个专家的平均路由数决定是否复用权重。每个 warp 最多处理同一专家的四块输入，保持原有分块内的累加顺序和显存工作区。默认列为未传入 L2 容量的单块路径，测量方法同上。

| token 数 / 每行选择数 / 专家数 | 隐藏宽度 / 中间宽度 | 默认 | 设备 | 设备 | 默认 |
|---|---|---:|---:|---:|---:|
| 192 / 1 / 3 | 1024 / 3072 | 288.59 | 247.72 | 247.45 | 288.99 |
| 192 / 2 / 16 | 768 / 512 | 131.22 | 114.36 | 114.42 | 131.20 |
| 192 / 4 / 8 | 2048 / 1024 | 586.74 | 435.04 | 434.87 | 587.82 |

GPU 回归同时覆盖模拟缓存边界、二维网格上限、工作区不足时回退及图重放中的路由变化。发布版测试新增 15 token 输入，纯专家层和混合层、64 和 128 维头、2 和 4 会话的八组输出均与参考实现连续六步一致。仅实测一张显卡，算子计时不能证明端到端服务达标。

## 通用 BF16 分页 KV

[分页注意力测试](../tests/fixtures/native_pages/attention.cu)在 RTX 5060 Ti 上通过 9 组形状。覆盖 64 和 128 维头、乱序物理页、交错请求、逐 token 追加、分组及非分组计算。逐元素检查实际 KV 写入，并将输出与预先舍入 KV 的 FP32 路径再舍入到 BF16 后的结果比较，全部一致。

路由服务测试在带 cuBLAS 和不带 cuBLAS 的构建中分别验证 4 个三层随机检查点，覆盖 64 和 128 维头、混合层和全专家层。每种构建的 12 个请求共 72 个输出 token，与 Transformers 5.25.1 逐项一致。最长的 1018 个输入 token 分为 4 次预填充，另有双请求合批解码。两个头维度下，[部署计划中的 KV 字节数](../extensions/dense-cuda/README.md#paged-kv-precision)分别为 3 MiB 和 6 MiB，均为相同形状 FP32 缓存的一半。SmolLM2-135M-Instruct 和 Qwen3-0.6B 各通过两组 CPU 参考回归。尚未验证真实训练 MoE 的质量、服务吞吐及显存峰值。

## 路由专家接入生成服务

原生解码器服务测试在 RTX 5060 Ti 上通过带 cuBLAS 的发布构建和不带 cuBLAS 的构建。两种构建分别导入两个三层随机 BF16 检查点。混合层使用独立专家权重和归一化 top-2，全专家层使用三维合并权重和未归一化 top-2。每个检查点输入 6、97、273 个 token，分别生成 6 个 token。每种构建的 36 个输出 ID 均与 Transformers 5.25.1 一致，执行轨迹覆盖双请求合批解码及分块预填充。超限 top-k、专家维度错误和非法层号均在导入时拒绝。SmolLM2-135M-Instruct 通过两组 CPU 参考回归，Omni 共享解码器编译通过。

首次接入使用 FP32 分页 KV。测试验证了从导入到生成的执行流程，未验证训练完成的 MoE 整模质量、同精度 BF16 KV 吞吐或峰值显存。

## BF16 专家分组计算

[CUDA 专家回放测试](model-packages.md#routed-bf16-swiglu-experts)在 RTX 5060 Ti 上用 hf-ember-1-preview 第一层权重和固定随机输入连续运行三轮。97 行、每行 5 个槽位的专家计算耗时分别从 350.17、350.90、351.07 微秒降至 168.29、168.18、168.27 微秒。含路由的联合回放为 180.44、180.38、180.56 微秒。单行沿用原路径，专家计算均为 8.19 微秒。分组表在 97 行占用 4504 字节。该形状联合回放相对 PyTorch 参考的最大 L2 相对误差为 0.0000699677。这是单层算子对照，未测完整模型服务性能或显存峰值。

每轮另测 6 组边界形状，覆盖 15 和 16 行、稀疏路由、非整块尾部、4096 和 4100 个槽位。检查重复回放、路由集中到单一专家、越界编号、工作区保护字节及仅授予最小工作区时的回退。共享矩阵乘法指令抽出后，MHA64 回归的 19456 个输出 RMS 误差仍为 0.000186924。

## BF16 路由和专家联合回放

[设备端路由测试](model-packages.md#routed-bf16-swiglu-experts)在 RTX 5060 Ti 上通过 24 次联合图回放，覆盖 softmax、sigmoid、sqrt_softplus、偏置、归一化开关、共享专家和相同分数。专家编号与 PyTorch 参考一致，系数通过 rtol=1e-5、atol=1e-6 检查。按硬件分派和固定 256 线程的编号及系数逐位一致。hf-ember-1-preview 第一层权重使用随机输入、取反输入和零输入时，1 行和 97 行最终输出最大相对 L2 误差分别为 0 和 0.000204785。

单行路由回放从 8.20 降至 5.30 微秒，联合回放为 12.29 微秒。97 行保留 256 线程，路由、专家、联合回放分别为 8.21、350.20、360.89 微秒。各段独立计时，重复使用同一层权重和输入。这些数据仅用于定位算子瓶颈，尚无完整 MoE 服务吞吐和准确率结论。

## BF16 路由专家算子

[CUDA 设备插件测试](model-packages.md#routed-bf16-swiglu-experts)在 RTX 5060 Ti 上完成 12 次图回放对照。合成输入覆盖 7 个专家、非整 warp 向量尾部和可选截断。另从本机 hf-ember-1-preview 第一层取出 63 个路由专家、1 个共享专家和门控参数，随机输入分别为 1 行和 97 行，每行选择 4 个路由专家并追加共享专家。初次路由相对 PyTorch BF16 的 L2 误差分别为 0 和 0.000193202。重复选择同一专家、部分屏蔽及全部越界后仍通过，工作区两端保护字节完整。验证范围限于单层专家执行，尚未接入完整 MoE 服务或对照主流引擎。

## BF16 注意力概率残差

64 维多头注意力在预填充和解码中都使用第二个 BF16 乘积补偿概率舍入误差，FP32 累加，权重与 KV 仍为 BF16。独立双精度对照的 19456 个元素上，均方根误差从 0.000233829 降至 0.000186924。

同一可执行文件在 RTX 5060 Ti 上完成 [SmolLM2-1.7B-Instruct 双向对照](../replays/evidence/agent-mix/bf16-matrix/alternate/probability-residual/README.md)。对 vLLM 0.35.0 的 20261218 题集，输入吞吐提升 22.51% 和 23.97%，decode 提升 20.97% 和 20.61%，两边答对 19/32，输出 ID 一致。重新校准使本机采样显存峰值比修正前增加 320 MiB，仍低于 vLLM 154 MiB。固定原布局也恢复了 copy/6。对 SGLang 1.0.0 的 20261228 题集，输入吞吐提升 27.39% 和 26.04%，decode 提升 17.74% 和 17.25%，双方答对 16/32，sort/6 生成内容不同。旧题集 20261217 的 add/1 仍未恢复，跨负载质量验收尚未完成。

## BF16 双缓冲还原和矩阵乘法

CUDA 插件在已有工作区里交替使用两个缓冲区，将权重还原和矩阵乘法的依赖捕获到同一张图。每个投影位置只保留最近一张图。不同层的权重地址按调用更新。CUDA 测试覆盖切换权重、移动工作区与输出、边界保护和受限池回收。

[RTX 5060 Ti 四请求对照](../replays/evidence/agent-mix/bf16-matrix/alternate/overlap-panels/README.md)中，直接提交双流的原型输入吞吐下降 1.70%，已弃用。图版本相对旧版输入吞吐提高 10.84%，decode 变动 −0.10%。恢复默认描述后，在先前未通过的 20261228 题集上，SmolLM2-1.7B-Instruct 相对 SGLang 1.0.0 两个启动顺序的输入吞吐分别提升 22.25% 和 26.62%，decode 提升 18.16% 和 16.88%。输出 token 一致，均答对 16/32，采样峰值 5134 / 5328 MiB。结果限于该回归负载。

## BF16 权重还原分块与 GPU 启动网格

CUDA 后端按 CUTLASS 实际启动的 token 和通道维度估算每个 SM 的线程块数。RTX 5060 Ti 上，[分块测试](../replays/benchmarks/native_stock/bf16_panel.cu)通过 CUDA Graph 核对 9 种长度的实际网格，并按 7 种 SM 数量枚举可行宽度。321 个 token、36 个 SM 时跳过无法均分的小分块。263 个 token 的候选保持 3072 个通道，网格为 9 × 24。启用和关闭 CUTLASS 的构建均通过三种投影形状、2 至 512 全部长度和最长 4096 的抽样检查。

短分块及视图计时缓存已换版。在独立插件副本启用 `bf16_single_copy` 和 `bf16_prefill_cache`，设置 `bf16_prefill_probe_tokens=321`，使用 重启脚本 对 SmolLM2-1.7B-Instruct 运行 4600 MiB 预算的[服务测试](../replays/evidence/agent-mix/bf16-matrix/alternate/view-restarts/grid-321.json.gz)。缓存命中、截断修复和缩小授权均保持相同输出。本次修复未证明端到端吞吐提升。

## BF16 合并注意力与 SGLang 复测

同一校准记录、5328 MiB 预算下，SmolLM2-1.7B-Instruct [两套题双向对照](../replays/evidence/agent-mix/bf16-matrix/alternate/packed-mha/sglang/README.md)的四组 decode 增益均超过 15%，未丢失对照答对的题，采样显存峰值低 194 MiB。输入吞吐提升 6.94% 至 14.71%，其中一组低于 10%，尚未稳定达标。

## BF16 多请求注意力合并

CUDA 插件在 64 维多头注意力预填充中将 2 至 4 个独立区间合到一次启动。12 组非等长、乱序页表测试与独立启动逐位一致。[四请求服务对照](../replays/evidence/agent-mix/bf16-matrix/alternate/packed-mha/README.md)的输入吞吐增加 1.18%，全部输出 token 一致，显存采样峰值均为 4462 MiB。该结果限于同一基础布局下的新旧版本对照。

## 校准记录按执行模式隔离

在 RTX 5060 Ti 上复用同一份双模型部署，旧版在同时关闭协作让出、恢复继承 CPU 亲和性、启用图内传输后仍命中 216950 和 21056 微秒两份记录。新版忽略缺少模式信息的旧记录。在独立缓存中以 `MUXRT_COOPERATIVE_YIELD=1 MUXRT_CPU_PLACEMENT=pair MUXRT_CUDA_GRAPH_TRANSFERS=0` 对短请求重新运行 `tune`，再运行 模式切换检查（参数为 CLI 路径和部署文件）。单独关闭让出、改用 compact 或 inherit、开启图内传输均未复用该记录，恢复原设置后重新命中 21556 微秒。此检查验证计时缓存隔离，不衡量性能收益。

## 续算耗时与队列竞争

主机校准器按调度轮次去重，统计所有请求首输出后的单轮耗时 P95。工作负载可用 `continuation_target_us` 参与布局排名。解析器在同一计算队列上比较已选计划与前台等待预算。[双模型实测](../replays/evidence/agent-mix/continuation-budget/README.md)中，选中计划的 P95 为 3546 微秒，超过 2944 微秒预算。两组回放中仅 1/32 组短请求达到 24 毫秒目标，显存采样峰值从 6524 降至 6204 MiB，长请求平均完成时间略增。该指标可以提示风险，尚未证明能稳定降低短请求延迟。

## 同一部署内按模型校准

`muxrt tune` 可按工作负载中的 `model` 选定联合部署中的唯一模型。主机按同池其他计划的最低可用配置扣除显存，每次只运行选中模型，解析时再组合各自的实测候选。[双模型验证](../replays/evidence/agent-mix/joint-calibration/README.md)在 7100 和 6800 MiB 预算下自动切换布局，分开校准并搜索同样的配置也会选到相同布局。相对限制长模型存储配置的对照，吞吐分别增加 14.21% 和 14.71%，显存峰值分别增加 128 MiB 和减少 192 MiB。所有输出逐 token 一致。解码期间到达的短请求组仍全部超过 24 毫秒。

## 协作预填充的让行检查频率

[同一主机的 CUDA 插件对照](../replays/evidence/agent-mix/turn-window/README.md)固定校准结果和模型，启用协作让行且不设时间片。共享预填充路径从每四层检查一次改为每层检查一次。固定延迟 4 毫秒时，短请求组在 24 毫秒内完成的比例从 2/16 提高到 15/16，仍有一组耗时 27.029 毫秒。另一个题集按 2 到 16 毫秒延迟插入，达标数从 9/16 提高到 16/16。所有对照的输出逐 token 一致，采样峰值均为 6396 MiB。未发送让行信号时，长预填充平均增加 0.193 毫秒。默认关闭协作让行，解码路径未变。

## 长任务执行期间的首步让行

[双模型延迟到达回放](../replays/evidence/agent-mix/late-opening/README.md)开启协作让行，在固定布局上切换首输出等待预算。长预填充途中到达的短请求组平均耗时从 40.566 降到 24.811 毫秒。16 次暂停后均按原输出恢复，长请求平均耗时从 70.992 增至 71.704 毫秒。解码途中到达时两组均需等待每路再交付一个 token。两项实验均未达到 24 毫秒目标。调度器保留局部执行的计时记录，避免用已请求让行且尚无输出的耗时预测完整执行时间。

## 首输出目标与跨模型调度

解析器将选中布局的首输出剩余等待时间写入 `opening_slack_us`。交互调度器对同一预热队列中同时到达、排序相同且输入范围匹配的首步请求使用该提示。[双模型开关对照](../replays/evidence/agent-mix/shared-placement/README.md#automatic-ordering-with-the-same-latency-placement)固定双常驻布局，客户端不指定优先级。短请求组平均耗时从 27.802 降到 21.398 毫秒，24 毫秒内完成的组数从 0/16 增至 16/16。输出逐 token 一致，采样峰值均为 6396 MiB。该实验未覆盖长任务执行途中到达的请求。

## 多实例共享显存的布局选择

主机部署解析器按物理内存池组合已校准的候选。回归测试
`shared_pool_can_trade_local_latency_for_larger_measured_savings`
在 200 MiB 模拟预算下，允许第一实例节省 20 MiB、增加 5 微秒，让第二实例减少 40 微秒。两个实例的校准耗时之和从 200 降至 165 微秒。测试穷举四种组合，按三组耗时、五档可行预算和两种声明顺序核对最优值，另查预算不足和缺少校准时的回退。以上数字来自测试输入。

[RTX 5060 Ti 双模型实测](../replays/evidence/agent-mix/shared-placement/README.md)在 7100 MiB 预算下同时提交四条长请求和四条短请求。长请求仅校准常驻配置。相同候选下，联合分配比旧分配器提高混合吞吐 13.05%，短请求组平均完成时间从 27.71 增至 35.05 毫秒。为短请求设置 24 毫秒首输出目标后重新校准，解析器恢复双常驻配置，但等优先级下 16 组仍全部超时。固定该配置并显式提高短请求优先级后，16 组全部达标，混合吞吐变化 −0.11%。三个对照的输出逐 token 相同。该结果只覆盖同步突发请求。

## BF16 常驻权重的共享解码路径

[四路交叉回放](../replays/evidence/agent-mix/bf16-matrix/alternate/streamed-rows/README.md)在 RTX 5060 Ti 上比较两版 CUDA 插件。GQA 和 MHA 共用按块编码和流式读取。Qwen3 与 SmolLM2 的解码吞吐分别增加 3.47% 和 1.60%，预填充吞吐分别下降 2.29% 和 0.61%。两版输出逐 token 一致，采样显存峰值持平。

Qwen3-0.6B 在 2884 MiB 预算下自动选择常驻布局，对 SGLang 的两轮预填充提升 97.46% 和 64.87%，解码提升 17.01% 和 19.19%。双方均答对相同的 17/32 题，每轮有一条序列在 EOS 前存在差异。该复测沿用已知题集，未使用离线校准包。SmolLM2 的内部对照使用 8192 MiB 预算，不能替代下方双基线验收。

## BF16 四路双基线复测

[统一主机与 CUDA 插件的对照](../replays/evidence/agent-mix/bf16-matrix/alternate/paired-release/README.md)使用种子 20261218，按记录的客户端时钟核对两种测量顺序。Qwen3-0.6B 对 vLLM 通过两轮门槛，对 SGLang 的解码提升为 13.62% 和 14.22%。SmolLM2 对 SGLang 一轮预填充仅提升 8.88%，对 vLLM 两轮均少答对 copy/6。相同模型在两档预算和两种顺序下的 MuxRT 输出一致。双基线目标仍未通过。

## 首步合批的候选与显存预算

实例合批器按剩余宽度保留最早的一组候选票号。整机调度器在各物理内存域上合并工作区与会话需求，选定宽度后才取得最终工作区账本。[固定核心回放](../replays/evidence/opening-admission/README.md)中，12 组首步合批决策的中位耗时降低 17.7%–29.7%。续批的 16 组中有一组增加 2 纳秒。两个 BF16 检查点的 32 组四路输出摘要与采样显存峰值均保持一致。该计时只覆盖合批决策，不代表 GPU 吞吐提升。

## BF16 短序列投影的线程束选择

[两种启动顺序的实测](../replays/evidence/agent-mix/bf16-matrix/alternate/warp-coverage/README.md)覆盖 257–512 行中末组只占前半部分的方形与收缩投影。共享 CUDA 计划在原有候选数量内比较两种线程束分工，保留 cuBLAS 回退。21,627 次矩阵比较逐位一致。单路首个 token 的受影响长度合计耗时在 Qwen3 和 SmolLM2 上分别降低 0.87% 和 1.09%，部分长度仍有回退。本项未验证持续解码、任务准确率或对外部引擎的增益。

## 校准期间的独立输出验收

主机校准器支持在每个候选完成测速后执行带 `expected_output` 的 [checks](first-chat.md#optional-layout-calibration)。[单卡 BF16 回放](../replays/evidence/agent-mix/bf16-matrix/alternate/calibration-checks/README.md)中，四路与单路验收均未计入单路测速。前四个 token 通过全部五个候选，第五个 token 与 SGLang 不一致时中止发布，原布局记录哈希保持不变。此检查为可选项，只覆盖提供的输入与预期输出，未解决模型准确率差异。

## 总耗时容差与跨阶段输出检查

[默认插件的四路 BF16 回放](../replays/evidence/agent-mix/bf16-matrix/alternate/completion-slack/README.md)使用显式校准，在满足延迟优先级的候选中按 `completion_slack_pct` 选择首个输出更快的布局。Qwen3-0.6B 在两组请求的两种启动顺序下均通过 SGLang 点估计门槛。SmolLM2 的首组预填充未达标，补充实验中两轮均仅答对 19/32，参考引擎为 20/32。旧版和两种存储布局均复现了 add/1 的差异。相同前四个 token 下，调整预填充与解码的分界会改变第五个 token。准确率问题尚未解决。

## CUDA BF16 还原分块与四路回放

[受限工作区及 SGLang 对照](../replays/evidence/agent-mix/bf16-matrix/alternate/wave-panels/README.md)在 RTX 5060 Ti 上验证按 SM 数对齐的较小分块。16384 × 2048 矩阵在 263 和 320 行时分别可用 12 和 9 MiB 工作区，首次验证仍需完整矩阵空间。启用及关闭 CUTLASS 的投影、内存池和重启测试通过。手动配置 1352 MiB 预填充缓存后，SmolLM2 两种顺序均通过四路 SGLang 点估计门槛。旧版相同配置也通过，新候选在实际请求上未胜出。默认描述文件重新校准选中 1056 MiB，单独记录，未据此判定默认策略达标。

## BF16 直接投影的尾块选择

[双模型服务回放](../replays/evidence/agent-mix/bf16-matrix/alternate/direct-tiles/README.md)在共享 CUDA 后端按输出通道、归约宽度和剩余行数选择候选。矩阵测试的 21,627 次比较与 cuBLAS 逐位一致。对照旧版 MuxRT，六个受影响长度的单请求首 token 总耗时在 Qwen3-0.6B 和 SmolLM2-1.7B-Instruct 上分别下降 2.61% 和 1.54%。两者均为常驻权重，仅覆盖预填充，未验证四路解码或外部引擎门槛。

## 可选的分阶段布局评分

[四路 BF16 实测](../replays/evidence/agent-mix/bf16-matrix/alternate/phase-balance/README.md)启用 `balance_phases`，保留超时优先级和原始计时。两个模型的输入吞吐均过线。Qwen3 解码提升 15.43% 和 13.78%，SmolLM2 解码下降 4.98% 和 4.51%，均未通过双顺序验收。默认仍按完成时间排序。

## 默认插件的跨配置校准

[自动选择与独立请求回放](../replays/evidence/agent-mix/bf16-matrix/alternate/automatic-views/README.md)使用默认描述文件和显式 `muxrt tune`。总显存预算取上轮参考引擎峰值。四路 Qwen3-0.6B 在两种启动顺序下均通过 SGLang 点估计门槛。一次重新校准将选中额度从 588 MiB 改为 840 MiB。SmolLM2-1.7B-Instruct 选中 1056 MiB，解码提升 17.06% 和 17.41%，输入提升 2.98% 和 6.42%，两轮未达标。两种模型答对的题目集合分别与参考引擎一致。未经校准时不会自动启用这类候选。

## 跨投影缓存额度与四路 BF16 对照

[扩展额度的双顺序 SGLang 对照](../replays/evidence/agent-mix/bf16-matrix/alternate/expanded-views/README.md)在 RTX 5060 Ti 上使用单份压缩存储并无损还原 BF16，显式设置缓存上限。Qwen3-0.6B 两轮输入吞吐分别提升 85.73% 和 102.80%，解码提升 16.76% 和 19.86%，峰值更低，答对题目集合一致。SmolLM2-1.7B-Instruct 解码提升 17.08% 和 17.41%，峰值低 34 MiB，首轮输入提升 8.87% 仍未达标。两轮均有一道题在 EOS 前出现序列差异，答对题目集合一致。此结果仅适用于显式配置下的四路负载。两套权重均通过重启、计时文件损坏和显存降额回放。

## CUDA 图内固定传输

[同一二进制的交替回放](../replays/evidence/graph-transfer/README.md)覆盖两组 BF16 文本权重和 Whisper-tiny。独立传输测试中位耗时减少 308 至 513 ns，双向传输的第 95 百分位耗时增加。各配置的输出一致，两组文本模型的采样峰值未变。SmolLM2 解码和双路语音的收益随运行顺序改变，继续默认关闭。设备测试覆盖锁页内存不足、结果地址变化及绑定错误。

## 连续批次的调度开销

[组批回放](../replays/evidence/resume-admission/README.md)覆盖 2、4、16、64 路续算、两种工作量分布和有无时间片。无时间约束的四路混合组批中位耗时从 1005.5 ns 降至 610 ns。工作区不足时只计入实际获批的行。使用两组 BF16 权重和四份冻结计划回放，64 批输出摘要及采样显存峰值与原记录一致。此项不计入端到端吞吐验收。

## BF16 矩阵乘计时恢复

在 RTX 5060 Ti 上运行[直接投影测试](../replays/benchmarks/native_stock/bf16_short.cu)。重启后以相反顺序访问两个矩阵，逐位核对结果。修改声明顺序或 cuBLAS 工作区策略时不复用旧表。9 种矩阵、每种 481 个行数和 3 组种子共 12,987 个乘积均与 cuBLAS 逐位相同，保护行完整。[分块投影测试](../replays/benchmarks/native_stock/bf16_pool.cu)在开启和关闭 CUTLASS 时均验证 128 和 1024 行的计时恢复。空间不足时首次校验拒绝执行，完成全量校验后可用较小工作区。更换打包宽度时拒绝复用。[选核器测试](../src/plugins/devices/cuda/native/tests/kernel_dispatch.cu)检查直接采用主实现时仍按轮累计，64 轮后重新进入比较。

使用下文的 BF16 SwiGLU 三模型服务负载、同一 release 宿主、启用 CUTLASS 和 FlashInfer 的插件，指定空的 `MUXRT_CACHE`。每个模型分别启动两个新服务进程。三个模型的首轮 `kernel_timings_restored.direct` 和 `swiglu` 均为假，重启后均为真。冷启动和重启各 576 个 token 均与 `16fd41ea` 的输出一致。CUPTI 记录的 `compare_projection` 发射次数在 Qwen3-0.6B、SmolLM2-1.7B-Instruct、Qwen3-4B 上分别从 8、8、8 变为 3、3、7。计数含其他投影检查，不能直接换算为吞吐提升。

## CUDA 算子计时跨实例复用

[计时缓存](model-packages.md#reusing-cuda-kernel-timings-after-worker-restart)在实例加载和退出时读写。[调度测试](../src/plugins/devices/cuda/native/tests/kernel_dispatch.cu)覆盖完整表恢复、部分采样隔离、刷新年龄、候选禁用、额度缩小、身份变化、非有限值、校验失败及截断文件。以 `python -m tests.plugins.native_paged_attention` 运行。

在 RTX 5060 Ti 上用启用 FlashInfer 和 CUTLASS 的插件，复用下文 SmolLM2-1.7B-Instruct BF16 服务负载。设置空的独立 `MUXRT_CACHE`，连续启动两个新服务进程，使用 [CUPTI](../replays/benchmarks/native_stock/kernel_trace.cpp) 记录实际发射。第一次加载回执为未恢复，记录 3 次 FlashInfer 激活试跑。第二次恢复成功，记录 0 次 FlashInfer 激活发射，使用已有的原生实现选择。将测试缓存从 929 字节截断到 32 字节，第三次加载拒绝恢复并在退出后重新生成 929 字节的文件。每次的 192 个生成 token 都与 `16fd41ea` 的输出一致。该检查验证重启后省去计时试跑，未验证相对其他引擎的吞吐提升。

## CUDA 实例复用设备描述

运行 `python -m tests.plugins.native_paged_attention`，检查[分页注意力](../tests/fixtures/native_pages/attention.cu)使用实例设备描述和独立探测时的分组、展开系数与最小行数一致，并验证 SwiGLU 两种构建的输出和图回放。[BF16 显存池测试](../replays/benchmarks/native_stock/bf16_pool.cu)分别启用和关闭 CUTLASS，设备描述中的 L2 与 CUDA 属性一致，128 和 1024 行在受限和完整额度下均与 cuBLAS 一致。

复用下文 BF16 SwiGLU 的三模型服务负载，两版都启用 FlashInfer 和 CUTLASS。与 `b322821b` 相比，576 个生成 token 全部一致。三个实例的 `load_report.cuda_device` 均报告 SM 12.0、36 个 SM、32 MiB L2、128 位显存总线、每 SM 100 KiB 共享内存。未在第二种 GPU 上验收，也未测量吞吐提升。

## 外部 CUDA 步进程序的设备描述

[设备构造入口](model-packages.md#cuda-device-profile-for-step-shared-objects)保持原步进 ABI 1。RTX 5060 Ti 上运行 `python -m tests.plugins.native_step_so`，旧版共享库和带设备构造入口的共享库返回相同设备描述和生成结果。测试程序用 CUDA 运行时独立核对计算能力、SM 数、线程、寄存器、缓存、总显存和显存位宽。要求比实机多一个 SM 时，加载失败且不重试普通构造入口。工作区绑定失败时仍调用销毁函数。C11 编译器不引用 CUDA 工具包即可包含新入口头文件。

## BF16 SwiGLU 可选 FlashInfer 分派

RTX 5060 Ti、CUDA 13、FlashInfer 0.7.6.post1。设置 [FlashInfer 头文件目录](model-packages.md#optional-flashinfer-bf16-swiglu)后运行 `python -m tests.plugins.native_paged_attention`。[独立算子测试](../src/plugins/devices/cuda/native/tests/bf16_swiglu.cu)分别编译原生版和双实现版，覆盖 512、3072、8192、9728 通道与 1、31、32、63、128、513 行。两版在非默认流上均通过逐位比较、输出哨兵、无效输入和单节点图回放检查。双实现版还直接验证了每种形状的 FlashInfer 输出。

固定同一个 release 宿主，分别用 `sh extensions/dense-cuda/build.sh` 构建启用和关闭 FlashInfer 的插件，两版均启用 CUTLASS。对本地未剪枝 BF16 权重使用 1024 上下文，无推测解码。服务测试使用批宽与输入长度组合 (1,63)、(1,513)、(2,256)、(4,128)，依次运行三轮。输入位置 j、行 r、轮次 k 均从 0 开始，token 取 `1000 + (31*j + 41*r + 53*k) % 937`，每次生成 8 个 token。Qwen3-0.6B、SmolLM2-1.7B-Instruct 和 Qwen3-4B 分别使用 row-cache-28、row-cache-24 和 projection-cache-36，各 192 个输出 ID 在两版间完全一致。

对 SmolLM2-1.7B-Instruct 另跑 CUPTI 服务采样。128 行只使用原生实现，首次 512 行和 2048 行分别记录到三次 FlashInfer 试跑，后续相同形状复用原生实现。启用该选项可按实际耗时选择，无需 Python 运行时。该回归没有验证任务准确率或相对其他引擎的提速。

## 续跑合批跳过超时组合

[实例合批模块](../src/platform/crates/instance-batch/src/lib.rs)提供可试算的批宽和工作量预算。[调度器](../src/platform/crates/dispatch/src/queue/batching.rs)按兼容会话的票号逐个估时，超出本轮窗口时撤回该行，保留其排队位置和时限。首步的顺序约束、常驻额度和工作区准入规则保持不变。

运行 `cargo test -p instance-batch -p dispatch`，190 项测试通过。[交互策略回归](../src/platform/crates/dispatch/tests/admission.rs)在 35 ms 时间片内注入 60 ms 的混合批样本。两种工作量布局下，队首均可跳过长行与后面的短行合批，长行下一轮领跑。两条长行在补齐上限 16 时可以合批，在求和上限 9 时分开。时间来自测试输入，不能用于推断 GPU 性能。

重编译 debug 宿主后运行 `python -m tests.scheduler.batch_work`、`python -m tests.scheduler.open_batch_work`、`python -m tests.plugins.native_step_service`。CUDA 样例在两阶段均观察到批宽 1、2、3。高优先级请求早于三条后台请求完成，恢复 8 字节状态，所有请求完成后没有剩余请求额度。

## CUDA 算子跨轮计时

[CUDA 选核器](model-packages.md)新增可选的 `finish_incremental()`。BF16 权重分块恢复使用这个入口，允许只有少数层需要恢复的实例跨轮收集计时。保留已有事件，无需额外前向计算。默认 `finish()` 仍丢弃未完成的比较。

RTX 5060 Ti 上通过 `python -m tests.plugins.native_paged_attention` 和 `python -m tests.boundaries.layers`。[选核测试](../src/plugins/devices/cuda/native/tests/kernel_dispatch.cu)每轮只发起一次调用，三个候选在第九轮完成后才发布结果，覆盖换桶、预算缩小、候选等量替换和中断。[显存池测试](../replays/benchmarks/native_stock/bf16_pool.cu)分别启用和关闭 CUTLASS，在 128 和 1024 行上用新计划每轮恢复一次矩阵，第三轮临时占用显存。12 轮结果均与 cuBLAS 逐位相同，每轮结束后的池用量均回到起点。该测试验证计时和回收行为，未测得相对其他引擎的吞吐收益。

## CUDA 分页输入合并上传

[设备后端](model-packages.md#native-autoregressive-runner)将 token、位置和页表合并为一次上传。运行 `python -m tests.plugins.native_paged_attention`，其中[回放测试](../src/plugins/devices/cuda/native/tests/paged_turn.cu)在同一张图上改变行分界、页数和位置，检查越界输入被拒绝后仍能使用原图。

RTX 5060 Ti 上用本地 Qwen3-4B BF16 检查真实执行路径。以 `ce92713b` 为基线，两版使用相同的 release 宿主、CUDA 13、CUTLASS、完整 BF16 归约、`projection-cache-36` 布局和 1024 上下文，无剪枝、投机或量化。使用 streamed 按旧、新、新、旧分别启动服务。每轮各形状预热一次，再测五次，每个请求生成 24 个 token。输入位置 j、行 r、轮次 k 取 `1000 + (31*j + 41*r + 53*k) % 937`，j 和 r 从 0 开始，k 从 1 到 5。每版计 80 个请求，四轮对应的输出 token 全部一致。

| 批宽 × 输入长度 | 原首 token ms | 新首 token ms | 原解码间隔 ms | 新解码间隔 ms |
|---|---:|---:|---:|---:|
| 1 × 64 | 22.839 | 22.595 | 17.443 | 17.432 |
| 2 × 128 | 44.125 | 44.081 | 16.462 | 16.473 |
| 4 × 64 | 44.446 | 44.369 | 16.866 | 16.821 |
| 1 × 512 | 81.037 | 81.096 | 17.506 | 17.539 |

表中为客户端请求中位数，每次解码间隔取首尾 token 时间差除以 23。独立测量 CPU 打包、上传和一次流同步，交替测量两版各 11 组，每组 500 次。总输入为 1、4、128、512 个 token 时，原路径每步中位数为 11.306、11.460、12.251、14.592 微秒，新路径为 4.101、4.267、4.343、4.778 微秒。端到端结果随形状波动，未证明整体加速，也未与外部推理引擎比较。

## 最后一步与状态换出成本比较

运行 `cargo test --locked -p dispatch`。[调度回归](../src/platform/crates/dispatch/tests/admission/slot_cost.rs)向实际调度器输入受控耗时。保存 20 ms、恢复 15 ms 时，后台仅剩 1 ms 的最后一步可先完成。最后一步为 24 ms 时，高优先级前台先运行。另覆盖有空槽、剩余多步、状态大小改变、截止时间、等待成本及轮询策略。已核对实例的 `last_slot_finish` 回执。见[调度条件](model-packages.md#finishing-a-resident-step-before-eviction)。

RTX 5060 Ti 上的 `python -m tests.plugins.native_step_batch_so` 和 `python -m tests.plugins.native_step_service` 验证原生 worker 的剩余步数、物理槽位与传输回执。三个长后台任务运行时，前台先完成，后台继续生成且输出正确。短任务先完成的排序分支由受控调度回归验证，尚未测量真实模型前台延迟改善。

## 按实际状态长度选择换出槽位

在 RTX 5060 Ti 上运行 `python -m tests.plugins.native_step_snapshots`。[可变大小测试制品](../tests/fixtures/step_program/snapshot.cu)使用三个 16 MiB 设备槽位和真实 CUDA 复制。两个较早使用的槽位各占 16 MiB，最近使用的槽位分别占 1、4 或 16 MiB。前两组优先换出较小的状态，等长时换出最久未使用的状态。每种大小测五次，记录一次运行的中位数。

| 实际状态 | 保存 | 恢复 |
|---|---:|---:|
| 1 MiB | 0.133 ms | 0.097 ms |
| 4 MiB | 0.543 ms | 0.478 ms |
| 16 MiB | 2.141 ms | 2.033 ms |

回归在计时外逐字节校验恢复内容，并验证同一行同时触发换出与恢复、解码后从 1 MiB 增长到 2 MiB、无效长度拒绝和最大主机预算校验。耗时含主机分配与释放，见[计时边界](model-packages.md#reclaiming-step-slots-between-turns)。数据来自合成状态，尚未衡量实际模型的 KV 缓存迁移成本或端到端性能。

## 原生步进执行器的槽位换出和恢复

共享服务回归在 RTX 5060 Ti 上使用交互调度策略，给 4 个会话提供 3 个物理槽位，每个会话预留 1 MiB 主机预算。确认 3 个后台请求都已输出多行 logits 后提交优先级 16 的前台请求。连续四轮均观察到前台先完成，后台各生成 128 个与独立参考一致的 token，并从执行轨迹核对恢复字节数和最终资源归还。测试程序每个状态仅 8 字节，未测量大 KV 缓存换出代价。

worker 回归还覆盖 5 个会话共享 3 个槽位、恢复行重排、取消已换出会话、保存与恢复失败、预算不足时拒绝加载。见[状态传输接口](model-packages.md#reclaiming-step-slots-between-turns)。

## 原生步进制品分块预填充

共享服务测试设置每行每步最多 4 个输入 token，提示长度 1 到 23，制品最大单次桶宽 16。RTX 5060 Ti 实测 12 个请求都匹配参考输出。按请求检查各块工作量、中间块不生成 token、最后一块开始采样。一次运行记录到 24 个预填充与解码混合的调度轮次，轮次数随客户端到达顺序变化。

批量接口回归还覆盖分块配置大于最大桶、上下文恰好容纳请求和超限拒绝、首块后取消、槽位复用与 logits 导出。单序列回归分块前后生成结果及 logits 一致。分块让调度器在块之间选择其他请求。未启用状态换出时，当前请求仍占用原槽位。

## 共享服务调度 CUDA 步进制品

在 RTX 5060 Ti 上运行 `python -m tests.plugins.native_step_service`。共享服务回归将 worker、动态库、程序清单和权重作为原生包安装。12 个客户端同时向同一实例的 3 个槽位提交不同长度的请求，交替使用贪心和带种子的采样。逐条比对独立参考结果和调度轨迹，核对步数、批宽、实例装载回执及请求资源归还。连续四次运行均观察到预填充和解码合批，最大批宽均为 3。该测试使用小型 CUDA 程序，不代表实际模型的吞吐增益。

## CUDA 步进制品多序列合批

在 RTX 5060 Ti 上运行 `python -m tests.plugins.native_step_batch_so` 和 `python -m tests.plugins.native_step_so`，需 CUDA 13 和包含 nlohmann/json.hpp 的目录。三槽位测试通过原生 worker 协议提交请求，一次 CUDA 启动处理所选行。检查混合预填充与解码、重排行、独立采样、logits 输出、重复请求拒绝、超额准入、取消、局部与整批错误，以及未参与请求的继续执行和槽位复用。旧制品仍为单槽位。见[接口说明](model-packages.md#multi-sequence-step-shared-objects)。本项验证 worker 合批能力，未测量共享调度器的端到端吞吐。

## 外部 CUDA 步进制品借用实例工作区

在 RTX 5060 Ti 上运行 `python -m tests.plugins.native_step_so --cuda "$MUXRT_CUBLAS_ROOT" --json-include "$MUXRT_JSON_INCLUDE"`。同一原生 worker 分别装载 ABI 1 旧制品和[启用可选工作区的测试制品](model-packages.md#cuda-workspace-for-step-shared-objects)。两次运行均执行一次预填充和三次解码，生成 token 一致。新制品在两条流上嵌套借用独立缓冲区，验证分配失败降级、回调异常归还、捕获期间拒绝借用，以及常驻地址上的 CUDA Graph 一次捕获和重复执行。拒绝绑定时验证加载报错与销毁回调。该工作区测试制品只支持单序列，测试不覆盖多请求并发吞吐。

## CUDA 固定池临时工作区

在 RTX 5060 Ti 上运行 `python -m tests.plugins.native_cuda_workspace`，需提供 nlohmann/json.hpp 的包含路径。[测试](../src/plugins/devices/cuda/native/tests/workspace.cu)通过持有池内分配让 64 MiB 请求失败，验证分派器改用 4 MiB，释放后恢复原选择。另覆盖零工作区、候选耗尽、异常归还、禁止捕获临时指针及池内用量恢复。算子延时为人工设置，该测试只验证引擎行为。

[BF16 工作区回归](model-packages.md#native-cuda-kernel-dispatch)在同一张卡上分别使用 cuBLAS 和启用 CUTLASS 的构建。权重矩阵为 16384 × 2048，输入行数为 128 和 1024。池内其他分配只留下 32 MiB，首次校验所需的 64 MiB 分配被拒绝。释放压力完成校验后，再次加压连续执行六次，随后释放压力执行九次。各次结果与完整 cuBLAS 逐位一致，临时用量归零。该接口由设备算子显式调用，现有服务常驻缓冲区仍保留。

## CUDA 算子按当前工作区和形状分派

[原生设备接口](model-packages.md#native-cuda-kernel-dispatch)在每次调用时过滤候选。RTX 5060 Ti 上的[分派回归](../src/plugins/devices/cuda/native/tests/kernel_dispatch.cu)使用真实事件与人为延迟验证候选排序、工作区收缩、形状隔离、未完成的计时以及 CUDA Graph 捕获和回放。可用 `python -m tests.plugins.native_paged_attention` 运行。

[BF16 投影回归](../replays/benchmarks/native_stock/bf16_panel.cu)在默认与可选 CUTLASS 构建中对比完整 cuBLAS 输出，覆盖 6144 × 2048、16384 × 2048 和 2048 × 8192 矩阵、2–512 行和符合条件的长输入。已验证的形状在 128 行及符合条件的 1024 行用单个面板大小的工作区复测。工作区再少一字节时拒绝执行。结果逐位匹配，边界哨兵完整。参见[构建命令](../extensions/dense-cuda/README.md#prefill-with-restored-row-panels)。该测试未改变服务的显存配额或测量端到端加速。

## 按设备特征绑定阶段算子

目标声明可在 `stage_composition` 的槽位中提供按优先级排列的 `variants`。原生解析器和 Python 目录工具分别对每个队列选择实现，解析结果保留选中实现的硬件要求。测试覆盖多标签优先级、默认实现、缺失必需槽位、契约不符、未选分支声明错误和队列间隔离。

RTX 5060 Ti 上的原生分页回放使用 `cuda` 标签选择已有注意力实现。SDK 和调度执行的 12 个请求均匹配参考输出，共享服务的装载回执确认绑定结果。不同实现的分派使用模拟设备标签验证。本次未比较不同 CUDA 算子的性能。

```sh
cargo test --locked -p muxrt-host -p contracts -p plugin-core -p device-api -p muxrt-device-cuda
cargo build --locked -p muxrt --bin muxrt --example stream_input
export MUXRT_PROFILE=debug
python -m tests.plugins.local_stage_placement
python -m tests.plugins.native_cuda_generation
```

## 首步长度与执行计划选路

[首步估时](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/model-packages.md#首步估时与计划选择)沿用每个计划最多 256 条记录的耗时表。下方同一组测试覆盖首步估时和合批。Rust 调度测试验证未测长度回退、补齐长度与紧凑混合批次的时间准入。外部样例包在两个 CPU 实例上分别预热长度 2 和 4，再提交未指定计划的长度 3 和 5。三轮服务回放均选中对应的快速计划，输出长度正确，追踪估时匹配该计划同组的实测耗时。样例使用人为延迟制造成本差，仅验证服务选路。

## 动态形状下的首步合批

[首步工作量](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/model-packages.md#首步工作量)由模型包指定输入数组与计量方式。实例组批器和宿主校准共用同一个前缀计算函数。验证覆盖原生目标绑定、单次前向与步进式首批、扩批限制、非法规则及校准过滤。外部样例包以相同输入通过 CLI 验证两种布局的实际派发顺序。该回放验证接口与调度行为，不涉及 GPU 吞吐。

```sh
cargo test --locked -p contracts -p instance-batch -p dispatch -p muxrt-host
cargo build --locked -p muxrt --bin muxrt
MUXRT_PROFILE=debug python -m tests.scheduler.open_batch_work
```

## 动态形状下的续跑合批

模型插件在进度回执中选择[按总量或补齐长度计费](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/model-packages.md#下一步工作量)。实例组批器持有本轮上限，调度器按布局隔离耗时样本，资源准入仍由原有账本负责。测试覆盖不同布局的隔离、极端行长、收紧上限、跳过过长行后继续选批和缩小批宽。该验证覆盖调度行为，尚未测量 GPU 吞吐增益。

```sh
cargo test --locked -p instance-batch -p dispatch
cargo build --locked -p muxrt --bin muxrt
MUXRT_PROFILE=debug python -m tests.scheduler.batch_work
python -m tests.boundaries.layers
```

## Single-output BF16 activity on Qwen3-4B

[Single-output bursts](../replays/evidence/agent-mix/bf16-matrix/first-only/README.md) exclude early decode from the input measurement. Two measured bursts per shape showed 4.01–13.44% higher service input throughput than vLLM. The measurements do not qualify sustained performance, decode or accuracy.

## Long BF16 panels with default opening latency policy

[Paired service runs](../replays/evidence/agent-mix/bf16-matrix/long-panels/README.md) improved internal input throughput by 1.72–1.90% and reduced mean first-token latency at the same sampled peak. Both orders still missed vLLM input throughput despite faster decode.
## Wider BF16 openings under a fixed planning budget

[Matched 4864 MiB runs](../replays/evidence/agent-mix/bf16-matrix/shared-openings/README.md) reproduced all 8192 control IDs. The larger opening increased throughput and mean first-token latency, so the default remains unchanged. Input throughput still missed vLLM in both orders.

## Three BF16 projection paths under one device budget

[Paired internal and vLLM controls](../replays/evidence/agent-mix/bf16-matrix/panel-tuning/README.md) on RTX 5060 Ti show higher short-burst input and decode rates in both orders on SmolLM2 and Qwen3. Both external SmolLM2 input intervals include zero, and mean streamed first-token latency remains higher. These are workload-specific measurements.
The [mixed-length replay](../replays/evidence/agent-mix/bf16-matrix/panel-tuning/README.md#mixed-lengths-on-smollm2) missed input throughput in both orders. Both vLLM runs also exceeded the comparison budget. The new worker retained every previous answer.

## Optional BF16 attention weights for prefill

[Four-session BF16 results](../replays/evidence/agent-mix/bf16-matrix/prefill-views/README.md) on RTX 5060 Ti show higher input throughput in both internal orders on both models. Against vLLM, Qwen3-0.6B passed both phases on these tasks. SmolLM2-1.7B-Instruct still missed the input target.

## BF16 storage and projection costs

[Matched controls and CUDA traces](../replays/evidence/agent-mix/bf16-matrix/storage-activity/README.md) localize the four-session tradeoff to input weight restoration and uncached decode projections. Neither layout wins both phases at 4600 MiB.

## L2-sized restoration panels

The [SmolLM2 comparison](../replays/evidence/agent-mix/bf16-matrix/panel-restore/README.md) shows a 9.1–9.6% internal input throughput gain at the same sampled memory peak. Against vLLM the input phase still fails in both orders, despite higher decode throughput.


## Cross-profile calibration on SM120

With the [profile comparison](first-chat.md#optional-layout-calibration)
enabled, the RTX 5060 Ti ran four concurrent 32-token prompts with
32 greedy outputs per request. Both profiles fit separately at the
uncached resident peak (2115 MiB for Qwen3-0.6B and 4642 MiB for
SmolLM2-1.7B-Instruct). Total-time ranking chose single-copy on both
models. Recalibrating with strict phase checks retained resident on
both. The two selected plans delivered identical generated sequences
per model. Strict run phase medians below are service intervals in ms.

| Model | Resident first / remaining | Single-copy first / remaining |
|---|---:|---:|
| Qwen3-0.6B | 5.32 / 124.10 | 7.12 / 110.04 |
| SmolLM2-1.7B-Instruct | 11.62 / 287.69 | 23.80 / 239.23 |

The native tuning test also checks
the winner when optional row caches fit. This comparison is internal
to MuxRT and does not establish a speedup over an external engine.

## SM120 BF16 decode across storage profiles

The four-session regression
sets the device budget to each base peak in turn. On RTX 5060 Ti with
the CUTLASS worker it submitted four prompts at 32 and 128 tokens and
requested 16 greedy outputs each. Against the single-copy profile,
the original uncached dispatch differed on 3/8 continuations for
Qwen3-0.6B and 3/8 for SmolLM2-1.7B-Instruct. With the cached row
reduction order applied to uncached layers, all 8 matched on each model.
The original Qwen3 worker failed the new regression.

A separate calibration with the same prompts and a 30000 us first-output
target measured expanded four-way openings. Each cell gives independent
phase medians in ms over five timed passes after warmup. The first number
runs through the last first output and the second covers the remaining
stream. Each profile was pinned in a separate deployment. These runs preceded cross-profile calibration.

| Model | Input per request | Original uncached | Updated uncached | Single-copy |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 32 | 5.36 / 56.43 | 5.19 / 59.32 | 7.26 / 53.24 |
| Qwen3-0.6B | 128 | 13.18 / 59.48 | 12.91 / 58.31 | 14.97 / 51.38 |
| SmolLM2-1.7B-Instruct | 32 | 12.03 / 136.59 | 12.16 / 141.58 | 23.80 / 114.24 |
| SmolLM2-1.7B-Instruct | 128 | 38.97 / 139.13 | 39.23 / 144.34 | 51.55 / 117.62 |

These are diagnostic runs. The earlier uncached outputs differ and
the slower uncached SmolLM2 decode remains a cost of matching reductions.
Neither storage profile wins both phases in this sample.

## Single-copy BF16 projections (experimental)

The [four-slot client comparison](../replays/evidence/agent-mix/bf16-matrix/single-copy/README.md) passes on Qwen3-0.6B and fails on SmolLM2-1.7B-Instruct. SmolLM2 loses 28–30% input throughput despite a decode gain. Default selection uses [capacity fallback](../extensions/dense-cuda/README.md#single-copy-bf16-projection-storage) on SM 12.0.

With two sessions and context 1024 on RTX 5060 Ti, the same imported package
ran at each of these device limits (MiB, including 16 MiB work). One MiB
below the single-copy minimum, resolution rejected both models individually.

| Model | Single-copy minimum | Resident minimum | Full cache |
|---|---:|---:|---:|
| Qwen3-0.6B | 1693 | 1883 | 2519 |
| SmolLM2-1.7B-Instruct | 3569 | 4241 | 6569 |

The joint budget test also runs
Qwen3-4B with Qwen3-0.6B in both declaration orders. At 10277 MiB the
smaller model uses single-copy and both serve paired requests. These
limits are planner charges. They differ from sampled GPU usage.

## Lossless compact BF16 vocabulary

The [compact table](../extensions/dense-cuda/README.md#optional-compact-bf16-vocabulary)
is opt-in. On RTX 5060 Ti, each pair ran the same CUTLASS-enabled
worker with the original descriptor first and compact vocabulary second.
We used the [32-task isolated schedule](../replays/evidence/agent-mix/bf16-matrix/isolated/README.md)
with four slots and seed 93624173. The small models used a 10000 MiB
limit and Qwen3-4B used 15000 MiB. The projection cache selection
was unchanged within each pair. Values below are original / compact.
Peaks use 20 ms process-group sampling. Rates are client tokens/s.

| Model | Peak MiB | Isolated input | Stream decode |
|---|---:|---:|---:|
| Qwen3-0.6B | 2542 / 2478 | 26939 / 25602 | 1135.5 / 1142.3 |
| SmolLM2-1.7B-Instruct | 6766 / 6734 | 9325 / 9328 | 517.8 / 521.3 |
| Qwen3-4B | 13966 / 13774 | 5213 / 5201 | 237.6 / 238.6 |

All 6144 streamed output IDs matched. The CUDA readout test checked
embedding and logits at widths one through four. Tests also covered
inspection, stale plan rejection and grouped resume. The Omni worker
compiled. This one-order memory check shows a lower Qwen3-0.6B input
rate and does not establish a decode gain. It excludes startup cost.
The additional projection layouts still keep their original matrices.

## Partial BF16 row caches on SM120

The [row-cache policy](../extensions/dense-cuda/README.md#partial-bf16-row-caches)
keeps full caches as regular upgrades and adds intermediate depths
starting at half of the layers. No host model dispatch was added.
The two-worker regression
passed at 11679 and 11678 MiB, including reversed declaration order.
The smaller model kept its regular full cache while the larger one
dropped one gate layer. Inspection also checked each new Qwen3-0.6B
offer against its pinned memory requirement. The CUDA projection
test covered 52 raw and cached decode cases, including single rows.

For four slots on an RTX 5060 Ti we used the
[isolated sequence schedule](../replays/evidence/agent-mix/bf16-matrix/isolated/README.md)
with the same seed, checkpoint, profile and optional CUTLASS build.
Each half-depth run was repeated once. Rates use the common decode
window. Each of the six runs reproduced all 2048 corresponding output
IDs from the archived full-cache worker.

| Model | Limit MiB | Cached layers | Sampled peak MiB | Decode tok/s |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 2433 | 14/28 | 2254 | 1046.5, 1082.3 |
| Qwen3-0.6B | 2750 | 27/28 | 2542 | 1122.4 |
| SmolLM2-1.7B | 5806 | 12/24 | 5614 | 463.6, 462.1 |
| SmolLM2-1.7B | 6969 | 23/24 | 6670 | 507.7 |

One MiB below each half-depth limit resolved to the base plan.
One MiB above each upper limit resolved to the full cache. The
Qwen3-0.6B 27-layer sampled peak equaled the earlier full-cache peak.
The half-depth runs saved 288 and 1152 MiB respectively versus full
caches, with lower throughput. They still used more memory than vLLM.
These internal measurements do not establish a win at equal peak memory
or prove that half is the optimal minimum depth.

## Isolated first-output and memory sensitivity

On [four-way BF16 sequence tasks](../replays/evidence/agent-mix/bf16-matrix/isolated/README.md)
the cached worker retained every vLLM success in both orders. SmolLM2
input throughput intervals include zero gain. The additional resident
memory is material to the result.

As an internal sensitivity check, setting the native planning limit to
the vLLM sampled peak rejected both imports at resolution. The base
plans required 2115 and 4642 MiB respectively. At those minimum grants
they ran without the optional row caches. The same task order and
worker were used for the base runs. The exploratory variants below
only changed uncached SM120 multi-row decode projections. Rates are
subsequent tokens/s. The comparison uses the earlier vLLM runs as
context only.

| Model | Base peak MiB | Base | Strided 128 threads | 32 threads for 16 lanes | vLLM |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1934 | 1013, 1019 | 1004, 1013 | 1012 | 1050, 1049 |
| SmolLM2-1.7B | 4462 | 434, 439 | 419, 421 | 406 | 437, 438 |

The base Qwen3 run differed from the cached worker on 14 of 32
continuations, all after EOS. SmolLM2 matched throughout. Reusing
the strided reduction from the raw multi-input kernel reproduced all
2048 cached IDs per model but slowed decode. Both experimental dispatch
changes were discarded at the time. The later four-session regression
above motivated using the 128-thread reduction for consistency. The [CUDA regression](../extensions/dense-cuda/tests/projection.cu)
checks the raw and cached reductions against CPU emulation at widths
2 through 4, including both fixed and adaptive 2048-channel encodings.
This does not guarantee that the production cuBLAS fallback uses that
same reduction order. Exact-output calibration can still reject a
layout on post-EOS differences.

## BF16 timing reuse across nearby lengths

On the RTX 5060 Ti we ran the 48-length experiment below with the
26e2b1bb worker (A) and the [eight-row timing groups](../extensions/dense-cuda/README.md#optional-bf16-projection-tuning)
(B). Each worker imported four sessions, then served one request at a
time. Warmup used 96 copies of ID 10. Input ID at zero-based position j
on zero-based pass r was `(19*j + 37*r) % 3000 + 11`. Each entry is the
mean client time in ms to receive one output, including scheduling.
The measured lengths occupy 12 timing groups per matrix instead of 48.
Numerical eligibility for the alternative remains per length.

| Model | Run | First | Second | Third | Fourth |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | A | 4.897 | 4.883 | 4.483 | 4.378 |
| | B | 4.645 | 4.413 | 4.632 | 4.241 |
| | B | 4.675 | 4.717 | 4.349 | 4.344 |
| | A | 4.536 | 4.712 | 4.356 | 4.657 |
| SmolLM2-1.7B-Instruct | A | 11.682 | 11.098 | 10.688 | 10.685 |
| | B | 11.538 | 10.744 | 10.840 | 10.594 |
| | B | 11.566 | 10.728 | 10.552 | 10.565 |
| | A | 11.303 | 11.386 | 10.798 | 10.522 |

Each model reproduced all 192 output IDs in all runs. The second pass
normally includes timing. Its two-run mean fell by 4.85% on Qwen3 and
4.50% on SmolLM2. Qwen3 had one nearly tied reverse pair and a slower
third-pass mean. SmolLM2's first-pass mean also rose. This is a small
internal calibration comparison with no external engine or task labels.

A separate output check also covered Qwen3-4B. With the same input
formula and four consecutive eight-token generations per length at
32, 33, 40, 41, 48, 121, 128, 129, 136, 249 and 256, A and B agreed
on 352 generated IDs per model across all three models. The CUDA
projection and nondefault stream tests passed, including the 6,075
bitwise checks and the new timing group boundary checks.

## Shape-based CUDA BF16 projection selection

On one RTX 5060 Ti the optional CUTLASS build and the build without
CUTLASS both compiled. The [CUDA test](../replays/benchmarks/native_stock/bf16_short.cu)
checked shape isolation, discarded probes, bounded workspace and timing
after a completed probe. All 6,075 synthetic products matched cuBLAS
bitwise with intact guard rows. With CUTLASS, the new and f38ca25f workers
matched 224 generated IDs per model on Qwen3-0.6B, SmolLM2-1.7B-Instruct
and Qwen3-4B. Each used four eight-token generations per length at 31,
32, 65, 128, 129, 256 and 257 input tokens. Qwen3-4B also passed
native_grouped, including resume.

An exploratory old/new/new/old service run used four warmups at 96
tokens followed by four passes over the same 48 lengths (Python
`random.Random(110).sample(range(32,129),48)`, including 96), one
output each. Mean first-pass client times in process order were
5.121/4.738/4.818/4.970 ms on Qwen3-0.6B and
11.511/11.438/11.235/11.389 ms on SmolLM2-1.7B. The timing search now
starts on reuse. SmolLM2 second passes took 10.672/11.187/11.566/10.674
ms. All generated IDs agreed within each model. These observations
show a cost on reuse and do not establish a sustained speedup, task
accuracy, or a comparison against another engine.

## BF16 post-attention policy and external reference checks

On [896 additional questions](../replays/evidence/agent-mix/bf16-matrix/next-subjects/README.md),
grouped reduction scored 408 versus 405 for vLLM but missed one vLLM
success. Striped reduction reproduced every vLLM first token and lost
four grouped successes. The default remains grouped. The native package
records the chosen policy. A calibration job can require an exact output
independently of run-to-run repeatability.
## Intermediate BF16 cache tiers

With the [same 10,000 MiB deployment limit](../replays/evidence/agent-mix/bf16-matrix/varied/intermediate/README.md)
the host selected 15 gate layers instead of the base. Subsequent throughput
rose from 127.60 to 132.24–132.26 tokens/s on Qwen3-4B at the cost of
1,088 MiB more sampled memory. Both runs matched 4,096 previous IDs.
A separate shared deployment kept the smaller model's row cache when
one MiB less capacity reduced the larger model's gate cache by one layer.
## Full BF16 decode across resident layouts

The [Qwen3-4B layout regression](../replays/evidence/agent-mix/bf16-matrix/varied/layouts/README.md)
previously failed calibration when output IDs changed. The updated
SM120 worker passed all four layout checks and produced identical
4096-token streams across two memory budgets. Base decode throughput
did not improve. The CUDA projection test also checks two, three and
four simultaneous inputs against the CPU reduction order.
## BF16 service comparison with a memory ceiling

Under a [10,000 MiB acceptance limit](../replays/evidence/agent-mix/bf16-matrix/varied/budget/README.md),
the Qwen3-4B base layout sampled at 8,688 MiB versus vLLM at 8,870–8,966 MiB.
Input throughput through the last first token rose 6.16–9.38% and subsequent
throughput rose 1.19–1.46%. Both orders matched all 64 pre-EOS answers
and scored 60/64. These service measurements include scheduling and overlap.
## Optional phase checks during layout calibration

The native calibration test exercises
legacy batches and a pair of marked batches with one 33-token prompt
and two 129-token prompts, each requesting 12 outputs. The release CLI
on an RTX 5060 Ti with Qwen3-4B BF16 produced the following median-pass
service intervals in microseconds. Each layout reproduced the base outputs.

| Resident layout | Solo first | Solo remaining | Pair first | Pair remaining | Total |
|---|---:|---:|---:|---:|---:|
| Base | 22000 | 221370 | 53276 | 227045 | 523691 |
| gate-cache-18 | 22226 | 212472 | 52772 | 216191 | 503661 |
| gate-cache-36 | 22089 | 203014 | 53459 | 206461 | 485023 |
| projection-cache-36 | 21988 | 191586 | 53377 | 181712 | 448663 |

With [require_phase_gains](first-chat.md#optional-layout-calibration) on
both batches the resolver retained the base. The lowest total missed the
pair first-output check by 101 microseconds. This verifies the strict
decision on one sample. Differences this small may reflect timing noise.
The test also passed on Qwen3-0.6B. This comparison concerns MuxRT layout
selection only and gives no accuracy or speed result against vLLM.

## Adaptive BF16 projections through 256 rows

The [four-way 184-row comparison](../replays/evidence/agent-mix/bf16-kernels/short/adaptive/expanded/README.md)
retained all 27 vLLM successes on 32 short answers in both orders
and exceeded vLLM in both throughput windows. Adaptive input throughput
rose 1.07–1.27% over standard MuxRT. Smaller models benefited at some
repeated lengths, with measurable first-use costs. This build is optional.

## Optional adaptive BF16 down projection

The [short-prompt replay](../replays/evidence/agent-mix/bf16-kernels/short/adaptive/README.md)
showed a repeatable warm first-output improvement on Qwen3-4B only.
Two concurrent short requests gained 2.14–2.57% input throughput
over standard MuxRT, with no consistent decode gain. Both orders
beat vLLM in both windows and retained its 27 correct answers.
The original two-pair opening result remains separate.

## Four-input BF16 vocabulary projection

The [1024-channel CUDA update](../replays/evidence/agent-mix/four/readout/README.md#four-input-dispatch-across-hidden-sizes)
raised Qwen3-0.6B decode throughput by 1.04–3.72% versus the previous
worker and preserved the 4096 generated IDs. The separate matched
vLLM comparison measured 16.22–20.04% higher first-window throughput
and 8.04–9.21% higher subsequent throughput. Both solved the same 24
of 64 regression prompts. No general accuracy claim follows.

## Optional Qwen3-4B BF16 CUDA profile

The [installed package replay](../replays/evidence/agent-mix/bf16-matrix/unseen-subjects/README.md#installed-bf16-profile)
matched vLLM first tokens on both formats and retained its 55 correct
answers on a separate 64-request regression. First-window throughput
rose 5.65–5.82% and subsequent throughput rose 23.27–23.74% versus
vLLM on that regression. Widening the opening independently increased
mean TTFT by 23 ms on the selected mixed-length bursts. Both settings
remain opt-in. These results only cover one model and GPU.

## BF16 first-token accuracy on eight additional subjects

The [512-question control](../replays/evidence/agent-mix/bf16-matrix/unseen-subjects/README.md)
scored 158 versus 157 on plain prompts and 209 versus 211 with an
answer lead-in. Both engines repeated their choices at one and four active
requests. The production worker fails answer retention on both formats.

## BF16 post-attention reduction replay

The [layer replay](../replays/evidence/agent-mix/bf16-matrix/answer-context/reductions/README.md)
localized the first observed discrepancy on Qwen3-4B lookup/20 to the
first post-attention normalization. The striped candidate retained all
vLLM successes across two panels but lost a previous native success.
The default worker remains unchanged.

## Qwen3-4B BF16 exact-answer regression

The [four-request comparison](../replays/evidence/agent-mix/bf16-matrix/answer-context/README.md)
passed both throughput checks in both service orders. Both engines scored
55/64. MuxRT dropped a required leading zero on lookup/20 in isolation and
with peers. The strict retention gate remains open.

## BF16 projection capacity

The [CUDA event replay](../replays/evidence/agent-mix/bf16-matrix/capacity/README.md)
measures useful gate/up payload rates and GEMM throughput across three
sets of model dimensions. The 128-thread decode launch stays in place.
Short down projections show the largest gap relative to the square GEMM.

## Qwen3-4B streaming GPU activity

The [BF16 timeline](../replays/evidence/agent-mix/bf16-matrix/activity/README.md)
compares first delivery and subsequent token throughput against vLLM
with and without CUDA tracing. The four short controls favor MuxRT in
both windows. Four of 20 control outputs differ. Accuracy and sustained
hardware utilization remain open.

## SmolLM2 answer stability and tied predictions

The [active-width comparison](../replays/evidence/agent-mix/bf16-matrix/mha-answers/prefix/README.md)
observed 19/192 correct inventory answers in each service at both
widths. Moving from one active request to four changed five vLLM
continuations and none on either native worker. The two disputed
answers switched on vLLM. The baseline retained the solo successes
and the experiment retained the four-way successes. Neither retained
the union. The separate single-request score replay covered 2298
positions, including 30 top-score ties on vLLM. The diagnostic
does not replace the four-way task and performance gates.

## SmolLM2 labeled regression in the 256-key MHA experiment

The [BF16 answer replay](../replays/evidence/agent-mix/bf16-matrix/mha-answers/README.md)
found a one-answer loss on each of two panels in opposite directions.
The previous worker missed inventory/48/19/2 on the first panel. The
candidate recovered it and then missed inventory/24/6/0 on the second
panel. The candidate and vLLM solved the same 26 of 128 on each panel.
On the second panel the previous worker solved 27. The new replay
checks the union of correct answers across both controls. Candidate
ccd4b23e remains on an experimental branch.

## Terminal BF16 projections across two attention geometries

The [terminal projection replay](../replays/evidence/agent-mix/bf16-matrix/terminal/README.md)
preserved 120 document continuations and 108 boundary cases per model.
Qwen3-0.6B also retained all 320 labeled responses. SmolLM2-1.7B
exceeded vLLM 0.35.0 in client prefill and decode across 16 shapes
in both orders on RTX 5060 Ti. Each shape has three samples per order.
The document matrix provides no labeled accuracy result for SmolLM2.

## CUDA kernel selection by actual projection shape

On RTX 5060 Ti, [the projection test](../extensions/dense-cuda/tests/prefill.cu)
verified opposite winners in two buckets on a nondefault stream and
rejected a mixed sample of five 128-row launches and one 32-row launch.
The dense worker matched the previous build on all 48 generated IDs
per model for SmolLM2-135M-Instruct BF16 and Qwen3-0.6B W8. Each ran
lengths 32, 33, 48, 65, 97 and 128 twice in one service with input ID
`1 + index % 100` and four generated tokens per request. This checks
regression on those inputs only. No throughput claim follows.

## Optional first-output targets

[Per-batch completion limits](../replays/evidence/agent-mix/opening-target/README.md#bounding-completion-cost)
changed the selected cutoff on three BF16 workloads. The Qwen3-4B
replay reduced mean first-output wait by 11% with 2.3% longer batch
completion. Two tighter limits retained the package default.

[Base-only calibration](../replays/evidence/agent-mix/opening-target/README.md#base-only-calibration)
worked without alternate weight layouts on three BF16 models. Each
reduced average first-output wait while increasing batch completion
time. The base memory grant and replay outputs were unchanged.

The [four-request CUDA replay](../replays/evidence/agent-mix/opening-target/README.md)
reduced cumulative excess wait by 21–22% on Qwen3-0.6B and 34–36%
on SmolLM2-1.7B-Instruct. Completion took 1–4% longer. Both comparisons
use MuxRT controls. External prefill, decode and quality gates remain
separate.

## Qwen3-0.6B BF16 normalization and residual arithmetic

The [five-panel comparison](../replays/evidence/agent-mix/bf16-matrix/residual/README.md)
recovered lookup/7. MuxRT and vLLM 0.35.0 each solved the same 120 of
320 problems. The previous MuxRT worker solved 121, including two
successes neither current engine retained. The new 64-question panel
in both orders showed 12.63–13.11% faster client prefill and 6.16–7.08%
faster decode. The shared BF16 controls retain the original weights,
precision, unpruned structure and greedy decoding without speculation.
These results cover a single model and GPU.

## BF16 batch stability and the earlier quality regression

[CUDA row projection tests](../replays/evidence/agent-mix/bf16-matrix/stable/README.md)
matched all 4080 prefix comparisons without temporary GEMM workspace.
Qwen3-0.6B and SmolLM2 each produced one continuation per unique input
across the document sweep. On a separate four-request Qwen3-0.6B panel
both worker versions solved 23/64 against 24/64 on vLLM 0.35.0.
The lookup/7 loss persisted in both orders. The client measured prefill
gains of 11.06–12.42% and decode gains of 6.21–6.74%. Quality remains open.

## Short BF16 openings across attention geometries

The [BF16 streaming matrix](../replays/evidence/agent-mix/bf16-matrix/README.md)
covers three checkpoints, four lengths and four active widths. The initial
single-order sweep exceeded vLLM throughput in both phases across 48
shapes. The smallest prefill margin was 0.9%. Accuracy and repeated-order
performance across these shapes remain open.

[Shared short openings](../replays/evidence/agent-mix/bf16-matrix/opening/README.md)
preserved both row-cache models' generated IDs with pair-shaped GEMMs.
For 64 input tokens, prefill improved 4.5–28.6% over the previous worker
at widths three and four. Mean first-token latency rose for four requests.
The four-session test checked shrinking widths, mixed lengths and the
129-token fallback on Qwen3-4B, Qwen3-0.6B and SmolLM2-1.7B.

## Intermediate NVFP4 layout for two resident workers

[Alternating pairs on RTX 5060 Ti](../replays/evidence/agent-mix/striped-residency/README.md)
used 683 MiB more for cached attention output and down projections.
NVFP4 decode improved 2.01–2.97% over the previous MuxRT layout.
All recorded tokens matched. BF16 and first-token throughput showed
no consistent gain. The CUDA worker owns the additional views and
reports their size through existing layout offers to the host.

## KV page index selection during decode

The [page-step comparison](../replays/evidence/agent-mix/page-steps/README.md)
passed bitwise checks over all lengths 1–1024 at four slots with both
split policies. Four-way 1024-token attention graph time fell 3.67–4.40%
on RTX 5060 Ti. BF16 and NVFP4 service tokens were unchanged.
The two service orders did not establish a consistent throughput gain.

## Checkpoint quality on fixed document prefixes

[Technical document replay](../replays/evidence/agent-mix/corpus-likelihood/README.md)
scored 3072 target tokens across 24 passages. Qwen3-4B perplexity
increased from 47.932 to 50.493 on MuxRT and 47.905 to 50.493 on vLLM
when moving from BF16 to NVFP4. Both native BF16 cache layouts agreed
on all recorded positions. This diagnostic leaves the asynchronous
NVFP4 free-generation losses open.

## Four concurrent requests through the same streaming client

The [current two-order comparison](../replays/evidence/agent-mix/four/refresh/shared-client/README.md)
on RTX 5060 Ti against vLLM 0.35.0 retained all historical BF16
successes. Qwen3-4B BF16 gained 6.41–7.30% in client prefill and
23.85–23.87% in decode, scoring 56/64 against 54/64. NVFP4 gained
17.19–17.20% and 4.14–4.27%, with identical 31/64 success sets.
The NVFP4 gate remains open for three earlier reference successes.

## Optional batch completion targets

In a [calibrated two-model replay](../replays/evidence/agent-mix/layout-contention/workload/tiers/README.md#optional-completion-target),
a 120 ms goal for paired Qwen3-0.6B batches retained its cache and
reduced Qwen3-4B gate caching from 36 to 30 layers. All 12 paired
batches met the target, up from zero. Combined median client time rose
0.65%. Output hashes were unchanged. This preference is opt-in.

## Joint resident layout selection

The [two-model BF16 replay](../replays/evidence/agent-mix/layout-contention/workload/tiers/README.md)
checked all affordable combinations against the calibrated resolver.
For two Qwen3 models on one RTX 5060 Ti with 13400 MiB free, joint
selection cut median combined time by 3.26% relative to uncalibrated
allocation with the default plugin. Small-model time rose 15.09%.
All replay output hashes agreed. The test covers serial batches with
both models resident and measures the trade-off between their latencies.

## BF16 multi-head attention with four active requests

[SmolLM2-1.7B-Instruct](../replays/evidence/agent-mix/smol-window/README.md)
on RTX 5060 Ti gained 8.29–12.11% in client prefill and 16.35–16.84%
in decode against vLLM 0.35.0 across two orders. The optional projection
cache used 2328 MiB beyond the base layout. Both engines solved the same
17/32 development tasks. One incorrect response differed. The plain and
Qwen3-0.6B profiles passed shrinking batches and 4096-token page reuse.

## Single active request and concurrent retention

The [shared streaming client](../replays/evidence/agent-mix/four/refresh/solo/README.md)
compared Qwen3-4B on one RTX 5060 Ti with vLLM 0.35.0. With four slots
and one active request, all 4096 token IDs matched within each precision
in both orders. All eight input lengths led in both phases. BF16 gained
8.29–8.85% in prefill and 17.84–17.91% in decode. NVFP4 gained
42.91–48.18% and 4.31–4.34% respectively. These measure delivery
through the client, including host overhead. BF16 scored 56/64 and
NVFP4 scored 31/64 on both engines.

The [fresh asynchronous comparison](../replays/evidence/agent-mix/four/refresh/README.md)
retained every current reference success. NVFP4 still missed three
historical asynchronous reference successes. Its combined gate fails.

## Package-defined BF16 gate cache depths

The [three-layout replay](../replays/evidence/agent-mix/layout-contention/workload/shared/README.md)
used an opt-in 16-layer gate cache alongside the 0.6B row cache.
Relative to the previous weighted assignment, 4B client duration fell
3.41–3.54%. Combined throughput improved 0.11–1.76% across pilot and
final runs. The first-output change reversed sign. Default offers remain
unchanged and the two-phase performance goal remains open.

## Weighted BF16 calibration

The [mixed workload replay](../replays/evidence/agent-mix/layout-contention/workload/README.md)
used one long singleton and two short pairs per cycle, with eight
0.6B cycles per 4B cycle. Against uncalibrated MuxRT the selected cache
increased aggregate throughput by 7.04% with unchanged outputs, while
the first-output interval grew 0.79% and 4B client time grew 4.08%.
This leaves the two-phase performance goal open.

## Calibrated memory contention

The [two-model CUDA replay](../replays/evidence/agent-mix/layout-contention/README.md)
verified shared pool allocation on RTX 5060 Ti with two BF16 checkpoints.
Both orders selected the higher measured batch saving when only one
upgrade fit. All generated tokens matched the uncalibrated control.
The test does not establish a mixed-workload speedup.

## Four concurrent long lookup requests

The [32-question streaming replay](../replays/evidence/agent-mix/bf16-kernels/long-lookup/README.md)
on Qwen3-4B and RTX 5060 Ti retained every vLLM success within each
precision. BF16 gained 4.21–4.72% in prefill and 23.34–23.59% in decode.
NVFP4 gained 10.28–10.45% and 3.94–4.26% respectively. Both engines
scored 26/32 in BF16 and 13/32 in NVFP4. The separate asynchronous
NVFP4 per-question regression remains open.

## Lossless BF16 decode cache

The [projection cache control](../replays/evidence/agent-mix/bf16-kernels/projection-cache/README.md)
on Qwen3-4B and RTX 5060 Ti traded an extra 2660 MiB over the full gate
cache for 5.59–6.50% more single-request decode throughput and
19.91–20.43% more four-request decode throughput. The same native
worker returned identical IDs with both layouts. Against vLLM 0.35.0
on 64 mixed questions the gains were 5.15–7.24% for prefill and
23.45–24.07% for decode, with every reference success retained. BF16
and NVFP4 selected smaller caches when co-resident on the same card.
These tests do not resolve separate NVFP4 quality issues.

## Shared short BF16 prefill

The [four-prompt comparison](../replays/evidence/agent-mix/bf16-kernels/short/shared/README.md)
on RTX 5060 Ti closes the preceding short-panel prefill deficit in both
orders. Qwen3-4B BF16 exceeded vLLM by 29.80–38.80% on prefill and
2.98–3.10% on decode with all reference successes retained. The default
package control shows a mean first-token latency tradeoff for equal
lengths of 64–128 tokens. The two-prompt limit remains configurable.

## Optional short BF16 projection

The [SM 12.0 short projection](../replays/evidence/agent-mix/bf16-kernels/short/README.md)
matched the full-reduction reference on 291 matrices. On RTX 5060 Ti
it improved four-request short prefill throughput by 2.56–3.22% over
stock MuxRT with identical output tokens. The short prefill comparison
with vLLM still failed in both orders. Mixed streaming passed both phase
and answer retention checks. The optional kernel requires a build with
CUTLASS headers and does not change the default distribution.

## BF16 kernel attribution

The [Qwen3-4B CUPTI replay](../replays/evidence/agent-mix/bf16-kernels/README.md)
identifies matrix products dominating first-token and decode kernel time.
Four rows of 128 tokens exposed a first-token deficit and divergent
outputs. Synthetic trace inputs carry no accuracy labels.

## Speech sessions on the native scheduler

The [Whisper-tiny comparison](../replays/evidence/whisper-tiny/two-streams/README.md)
covers independent recording state, one encoder at a time, two compatible
decoder rows, token checks against the earlier worker and bounded turns.
On RTX 5060 Ti median paired elapsed time fell from 31.726 to 23.950 ms
at an additional 11 MiB of GPU residency. Faster-whisper measured 23.712 ms.
The native worker won the single-recording comparison. The limited audio
fixture leaves broader accuracy and a paired performance advantage open.

## Opening width and first-token delivery

The [opening-width comparison](../replays/evidence/agent-mix/four/client/stream/opening/README.md)
on RTX 5060 Ti separates initial and resumed batch widths. Qwen3-4B
mean first-token latency fell by 25.57–26.66% against the preceding
streaming package, with all 16,384 token IDs preserved. P95 did not
improve against that package. Both phase rates exceeded fresh vLLM
runs in both orders with per-item retention for these 64 prompts.
A separate same-binary Qwen3-0.6B comparison reduced mean first-token
latency from about 37 ms to 28.5 ms by changing only the opening limit.

## Incremental generation delivery

The packaged mixed-output check
compares interleaved final-only and incremental generation, including
single-token termination. Dispatcher tests cover cancellation and
terminal precedence. The HTTP boundary test sends 70,000-byte updates
before an input boundary and after input resumes.

The [streaming client replay](../replays/evidence/agent-mix/four/client/stream/README.md)
measured every token on the same client clock. At four concurrent
Qwen3-4B requests, direct prefill and decode throughput exceeded vLLM
in both orders within each precision. MuxRT retained all reference
successes on 64 prompts. BF16 mean time to first token regressed in
both orders. These runs do not prove performance on other GPUs or
accuracy parity between the NVFP4 and BF16 checkpoints.

## Matched client timing

A [shared final-output client](../replays/evidence/agent-mix/four/client/README.md)
timed Qwen3-4B in both service orders on one RTX 5060 Ti. The four-way
MuxRT service delivered 3.89–3.93% more output tokens/s than vLLM in
BF16 and 5.11–5.48% more in NVFP4. Both one-token input rates and
incremental generation estimates improved. The estimates use separate
one-token and 64-token runs. Direct streaming measurements are recorded separately above.
Within each precision all vLLM successes on these 64 tasks were retained.
The native BF16 and NVFP4 checkpoints scored 56 and 31 respectively.

## Optional resident layout calibration

Run the packaged GPU check with two
single-model Qwen3-4B deployments on an otherwise idle GPU.

```sh
python3 tests/plugins/native_tune.py bin/muxrt bf16/deploy.json nvfp4/deploy.json
```

The host owns the timing record and uses it during deployment resolution.
The worker owns the equivalent layout implementations. Live admission
continues to check each launch. A separate resolver process verifies the
selected sample. An invalid batch preserves the previous record and a
truncated record restores the capacity policy.

The initial RTX 5060 Ti run measured warm batch completion in ms.
Each layout produced identical responses to the base for all six passes
within that precision and batch. Columns give the base followed by each
upgrade in order of increasing resident cost.

| Precision | Requests × input → output per request | Base | First | Second | Third |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | 2 × 4 → 16 | 328.538 | 316.769 | 300.577 | — |
| BF16 | 1 × 960 → 1 | 151.737 | 152.189 | 152.007 | — |
| NVFP4 | 2 × 4 → 16 | 133.491 | 129.874 | 127.072 | 123.711 |
| NVFP4 | 1 × 960 → 1 | 38.568 | 38.373 | 38.492 | 38.538 |

The capacity policy already chose the fastest layout on both short
batches. Long-input spreads below 1% can reflect timing noise. This
check covers selection and repeatability only. Cross-engine performance
and task accuracy require separate evaluation.

## Mixed dispatch timing

The scheduler now distinguishes the next phase and validated work per row
within one compatible resume group. The admission regression records a
60 ms mixed turn, admits the subsequent pure pair under a 35 ms window,
then declines the slow mix with the request order reversed.

The paired replay used the same
resolved catalog and worker in both services on RTX 5060 Ti. The previous
host was 4431c1fb. Each burst opens two Qwen3-4B requests with 24 and 960
input tokens and 24 outputs each. After one warmup, eight bursts contribute
one sample per shared dispatch. All output IDs matched between hosts.
The comparison uses the dispatcher's measured worker round trip in ms.

| Precision | Phases | Shared turns per host | Mean absolute prediction error, old → new | Mean elapsed, old → new |
| --- | --- | ---: | ---: | ---: |
| BF16 | Decode + prefill | 24 | 21.44 → 0.72 | 45.16 → 45.26 |
| BF16 | Decode pair | 160 | 3.22 → 0.06 | 18.76 → 18.77 |
| NVFP4 | Decode + prefill | 16 | 8.05 → 0.88 | 16.56 → 16.66 |
| NVFP4 | Decode pair | 168 | 0.77 → 0.06 | 7.67 → 7.73 |

Separate runs set soft batch windows of 35 ms for BF16 and 12 ms for NVFP4.
Both hosts admitted only decode pairs among the measured two-row turns,
with zero shared turns over budget. Mean burst times were 878.24 → 878.52 ms
and 329.37 → 329.46 ms. The experiment supports lower prediction error on
repeated shapes. It does not establish a throughput or task quality gain.
Opening, cold starts and across-process selection retain their own rules.

```sh
for model in "$BF16" "$NVFP4"; do
    python3 tests/plugins/native_phase_cost.py "$BEFORE" "$AFTER" "$model"
done
python3 tests/plugins/native_phase_cost.py "$BEFORE" "$AFTER" "$BF16" --slice-ms 35
python3 tests/plugins/native_phase_cost.py "$BEFORE" "$AFTER" "$NVFP4" --slice-ms 12
```

## Joint base target selection

The [native host](lightweight-model-deployment.md#execution-plan-selection-in-the-native-host)
checks combinations of eligible profiles against each physical memory domain.
The Rust tests compare the selected indices to exhaustive search at 140 pairs
of host and accelerator capacities. Run `python3 -m tests.runtime.native_local`
for placement order, profile pins, prewarm, lazy workers and idle eviction.

On an RTX 5060 Ti with 16 GiB, the joint test
made the bundled full and uncached layouts separate profiles with synthetic
latency hints. The two independent winners required 17464 MiB including work.
The host chose uncached BF16 and fully tiled NVFP4 at 14872 MiB combined.
Both Qwen3-4B workers ran two requests twice in alternating order. All 128
generated tokens matched the corresponding isolated full layouts.
Before the intermediate tier, the default import test retained
the existing gate-cache-18 and fp4-qkv optional layout choices. The figures
are fixed grants. These tests do not measure throughput.

```sh
python3 tests/plugins/native_joint.py "$CLI" "$BF16" "$NVFP4"
python3 tests/plugins/native_auto_layout.py "$CLI" "$BF16" "$NVFP4"
```

## Four concurrent Qwen3 sessions

The [interleaved SM120 layout](../replays/evidence/agent-mix/four/stripes/README.md)
improved NVFP4 decode 2.48% and 2.61% over the paired readout at an
additional 683 MiB. All 16384 native tokens matched. The fresh vLLM
comparison passed both phases and answer retention. Prior asynchronous
reference losses remain unresolved.
[Controlled two-wave replay](../replays/evidence/agent-mix/four/stream/split/locked/waves/README.md)
reproduced all 16384 traced asynchronous vLLM IDs. Each first-wave
width scored 146/256, with 135 successes shared by all widths. Changing
only down projection tactics stabilized the success set in this diagnostic.
[Sustained and long-context NVFP4 tests](../replays/evidence/agent-mix/four/stripes/lengths/README.md)
showed 2.90% and 2.43% decode gains over the previous worker at widths
one and two. The 4096-token deployment retained the earlier and fresh
vLLM successes and led both phases at all eight tested lengths.

The [paired vocabulary kernel](../replays/evidence/agent-mix/four/readout/README.md)
improved NVFP4 decode 1.35% and 1.99% over the previous worker and
retained all native tokens. The fresh vLLM run still gained lookup/25.
[Isolated Stream-K controls](../replays/evidence/agent-mix/four/stream/README.md)
show sensitivity to the tuned prefill algorithm on these four queries.
The [projection controls](../replays/evidence/agent-mix/four/stream/sites/README.md)
reproduced all 70 differences with MLP down projection choices alone.
[Four-part native accumulation](../replays/evidence/agent-mix/four/stream/split/README.md)
gained 28 items and lost 22 over 256 prompts. It remains experimental.
The [terminal row reference](../replays/evidence/agent-mix/four/stream/split/README.md#terminal-row-reference)
found seven BF16 differences from FP64 across 737,280 projection outputs
in eight prompts. This local check does not establish answer retention.
[Full two-part replay](../replays/evidence/agent-mix/four/stream/split/README.md#full-two-part-and-asynchronous-stock-replay)
lost 20 production successes. Production scored 146/256 against 145/256
in four new vLLM runs but lost two reference successes.
[Fixed and traced dispatches](../replays/evidence/agent-mix/four/stream/split/locked/README.md)
matched the production success set with fixed vLLM groups. All nine
correctness differences between traced and fixed vLLM occurred in split bursts.
[Native arrival controls](../replays/evidence/agent-mix/four/stream/split/locked/native/README.md)
retained all 16384 production tokens in each of three modes, including
131 mixed prefill and decode dispatches.
A [single decode upload](../replays/evidence/agent-mix/four/packet/README.md)
retained BF16 and NVFP4 tokens but had inconsistent NVFP4 throughput.
It remains a private experiment.

[Four-way 4B comparison and isolated controls](../replays/evidence/agent-mix/four/README.md)
cover BF16 and NVFP4. BF16 retained all vLLM successes with higher
prefill and decode rates in both engine orders. NVFP4 four-way
retention remains open. The [installed CLI replay](../replays/evidence/agent-mix/four/limits/README.md)
uses `import MODEL DEST --max-sessions 4` with the bundled profile.
Run `python extensions/dense-cuda/tests/four.py ROOT MODEL` on an
unmodified installation to exercise graph widths four through one
against solo requests.

## Extended Qwen3 context

[Serial 4096-token comparisons](../replays/evidence/agent-mix/extended/README.md)
cover eight prompt lengths for 4B BF16 and NVFP4. Run
`python extensions/dense-cuda/tests/context.py ROOT MODEL` to import with
`--context-tokens 4096` and check
distinct paired requests at capacity, overflow rejection and page
reuse on 0.6B BF16, 4B BF16 and 4B NVFP4. The default stays at 1024.

## Frozen BF16 and NVFP4 comparison

[Disjoint validation inputs](../replays/evidence/agent-mix/small-window/blind/README.md)
cover both phases and per-item retention against matched vLLM runs.
The 4B NVFP4 checkpoint scored 40/64 against 59/64 for BF16 on both engines.

## Qwen3-0.6B BF16

The [paired row cache results](../replays/evidence/agent-mix/small-window/validation/README.md)
show higher incoming prefill and ongoing decode rates than vLLM on
three paired panels. MuxRT retained all 64 vLLM successes across 192
requests. Compared with c14e0df9 it gained two answers on the third
panel and lost lookup/8 on the second. The third panel informed tuning.

The [residual rounding replay](../replays/evidence/agent-mix/small-window/residual/README.md)
recovered lookup/8 and retained all correct answers from both earlier
workers and vLLM. Both 0.6B serial runs exceeded vLLM prefill and decode
rates. Both 4B mixed replays preserved the earlier generation streams.

The initial [SM120 row cache replay](../replays/evidence/agent-mix/small-window/README.md)
exceeded vLLM prompt and decode rates in two serial runs. Both scored
panels retained every correct vLLM response. The historical FP32 KV
worker retained one additional holdout answer. Both 4B mixed panels
matched the previous worker. The CUDA row test checked 12,288 projection
outputs against CPU reductions including exception tiles.

## NVFP4 mixed decode

The [mixed replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/native-probe/libraries/peers/fast/plan/attention/native/README.md)
matched all 2,048 NVFP4 tokens against solo generation in both row
orders. BF16 retained one mixed sequence difference. Both precisions
exceeded the paired vLLM rates on the five-pair timing fixture.
The [same-arrival vLLM replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/native-probe/libraries/peers/fast/plan/attention/mlp/README.md)
found 13 BF16 and 12 NVFP4 changes from solo output for stock vLLM
across 32 requests per precision. The two engines agree on the one
BF16 sequence where MuxRT changed. Both scored 54/64 on each BF16
quality panel. Historical MuxRT retained one additional answer.
Across six NVFP4 reference configurations, nine missed requests
cover six distinct tasks. The original default control and MuxRT
passed the same NVFP4 items on both panels.

## Native CUDA inventory and release checks

The [offline archive replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/native-probe/README.md)
verified BF16 and NVFP4 recipe execution without tools on PATH. Both
serial panels matched all 2,048 tokens per precision. The Linux release
workflow checks for BF16 GEMM, NVFP4 and SM120 tile support. The local
run used CUDA 13.0 and system NVML.
The [private cuBLAS replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/native-probe/libraries/README.md)
repeated both serial panels with CUDA library path overrides removed.
All 8,192 mixed NVFP4 quality tokens matched the previous deployment.
FP64 RMS sums lost three previously correct independent answers and
remain experimental. The six-control retention check remains open.
The [NVFP4 rounding audit](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/native-probe/libraries/direct/README.md)
found 130 magnitude and scale combinations where reciprocal rounding
changed a code. Direct division lost five previously correct items.
Changing just layer 8 or just layer 24 recovered add/6 but lost other
answers. Five of six misses persisted across all four rounding policies.
The [projection order replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/native-probe/libraries/order/README.md)
recovered two of the six items by reversing both projections. All three
variants lost release answers and remain experimental.
The [first five down projections](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/native-probe/libraries/order/early/README.md)
used in-place weight reordering and fused activation packing. Pooled
phase rates moved less than 0.1% and 24 of 32 serial streams changed.

## Output consistency when a peer arrives

The [native paired plan](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/native-probe/libraries/peers/fast/plan/README.md)
now uses independent reductions on SM120 with full BF16 reductions
and all gate layers cached. All 32 sequences per precision matched solo with
default scheduling. Each precision still had one changed sequence when
mixing prefill and decode. Running those rows separately recovered the
solo sequences but lost the prefill advantage over vLLM.

### Earlier experiments

The [paired length replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/native-probe/libraries/peers/README.md)
found 11 BF16 and zero NVFP4 sequences changed under default scheduling
relative to solo. The experimental shared-weight BF16 path matched all
32 default sequences with a longer paired decode interval. One sequence
per precision still changed with mixed prefill enabled.
The [paired BF16 down and gate kernels](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/native-probe/libraries/peers/fast/README.md)
reduced the default paired interval from 25.090 to 19.208 ms while
preserving all 2,048 solo tokens. The release measured 19.066 ms.
The mixed peer divergence and historical lookup loss remain open.

## Timed CUDA prefill during decode

The [staggered replay](../replays/evidence/agent-mix/prefill-slice/README.md)
uses a 16 ms cooperative grant. Compared with rc42 the median longest
decode gap fell from 170.58 to 32.31 ms in BF16 and from 48.33 to
24.05 ms in NVFP4. The incoming prompt waited longer for its first
token. All generated IDs matched. Default deployments omit this slice.

## Mixed prefill and decode on a single GPU

The [automatic Qwen3 policy](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/auto/README.md)
served BF16 and NVFP4 from one installation. Single-request prefill and
decode beat the respective vLLM controls by 10.20% and 11.25% in BF16
and 32.63% and 10.23% in NVFP4. All 256 mixed quality streams matched
the separate MuxRT deployments. The six NVFP4 misses remain open.

The [incremental decode replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/likelihood/decode/README.md)
matched the original default vLLM control on 128 first tokens and 1,531
KV-backed decode choices per precision with identical canonical histories.
The comparison excludes divergent free-generation histories.

The [packed NVFP4 replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/likelihood/widths/README.md)
matched all 1,659 winners and 128 mixed grades against fresh vLLM at
128 using 16/8-warp reductions. Six deployed successes were lost.
At 320, 21 winner differences disappeared only in a separate projection
diagnostic. The deployment and all original controls remain unchanged.

The [answer likelihood replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/likelihood/README.md)
matched all 1,659 canonical-prefix winners per precision against the original
vLLM build at its default budget. Mixed free generation remains a separate gate.

The [short NVFP4 replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/packed/README.md)
verified 438,681,600 live projection elements against cuBLASLt on SM120.
The median sums of first-token latencies fell 3.61% for singles and
3.75% for pairs through eight rows. The 9–17 row controls slowed by
1.24% and 0.74%. All 128 mixed quality streams matched prior MuxRT.
Six answers from the union of vLLM controls remain missing.

The [full BF16 post-attention replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/post/README.md)
matched all 2,048 serial vLLM tokens with gains of 9.91% for prompt
throughput and 11.36% for decode on RTX 5060 Ti. Both mixed panels
retained every vLLM success, with 57/64 identical streams per panel.
The independent set lost one previous MuxRT success, lookup/9.
The new response persisted at all three prefill budgets.

The earlier [single-request replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/serial/README.md)
matched vLLM on all 2,048 NVFP4 output tokens. Four of 16 distinct BF16
prompts diverged on both passes, so serial BF16 rates remain diagnostic.
With full reductions, extending the BF16 gate cache to 17–32 rows
lowered aggregate first-token latency by 6.61% for single requests and
6.32% for pairs versus the previous MuxRT worker. All 32 serial responses
and 128 quality streams matched that worker.

The [shared activation workspace](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/stage/README.md)
lowered the combined resident grant by 242 MiB for co-resident Qwen3-4B
BF16 and NVFP4 on RTX 5060 Ti. Both precisions matched the previous
worker at 14 boundary sizes and on all 256 quality streams. Two
full 1,024-token prompts also resumed together after a four-layer pause.

The [shared rotary table replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/rope/README.md)
reduced isolated BF16 and NVFP4 resident grants by 15 and 16 MiB
respectively. All 256 quality streams matched the prior worker.
Alternating both models on one device preserved paired decode outputs.
The NVFP4 item retention gate remains open.

The [early NVFP4 correction replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/sum/fixed/flow/recheck/README.md)
compared two down projections on the same packed data. At all 74,824
disagreements on the unchanged trajectory, a compensated FP32 sum
matched the integer reference. Writing corrections back lost four
previously correct independent responses. The trial stays outside
production. Direct FP64 to BF16 rounding also corrected 12 historical
reference values without changing the generated tokens.

The [BF16 projection replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/sum/bfproj/README.md)
kept a 4 MiB workspace and required FP32 reductions in both engines.
The private MuxRT build kept 48 inventory responses stable across
budgets. MuxRT and vLLM had the same 64 item grades and matching
timing tokens. The original lookup error remained.

The [prefill budget comparison](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/sum/README.md)
kept all 48 NVFP4 inventory responses stable in the deployed build.
A private FP32 reduction option changed 29 across budgets and lost
previously correct items. The deployed BF16 build changed one incorrect
answer across budgets without affecting the exact-match score.
A private zero-workspace cuBLAS replay removed that disagreement but
kept the wrong answer and measured lower incoming throughput.

The [aligned BF16 span writes](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/span/README.md)
reduced CUDA time by 3.19% to 24.15% across 22 attention shapes.
Single-request TTFT improved by less than a millisecond in BF16 and
NVFP4. All 192 quality streams matched the previous worker.

The [live projection replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/live/README.md)
used identical NVFP4 activations and weights for 751-token prompts.
Changing only the external down projection scheduler removed 1,583
BF16 differences. Applying Stream-K results gained one answer and lost
another. The production plan and strict accuracy gate remain unchanged.

The [per-layer NVFP4 replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/causal/README.md)
found 705 packed differences across 9,088 normalization sites. A single
changed code altered the tenth generated token in a sorting problem.
None of the 72 common prefixes of alternative reductions retained all
production and vLLM successes.

The [NVFP4 prefill packing replay](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/README.md)
reduced median incoming TTFT from 52.64 to 50.58 ms on RTX 5060 Ti.
Ongoing generation measured 118.16 tokens/s. All 192 quality streams
matched the previous worker. BF16 passed the strict control comparison.
NVFP4 still missed answers solved by some vLLM configurations.
A separate [activation packing comparison](../replays/evidence/agent-mix/staggered/full-cache/readout/prefill-pack/midpoints/README.md)
matched vLLM on 701,546,496 E2M1 codes and 43,846,656 E4M3 scales
with identical synthetic inputs across both CUDA lane widths.

The [320-token projection replay](../replays/evidence/agent-mix/staggered/rms-trees/shape/gemm/ablation/README.md)
held the experimental MuxRT worker fixed. Reproducing vLLM's actual
chunk boundaries left 18/128 first-token differences. In private copies
of the FlashInfer cache, changing only the MLP down projection reduced
that count to one. Changing the attention output projection as well
removed the last difference. All original controls remain in the
accuracy gate. Production code and performance results are unchanged.

The [NVFP4 prefill ablation](../replays/evidence/agent-mix/staggered/rms-trees/README.md)
reproduced all 128 first tokens and item grades of the fresh vLLM 128
control using 16/8-warp RMSNorm and the observed multiply-add order.
Compared with production, original inventory accuracy rose from 4/32
to 10/32 while independent inventory accuracy fell from 14/32 to 10/32.
The alternative remains experimental.

The [peer lifetime replay](../replays/evidence/agent-mix/staggered/full-cache/readout/stable/README.md)
keeps prefill identical and changes when a second request ends. The
NVFP4 plugin now uses eight attention partitions in both decode graphs.
Changed 64-token sequences fell from 16/16 to 0/16. BF16 kept its
width-dependent kernels and still had 4/16 differing continuations.
The mixed replay retained every previously correct answer. NVFP4 still
missed items solved by some vLLM controls, all from the first token.

The [CUDA readout replay](../replays/evidence/agent-mix/staggered/full-cache/readout/README.md)
reduced standalone 960-token TTFT by 2.3% BF16 and 2.4% NVFP4 with
64-token chunks. All 192 quality responses matched the prior worker
through the first stop. Four NVFP4 continuations changed after the stop.
The default mixed replay reached 5266.19 input and 47.98 ongoing tokens/s
in BF16, and 18733.17 and 117.93 in NVFP4. Strict NVFP4 parity remains open.

The [full-cache replay](../replays/evidence/agent-mix/staggered/full-cache/README.md)
uses the 36-layer BF16 gate cache with 256-token mixed prefill turns.
Against default vLLM, incoming TTFT fell from 204.61 to 181.75 ms and
ongoing decode increased from 42.17 to 48.00 tokens/s on the staggered
pair. Against the prior MuxRT 128-token cap, the longest decode gap
grew from 26.20 to 45.49 ms. Use the smaller request cap when shorter
interruptions take priority. Strict NVFP4 accuracy remains open.
The [compilation cache replay](../replays/evidence/agent-mix/staggered/nvfp4-reductions/README.md)
found 23 changed first tokens across 64 vLLM outputs after recompiling
with the same 128-token budget. The accuracy gate includes both builds.

An [isolated NVFP4 RMSNorm experiment](../replays/evidence/agent-mix/staggered/rms-oracle/README.md)
reduced post-attention E2M1 differences from 463 to 308 against a
high-precision normalization reference. Lookup rose from 4/32 to
10/32, with three distinct missed items across vLLM controls. The
production worker remains unchanged.
On [64 independent inputs](../replays/evidence/agent-mix/staggered/rms-oracle/holdout/README.md)
the same trial dropped from 14 to 9 correct lookups relative to
production while gaining one short answer. The earlier lookup gain
did not generalize.

A [compensated FP32 reduction](../replays/evidence/agent-mix/staggered/rms-oracle/stable/README.md)
matched the FP64 reference after BF16 rounding and NVFP4 packing on
1,368,907 observed prefill rows. This alternative earned 25/32 short
and 16/32 lookup on the independent panel. It lost two lookup items
against production, so it remains experimental.

The [earlier two-request comparison](../replays/evidence/agent-mix/staggered/README.md)
uses Qwen3-4B BF16 followed by its external NVFP4 artifact on an RTX
5060 Ti. Each engine uses identical files within precision. Opt-in
mixing reduced the median longest decode gap from 171.38 to 26.20 ms
in BF16 and 48.46 to 17.71 ms in NVFP4 against unsliced MuxRT.
Incoming BF16 TTFT was 207.54 ms against default vLLM at 204.61 ms.
Against vLLM at 128 the two engines passed identical items within each
precision. NVFP4 lookup scored 4/32 against 6/32 for vLLM at 320,
so the strict accuracy gate failed. This replay measures
overlap and leaves the isolated prefill and decode targets separate.

## Long attention grids and packed rotary prefill

The [SM120 replay](../replays/evidence/agent-mix/long-grid/README.md)
compares Qwen3-4B within each precision at 1–960 input tokens. Median
prefill and decode throughput exceeded archived vLLM controls for each
of the 64 measured requests or pairs. The warm BF16 first-token sums
improved by 0.15% on chat pairs and 0.33% on long singles against the
previous worker. In fresh Chinese inventory tests both engines scored
13/16 with BF16 and 2/16 with NVFP4. The quantized checkpoint failed
the BF16 quality target on this diagnostic despite same-precision parity.

## Short BF16 causal prefill on SM120

The [short-input replay](../replays/evidence/agent-mix/bf16-short/README.md)
checks the 16-row limit, including decode and 17-row controls. Warm
first-token latency sums fell by 8.76% for singles and 8.55% for pairs.
All 2,048 generated tokens on a separate input panel matched both
vLLM runs and the rc41 worker. This result covers short prompts only.

## SM120 causal span attention

The [span replay](../replays/evidence/agent-mix/span-tiles/README.md)
matched 1,162 BF16 kernel cases. Warm whole-engine first-token latency
fell by 0.30% for pairs and 0.18% for long singles. Both BF16 and NVFP4
exceeded their paired vLLM controls in prefill and decode and matched
all quality outputs within precision. NVFP4 scored lower than BF16.

## SM120 NVFP4 projection tiles

The [tile replay](../replays/evidence/agent-mix/nvfp4-tiles/README.md)
verifies optional 304 and 1,266 MiB layouts in addition to the base
plan. With the larger layout, sustained decode throughput increased
4.87% and 5.03% at widths one and two against the preceding worker.
All 12,288 tokens matched. Single, paired chat and paired mixed rates
exceeded archived NVFP4 vLLM controls in both phases. The two quality
panels matched every control output.

## NVFP4 attention packing

The [attention replay](../replays/evidence/agent-mix/nvfp4-attention/README.md)
checks fused output packing at both graph widths against separate launches.
The CUDA graphs took less time in isolation. All 12,288 sustained output
tokens matched. Short and long runs did not demonstrate a consistent
engine-level throughput gain from the change.

## BF16 terminal projections

The [two-row replay](../replays/evidence/agent-mix/bf16-terminal/README.md)
reduced warm first-token time by 1.73% for long singles and 0.56% for
paired chat versus the preceding worker. BF16 prefill and decode rates
exceeded matched archived vLLM rates at both widths. The same binary
passed paired NVFP4 timing and both precision-specific quality panels.

## Grouped prefill handoff

The [mixed-priority replay](../replays/evidence/agent-mix/grouped-handoff/README.md)
compares the optional scheduler hint on and off across 200 bursts.
Foreground completion P99 fell 66.7% with identical outputs. Background
P99 increased 1.8% and throughput fell 1.14%. External engine comparisons
remain separate.

## Automatic layout selection

The [packaged rc38 replay](../replays/evidence/agent-mix/auto-residency/README.md)
selects 36 cached BF16 layers for a single model and 18 with NVFP4
co-resident. Both models matched their isolated continuations. Paired
BF16 chat prefill and decode improved by 1.61% and 9.75% against the
archived control. Both quality panels matched. Mixed throughput and
latency remain separate acceptance items.

## NVFP4 decode normalization

The [NVFP4 replay](../replays/evidence/agent-mix/nvfp4-decode-rms/README.md)
checks fused RMS and activation packing at both widths. All timed outputs
and both quality panels match the archived vLLM controls. Decode medians
improved by 5.19% for singles, 5.47% for paired chat and 4.93% for mixed
lengths against those controls. The device reservation remains 4,462 MiB.

## SM120 cache shared across decode widths

The [0, 18 and 36 layer runs](../replays/evidence/agent-mix/bf16-cache-widths/README.md)
use one worker with device reservations of 8,701, 9,997 and 11,293 MiB.
The complete cache improved single-request prefill and decode by 4.80%
and 11.25% against a fresh vLLM control. Paired chat improved by 1.51%
and 9.75% against the preceding control. Timed continuations matched at
all three budgets. Grouped admission, cancellation and resume passed
at all three settings. No new task accuracy score is claimed here.

## Optional SM120 BF16 paired projection cache

The [paired BF16 comparison](../replays/evidence/agent-mix/bf16-pair-cache/README.md)
uses fresh vLLM timings and frozen quality controls. Chat and mixed-length
decode improved by 9.74% and 10.05%, with prefill gains of 1.47% and 2.37%.
All tested tokens matched. The full 36-layer profile increases reserved
VRAM by 2,592 MiB, leaves NVFP4 unchanged and remains opt-in. These
measurements do not establish a mixed-model capacity improvement.

## Decode graph and KV cache verification

The [two-worker comparison](../replays/evidence/agent-mix/decode-pages/README.md)
checks the fused residual and split attention changes independently on
paired prompts. All timed continuations matched vLLM. A separate sweep
checked all BF16 cache bits and rounded attention output at 1–1024 tokens
with one and two sequences. The largest observed paired decode gain over
the archived control was 4.57% for mixed-length NVFP4. Both BF16 margins
remain below 0.5%.

## Single and paired Qwen3-4B inference

The [rc37 comparison](../replays/evidence/agent-mix/long-prefill/README.md)
closes the rc35 latency gap for two 960-token prompts and verifies the
short-prompt fix against single-session vLLM outputs. All six measured
prefill and decode medians improved on this GPU. Paired BF16 decode
gains of 0.14–0.38% remain too small to establish a stable advantage.
Quality scores match within each precision and fall with NVFP4.

## Blackwell prefill and mixed prompt lengths

The [rc35 comparison](../replays/evidence/agent-mix/blackwell-pairs/README.md)
matches every tested vLLM token on both public checkpoints. Paired chat
and mixed-length prefill improved by 1.50% and 0.15% in BF16 and 22.81%
and 3.77% in NVFP4. Decode improved by 0.19% and 0.34% in BF16 and 3.28%
and 3.62% in NVFP4. The two longest prompts still took longer to prefill
together than on vLLM. Both profiles passed pause and scratch reuse checks.

## Qwen3-4B packaged BF16 and public NVFP4

The [rc34 recipe tests](../replays/evidence/agent-mix/recipe-pairs/README.md)
matched fresh vLLM 0.35.0 runs with and without FlashInfer available on one
RTX 5060 Ti. With FlashInfer available, paired prefill and decode gains
were 0.71% and 0.35% on BF16 and 11.02% and 2.19% on public NVFP4.
All tested tokens matched at equal precision. Both engines lost accuracy
when switching to the public NVFP4 checkpoint.

## Qwen3-4B paired quality

The [paired replay](../replays/evidence/agent-mix/paired-quality/README.md)
matched vLLM on 384 first tokens and 32 complete sequences per precision
after restoring full final projection sizes. Median prefill and decode
exceeded the archived reference by 1.39% and 0.38% in BF16 and 10.64%
and 2.18% in local NVFP4. BF16 varied across trials. Both engines scored
lower with the locally quantized weights.

## Qwen3-4B concurrent admission and decode

The [two-request comparison](../replays/evidence/agent-mix/grouped-phases/README.md)
uses the same RTX 5060 Ti, checkpoints and generation options for MuxRT
and vLLM 0.35.0. Each engine returned both streams together for all
64 token steps. Three warm trials showed gains of 0.54% prefill and
0.37% decode in BF16 and 8.43% prefill and 2.06% decode with locally
quantized NVFP4. The BF16 margin needs independent repetitions.
All 16 paired continuations per precision matched. Separate single-session
regressions retained 3,072 first-token responses and 32 complete answers
per precision. The NVFP4 checkpoint scored below BF16 in both engines.

## Qwen3-4B ordered vector decode

The [single-request comparison](../replays/evidence/agent-mix/vector-decode/README.md)
on RTX 5060 Ti used the same worker for BF16 and the local NVFP4 fixture.
Against a fresh vLLM 0.35.0 run, paired prompt and decode rates rose
4.94% and 1.51% on BF16, 5.24% and 1.57% on NVFP4. Separate per-token
traces confirmed the direction of all four changes. Both precisions
matched their respective references on 3072 first tokens and 48 full
64-token outputs. FP4 quality remains below BF16. Local rc32 passed
distribution smoke tests and chat with both model directories.

## Qwen3-4B single-token attention

The [split decode replay](../replays/evidence/agent-mix/split-decode/README.md)
matched all 3072 NVFP4 first tokens and all 48 complete 64-token
continuations against vLLM. The native medians exceeded the prior
external rates by 8.34% for prompt and 1.18% for decode. The same local
FP4 fixture remained below BF16 on all eight panels. The attention
check matched BF16 outputs at every supported single-token position.

## Qwen3-4B NVFP4 integration

The [local checkpoint comparison](../replays/evidence/agent-mix/local-nvfp4/README.md)
used identical compressed weights with BF16 KV on one RTX 5060 Ti.
The three-trial prompt and decode medians improved by 7.55% and 1.90%
over vLLM. Both clients scored 132/384 and 24/32. The BF16 scores
were higher and all 16 timed continuations differed between engines.
The published checkpoint and concurrent serving remain unverified.

## BF16 projection shape

The [full-window experiment](../replays/evidence/agent-mix/bf16-order/README.md)
matched 2304 development responses from default vLLM on Qwen3-4B.
The new CUDA span entry also passed reversed-page, unaligned and
partial-page tests. The [client comparison](../replays/evidence/agent-mix/joint-client/README.md)
matched all 768 additional first tokens and measured 4.85% more prompt
and 3.57% more decode tokens/s. Five of 16 longer generations differed.
A separate short-answer check matched all 32 answers, with 28 correct
for each engine. The [integrated CUDA worker](../replays/evidence/agent-mix/full-window/README.md)
reproduced these outputs. Local rc30 packaging and chat passed with
the optional cuBLAS 13 plan and the original fallback.

## BF16 rotary frequency comparison

The [reciprocal RoPE experiment](../replays/evidence/agent-mix/layer-trace/README.md)
matched or exceeded all six scores against vLLM with FP32 matrix
reductions. Against default vLLM it scored 134 vs 136 and 162 vs 163
on two formats of the same 384 new questions. Prompt and decode
rates improved on this sample. A [cuBLAS trial](../replays/evidence/agent-mix/bf16-gemm/README.md)
regressed on four panels. BF16 acceptance remains open.

## BF16 accumulation order

The [column-order experiment](../replays/evidence/agent-mix/column-order/README.md)
matched Torch BF16 outputs on all 24 projection arrays with reduced
precision matmul reductions disabled. The same setting was verified
inside the vLLM worker. MuxRT matched three development panel scores
but trailed 180 to 181 on the fourth. BF16 acceptance remains open.

## Matched inference settings

The [Qwen3-4B comparison](../replays/evidence/agent-mix/matched-bf16/README.md)
binds the BF16 model, graph worker, input IDs, GPU and vLLM configuration.
Both use BF16 KV with 16-token pages and no speculative decoding.
The experimental worker measured +2.13% prompt and +3.49% decode throughput
in two runs each. It scored 179 against 181 on the fourth development
panel. The comparison fails the accuracy requirement. Earlier unmatched
timings remain diagnostic only.

## Rounded BF16 attention queries

The [precision replay](../replays/evidence/agent-mix/bf16-output/README.md)
measured 1.265× median kernel speedup at 11 lengths when skipping
the zero query correction for BF16-rounded inputs. The default dense
worker still uses FP32 KV. An independent single-term experiment
reached 4225.80 prompt and 50.32 decode tok/s on Qwen3-4B, but scored
179 against 181 on one panel. It remains outside the release.

## Corrected BF16 prefill tile selection

The [rc29 tile measurements](../replays/evidence/agent-mix/bf16-depth/README.md)
showed bitwise agreement in 88 projection cases. In alternating fresh
services the 16-prompt first-token throughput rose 1.32% on Qwen3-4B
and 1.12% on Qwen3-0.6B over rc28. The four eligible prompts improved
5.03% and 4.93%. All 112 full completions matched. Prefill still trails
vLLM and 0.6B P99 token spacing increased in the full generation run.

## Optional compact CPU placement

The [rc28 service comparison](../replays/evidence/agent-mix/host-affinity/README.md)
measured 12.46% higher decode throughput on Qwen3-0.6B and 1.87% on
Qwen3-4B against inherited placement. All 224 timed outputs matched rc27.
P99 token intervals increased on both models, so compact placement remains
opt-in. The comparison does not establish a win over vLLM.

## Two-core service placement

On a Core Ultra 7 265K with one RTX 5060 Ti, Linux selected CPUs 0 and 3
for both service and worker. The inherited mask included CPUs 0–19.
The table reports Qwen3-0.6B streaming decode tokens/s with the same
BF16 weights, full reductions, BF16 KV, four 1024-token slots, greedy
generation and no prefix reuse, pruning or speculation.

| Width × prompt tokens | MuxRT inherit | MuxRT pair | vLLM 0.35.0 inherit | vLLM CPUs 0,3 |
|---|---:|---:|---:|---:|
| 1 × 128 | 311.9 | 350.5 | 285.7 | 285.7 |
| 1 × 512 | 300.1 | 340.6 | 274.4 | 273.8 |
| 4 × 128 | 1111.0 | 1219.7 | 1008.5 | 1005.4 |
| 4 × 512 | 976.8 | 1059.7 | 897.9 | 896.9 |
| Pooled | 702.6 | 778.6 | 641.6 | 640.5 |

Use `activity_trace.panel(model, 64)` in
the native replay suite
and `client_burst.service(..., fixed_tokens=64)`. Warm up with
`cases[::3]`, then stream all 12 bursts once per fresh process. Run
inherit, pair, vLLM twice, pair, inherit, then two vLLM runs with the
same two CPUs inherited at launch. Restore the client's full mask
before warmup. Count tokens arriving strictly after the last row's
first token and divide by summed remaining burst durations.

All 60 MuxRT sequences matched between placements. Against vLLM on
the same two CPUs, 60 first tokens and 37 complete sequences matched.
The mean time until all rows started was 19.44 ms for pair and 23.03 ms
for pinned vLLM. At 4 × 512 the input rate through that point improved
only 9.5% (47.58 vs 52.10 ms). P99 token intervals at that shape rose
from 4.49 ms with inherit to 5.65 ms with pair. Keep placement optional.
This short service sample cannot establish isolated prefill throughput,
accuracy parity or a peak memory bound.

Repeating the native runs in inherit/pair/pair/inherit order on
SmolLM2-1.7B-Instruct gave 313.9 versus 322.3 tokens/s pooled (+2.7%).
All 60 sequences matched. The same 4 × 512 tail regression appeared
(9.00 to 10.36 ms). No vLLM comparison was made for this second model
in this experiment.

## Measured placement of BF16 views

The [worker and client replays](../replays/evidence/agent-mix/bf16-matrix/alternate/measured-views/README.md)
test optional load-time probes within the fixed cache grant. SmolLM2 warm
latency fell 0.96–6.02% while Qwen3 slowed at two lengths. Loading added
105–164 ms. The SmolLM2 service kept 21/32 baseline successes and sampled
at 4398 vs 4552 MiB. Decode gained 21.16–21.28%. Input gains of 8.68%
and 17.73% failed the two-order gate. The feature stays opt-in.

[Fresh service processes](../replays/evidence/agent-mix/bf16-matrix/alternate/view-restarts/README.md)
reused measurements under matching grants. Median worker load time fell
11.33% on Qwen3 and 7.53% on SmolLM2. The host drained and reaped resident
workers before exit across 56 starts. These are lifecycle checks.

[BF16 prefill timelines](../replays/evidence/agent-mix/bf16-matrix/alternate/prefill-timeline/README.md)
cover submission overlap, copy time, paired and four-way dispatch,
21,627 exact projection checks and 560 alternating service pairs.
[Constrained service comparisons](../replays/evidence/agent-mix/bf16-matrix/alternate/service-widths/README.md)
with vLLM passed both launch orders for Qwen3-0.6B at widths two and
four. SmolLM2-1.7B-Instruct missed the input gate at both widths. The
separate timing experiment did not justify a change to the projection
policy. The backend retains sparse timing samples across idle stages.

[Four-way SGLang 1.0.0 comparisons](../replays/evidence/agent-mix/bf16-matrix/alternate/sglang/README.md)
used stock native descriptors. Qwen3 missed the decode gain in one
order. SmolLM2 missed decode and exceeded the reference peak by 574
MiB. The same sets of 17 and 21 exact answers out of 32 passed.
An additional native storage check found a decode and memory benefit
from the smaller layout with a cost in prefill throughput.

[Cross-profile layout calibration](../replays/evidence/agent-mix/bf16-matrix/alternate/profile-layouts/README.md)
selected resident storage for one output token and single-copy with
attention views for 64 tokens in two rounds on both checkpoints.
The short SmolLM2 row-cache choice varied. Holdout token digests
matched across plans. Neither plan won both lengths. These timings
do not change the external comparison results.

## Streaming loads and shared BF16 storage accounting

The [SM120 replay](../replays/evidence/agent-mix/bf16-matrix/alternate/streaming/README.md)
shows lower first-delivery means on eight of twelve shapes, with four
increases under 0.7%. With optional views, SmolLM2 retained the same
21/32 successes. Decode gained 21.34–22.58% against vLLM, while isolated
input gained 2.46–4.35% and missed the gate. CPU inspection reported
identical storage costs on two checkpoints. The CUDA test checks the
actual encoded byte counts, including spills, against the CPU estimate.

## BF16 restoration and independent layout grants

The [single-copy comparison](../replays/evidence/agent-mix/bf16-matrix/alternate/panels/README.md)
on SmolLM2-1.7B-Instruct reduced warm first-delivery time by 1.08–4.14%
across 12 shapes. Both CUDA builds passed bit checks and scratch pressure
tests, including a restart before timing completed. The four-session
tests on Qwen3-0.6B and SmolLM2 checked automatic placement with explicit
prefill views below the first grant, at the first grant and at the last
affordable depth before switching profiles. On the SmolLM2 answer panel,
19 layers of optional views retained all 21 vLLM successes. Input gains
of 2.92% and 12.28% failed the two-order gate. Decode gained 20.00–21.16%.

## Shared terminal projection selection

The [BF16 four-session replay](../replays/evidence/agent-mix/bf16-matrix/alternate/terminal/README.md)
checks both process orders against vLLM with `--engine-target`. Qwen3-0.6B
cleared the point estimates for isolated input (+12.29–12.63%) and
decode (+20.15–22.07%). One input interval crossed the 10% threshold.
SmolLM2-1.7B-Instruct cleared decode (+19.88–20.97%) but missed input
(−0.23 to +0.22%). Both retained the same correct sets and used less
sampled peak memory. Cross-model acceptance remains open.

## Packed single-copy openings

The [four-session replay](../replays/evidence/agent-mix/bf16-matrix/alternate/README.md#packed-opening-within-the-two-span-workspace)
used the original 2048-row grant for mixed prompt lengths. Against vLLM
on Qwen3-0.6B, input throughput increased 8.23–9.13% and decode throughput
22.07–22.31%. MuxRT kept all 24 baseline successes and sampled at 1742 MiB
versus 2066–2068 MiB. The input target remains open. Waiting for a packed
forward pass raised mean first-token latency despite a lower P95.

## BF16 projection selection and relative memory use

The [818d25c9 paired replay](../replays/evidence/agent-mix/bf16-matrix/alternate/README.md)
compares Qwen3-0.6B with vLLM 0.35.0 in both orders on RTX 5060 Ti.
All runs retained the same 24 correct answers on 64 labeled tasks.
The resident profile improved isolated input throughput by 12.33–12.54%
and decode by 8.29–8.72%, with a 474 MiB higher sampled peak. The
single-copy profile with two-core placement improved input by 2.79–3.20%
and decode by 20.06–22.27%, with a 326 MiB lower sampled peak. Neither
configuration meets all targets. The replay includes raw reports and
separate irregular-length measurements for two models.

## Sharing paged KV across BF16 query tiles

The CUDA backend selects one, two or four contiguous 16-row query
tiles per block for 64-wide multi-head attention. Selection uses the
instance SM count and the number of full query tiles across heads.
One block stages a single page, while each warp keeps its own causal
boundary and original softmax order. Independent decode and callers
without a device profile retain one tile. No extra workspace is needed.

On an RTX 5060 Ti with 32 heads and shuffled 16-token pages, the median
CUDA event time for 512 queries fell from 56.23 to 39.85 microseconds.
For 1024 it fell from 201.22 to 121.09 microseconds. These are kernel
times. The [GPU test](../extensions/dense-cuda/tests/mha64.cu) compares
both shared schedules bitwise against the single-tile result with a
nonaligned prefix, incomplete tiles and untouched output guards.

For the service check, use `activity_trace.panel(model, 1)` and
`client_burst.streamed` on BF16 SmolLM2-1.7B-Instruct with inherited
CPU affinity. Run the old, new, new and old workers in separate
processes. Warm each with `cases[::3]` and replay the panel five times.
All 300 paired first tokens matched. Mean milliseconds until all
requests returned their first token across 30 bursts per shape were

| Width × input tokens | Previous | Shared KV |
|---|---:|---:|
| 1 × 128 | 11.537 | 11.537 |
| 4 × 128 | 39.574 | 39.432 |
| 1 × 512 | 38.710 | 38.132 |
| 4 × 512 | 147.576 | 146.119 |

The previous worker spent about 5.4 ms of a traced 148.2 ms four-way
512-token burst in this attention kernel and 128.4 ms in matrix
multiplication. These service measurements compare MuxRT revisions
only. They do not establish task accuracy or a baseline win.

## CUDA attention launch planning

The [rc27 device plan](../replays/evidence/agent-mix/cuda-policy/README.md)
uses compiled kernel occupancy, SM count and head geometry. All 100
attention outputs matched bitwise. Of 46 changed launches, 44 improved.
Qwen3-0.6B prompt throughput rose 10.33% over rc26 while decode fell
1.00%. All 1,536 native first-token predictions and 16 continuations
matched rc26. At equal KV token capacity both phase rates and one
accuracy panel trailed vLLM. Qwen3-4B prefill was unchanged within 0.1%.

## Packed RMS normalization for CUDA prefill

The [rc26 measurements](../replays/evidence/agent-mix/bf16-rounding/README.md)
cover widths 1024, 2048 and 2560. All 66 kernel comparisons were faster
and matched bitwise on RTX 5060 Ti. Qwen3-4B prompt throughput improved
0.72% over rc25 with all 16 continuations and 1,536 first-token predictions
unchanged. Decode moved by −0.04%. Separate rounding changes regressed
three development panels and remain outside the release.

## BF16 gate fusion and lossless vocabulary reads

On the [original Qwen3-4B checkpoint](../replays/evidence/agent-mix/bf16-gate/README.md),
rc25 improved prompt throughput by 2.52% and decode by 2.27% over rc24
on RTX 5060 Ti. All 16 continuations and 1,536 first-token predictions
matched prior corrected BF16 results. Decode led vLLM 0.35.0 by 4.04%.
Prefill and two accuracy panels fell short. A separate single-term
worker led on internal phase rates but lost the client first-token
comparison and two quality panels. Neither worker passes the combined
speed and accuracy check.

## BF16 register tiles and external sensitivity calibration

The [rc24 comparison](../replays/evidence/agent-mix/bf16-tile/README.md)
on RTX 5060 Ti improved original BF16 Qwen3-4B prompt throughput by
51.10% over rc22 while preserving all 16 continuations. All 112 kernel
cases matched bitwise. The release still trails vLLM on prefill.
The [sensitivity-selected artifact](../replays/evidence/agent-mix/sensitivity/README.md)
preserved five BF16 projections for 48.73 MiB above fitted W8. A separate
FP16 worker led vLLM by about 3.6% on both internal phase rates. Both
scored 154 on the second plain panel against the original BF16 count of
155. The selection reduced median calibration divergence while increasing
its mean. rc24 reproduced all 1,536 rc23 mixed first-token predictions.

## Selective BF16 projections in compressed W8 checkpoints

The [rc23 CUDA plugin and replay](../replays/evidence/agent-mix/bfprobe/README.md)
verified mixed projection storage against CPU FP64. Restoring the first
and last attention blocks on Qwen3-4B increased tensor bytes by about
50 MiB. The separate FP16 experiment measured 4,365 prompt and 87.24
decode tokens/s against 4,238 and 84.30 for vLLM on the same mixed
files. The phase boundaries and internal arithmetic differ. Both engines
scored 149 on the second plain panel versus 155 on original BF16.
rc23 also scored 149 and took 58.62 ms on the one-token client run.
The accuracy and release performance targets remain open.

## FP16 prefill and KV on a shared W8 artifact

The [Qwen3-4B experiment](../replays/evidence/agent-mix/half/README.md)
used a second externally fitted W8 artifact on RTX 5060 Ti. Against
vLLM 0.35.0 with the same files, paired client prompt throughput rose
4.15% and estimated decode rose 3.76%. Internal traces also favored
the experiment. The engines use different rounding at some operations.
They tied on both original panels (137 and 168) and both
holdout templates (148 and 183). The holdout uses the same 384 new
questions in both templates. Native BF16 scored 155 and 180 on them.
The plain floor fails by seven. The default release remains unchanged.

## Lossless vocabulary readout

The [rc22 replay](../replays/evidence/agent-mix/decode/README.md)
on RTX 5060 Ti measured 2,463 prompt and 88.84 decode tokens/s against
4,090 and 84.98 for vLLM. The experimental BF16 KV worker measured
4,457 and 88.84. Matched client timing also favored that experiment
by 7.17% on prompt throughput and 3.88% on estimated decode. The two
accuracy floors remain 136 and 168 out of 384. rc22 scored 135 and 168.
The experiment scored 135 and 167. Neither passes the combined gate.

## Fused gate and last-layer trimming

The [rc21 replay](../replays/evidence/agent-mix/fused-input/README.md)
on RTX 5060 Ti measured 2,451 prompt and 86.05 decode tokens/s.
The release matched all rc20 first-token predictions and the serial
and queued chunk-boundary controls. It still trails vLLM on prefill
and the plain accuracy panel. A separate BF16 KV experiment beat
vLLM by 3.89% on paired prompt throughput and 0.80% on wall output
throughput. Its estimated 0.66% decode advantage was absent from the
direct phase comparison. It missed both accuracy floors by one question.
The release excludes this experimental worker.

## BF16 paged prefill experiments

The [precision replay](../replays/evidence/agent-mix/precision/README.md)
separates KV storage from W8 projection arithmetic and attention.
The CUDA plugin's optional 16-query attention tile uses BF16 Tensor
Cores with FP32 softmax and accumulation. Correcting query and probability
rounding reduced maximum absolute error from 0.001405 to 0.00000223
on the shared FP32-query fixtures. The corrected experimental worker
measured 34.42 and 34.94 ms to first token versus 33.79 ms on vLLM.
It scored 135 and 167 against accuracy floors of 136 and 168.
The rc20 execution path remains unchanged.

## Per-instance W8 prefill tuning

The [rc20 replay](../replays/evidence/agent-mix/occupancy/README.md)
measured 2,382 prompt and 85.53 decode tokens/s on the RTX 5060 Ti.
First-token time fell from 62.36 ms on rc19 to 60.06 ms. Both releases
returned identical predictions for the two 384-question panels. The
plain panel still trails vLLM by one. The same precision and event
boundary differences apply. The observed speedup covers this GPU only.

## Grouped KV reads and W8 prefetch

The [rc19 replay](../replays/evidence/agent-mix/grouped-prefill/README.md)
on RTX 5060 Ti improved Qwen3-4B W8 prompt throughput by 8.2% over rc18
to 2,294 tokens/s. Decode measured 85.72 tokens/s. The same vLLM baseline
reached 4,145 and 84.99 respectively. Precision and timing differences
remain. The two 384-question panels reproduced prior MuxRT answers,
including the one-question plain deficit. The joint target remains open.

## Separate prefill and decode measurements

The [rc18 replay](../replays/evidence/agent-mix/tiles/README.md) on an
RTX 5060 Ti measured 2,120 prompt and 85.78 decode tokens/s against
4,145 and 84.99 on vLLM 0.35.0 with identical Qwen3-4B W8 weights.
Overall output reached 79.74 versus 82.46 tokens/s. KV precision and
event boundaries differ. The small decode lead remains provisional.
Both 384-question panels preserved rc16 predictions. The plain panel
trailed vLLM by one correct answer. The strict joint goal remains open.

## Asynchronous channel W8 prefill

The [rc17 replay](../replays/evidence/agent-mix/channel-prefill/README.md)
reproduced all 384 prefixed answers and all three 1,024-token panels.
One-token requests fell from 166.52 to 96.71 ms. Single-model throughput
reached 89.0% of vLLM. Against concurrent vLLM and faster-whisper,
speech P99 fell 63.8% while chat throughput fell 11.6% and peak GPU
memory rose 5.5%. The 95% single-model goal and the mixed throughput
and memory goals remain open.

## Shared packed Qwen3-4B W8 checkpoint

The [rc16 single-GPU replay](../replays/evidence/agent-mix/channel/README.md)
compared the same compressed-tensors checkpoint on both engines. MuxRT
reached 67.88 tok/s versus 82.42 on vLLM 0.35.0 (82.36%, below 95%).
A separate one-token pass accounted for about 81% of the latency gap.
On a prefixed 384-item MMLU-Pro subset, MuxRT W8 matched 364 BF16 answers
and 378 vLLM W8 answers. Both MuxRT variants scored 168/384. General
quality parity and the full mixed external comparison remain open.

## Qwen3 row-scaled INT8 artifacts

The [rc15 native comparison](../replays/evidence/agent-mix/w8/README.md)
measured 44.04 to 64.14 chat tokens/s alongside Whisper-tiny. Four-model
sampled peak memory fell from 12,394 to 8,906 MiB when only Qwen3-4B
changed precision. Both checkpoints passed ten short questions. Five of
16 long generations matched across precisions. Broader quality and
external engine comparisons remain open.

## Priority handoff during dense prefill

The [rc14 replay](../replays/evidence/agent-mix/handoff/README.md)
compared the optional scheduler hint on and off at the default prompt
limit. Periodic speech P99 fell from 55.56 to 42.94 ms with 0.3% lower
chat throughput and unchanged sampled peak memory. In a separate
controlled test, prioritizing speech raised mean chat first-token
latency from 94.08 to 111.62 ms. Both comparisons are internal.

## Session prefill limit

The [rc13 replay](../replays/evidence/agent-mix/prefill/README.md)
observed speech dispatch between prompt turns in 45 of 45 split cases
at a 64-token cap. Periodic speech P99 fell from 85.27 to 52.83 ms,
with 1.6% lower chat throughput. Under controlled overlap mean time to
the first token rose from 94.1 to 134.1 ms. The cap remains optional.
All three text models matched the isolated panel, including batch width
two. The Omni joint prompt matched its reference after three prompt turns.

## Qwen3-4B generation with concurrent Whisper-tiny requests

In [three resident trial pairs](../replays/evidence/agent-mix/dual/README.md)
on rc12, speech P99 at 300 ms intervals was 94.24 ms against 222.69 ms
for vLLM plus faster-whisper. Chat throughput was 43.62 versus 45.83
tokens/s and sampled memory was 8,996 versus 8,688 MiB. Both engines
matched their own isolated outputs. Eight of sixteen text sequences
matched across engines. Four-model qualification remains open.

## Referencing stable local data

The [rc12 storage comparison](../replays/evidence/agent-mix/storage/README.md)
on ext4 reduced additional store size from 20.59 GiB to 10.19 MiB for
six packages. Three rotations matched all baseline responses and grants.
The first Omni request took longer with references in this sample.
Copy remains the default. A separate Qwen3-0.6B arithmetic check failed
in both storage modes and the FP32 Transformers reference.

## Preparing releases before inference

The [rc11 six-plan replay](../replays/evidence/agent-mix/preparation/README.md)
spent 110.71 s populating an empty store. All four subsequent service runs
reproduced the rc10 outputs and residency states. Five models were ready
in 4.76–5.17 s from a saved catalog and 12.96–14.13 s from the deployment.
First Omni latency ranged from 2.75 to 19.71 s. The [prepare command](deployment.md#在接收请求前准备模型文件)
is optional and leaves prewarming under deployment control.

## CUDA weight loading and service re-entry

The [rc10 replay](../replays/evidence/agent-mix/loading/README.md)
matched reference tokens on 24 worker loads. Median disk load time fell
by 59.8% for Qwen3-4B and 58.2% for Omni against rc9. The first Omni
request took 41.31 s with an empty artifact store and 4.21 s with the
store populated. Both runs reproduced all twelve outputs and residency
states. External engine comparisons remain open.

## Single-GPU idle retirement

The [rc9 rotation](../replays/evidence/agent-mix/residency/README.md)
prewarmed five models, admitted Omni by retiring two idle text workers
and restored the original working set. All six output pairs matched.
The first Omni request took 5.50 seconds and the second took 0.36 seconds.
The [deployment switch](deployment.md) defaults to retaining fixed workers.
Only idle instances were unloaded. Active sessions retained their grants.

## Native CUDA memory planning

[Capacity replay and seven-model checks](../replays/evidence/agent-mix/capacity/README.md)
show a sampled peak of 12,394 MiB after sizing the fixed grants. This saves
2,112 MiB against the earlier 14,506 MiB. Both independent and shared
controllers benefit. Maximum-context outputs matched for all three dense models.

## Four-model CUDA scheduling

The [paired replay](../replays/evidence/agent-mix/README.md) validates
825 timed requests across five configurations. Relative to four independent
MuxRT controllers, grouping SD blocks reduced speech P99 by 43.2% while
maximum chat latency increased 8.9%. Both runs peaked at 14,506 MiB.
See the [execution audit](native-execution-boundaries.md) for grant ownership
and the remaining residency and saturation tests.

## Current native release qualification

[Registry probes](../replays/evidence/sglang/README.md) could not resolve the
current Omni and SD 1.5 checkpoints on their designated native backends.

Pending the [required comparisons](native-comparison.md) against
SGLang-Omni and SGLang Diffusion. Only Whisper currently clears the
10% speed threshold against its designated baseline.

## Historical native comparison on RTX 5060 Ti 16 GB

The installed seven-checkpoint distribution passed the four workload
checks with arithmetic reasoning enabled for the two Qwen3 calculations.
Default direct replies failed both number-only instructions. Omni against Transformers and
Whisper against faster-whisper cleared the 10% resident latency threshold. Qwen3 and SD 1.5
trailed their baselines. Two three-model service panels passed on one GPU.
[Results, earlier failures, commands and raw pairs](../replays/evidence/native-comparison/README.md)

## Native 512 × 512 text-to-image

The installed SD 1.5 worker passed the three image comparisons and the
per-step scheduler trace check. Resident latency was 3.022 seconds against
1.288 seconds for Diffusers. This workload fails the speed gate.
[Measurements and reproduction](../replays/evidence/sd15/README.md)

## Native multimodal and image diffusion plugins

The extracted archive ran Qwen2.5-Omni-3B Thinker and Google DDPM CIFAR-10
together on one RTX 5060 Ti. The Thinker handled images, audio and both
together. Image synthesis used 1, 8 and 50 scheduler steps with maximum
RGB byte error of one against Diffusers. [Scope and timings](../replays/evidence/native-modal/README.md)

## Three native checkpoints on one NVIDIA GPU

The on-demand workload completed 83.8%, 67.8% and 20.0% sooner than vLLM
on SmolLM2-135M-Instruct, Qwen3-0.6B and Qwen3-4B respectively. All three
still trailed vLLM in resident throughput. The shared scheduler matched
all 3,072 isolated output tokens with all three models resident on a single
16 GiB RTX 5060 Ti. [Reproduction and per-model measurements](../replays/evidence/native-multi/README.md)

## Earlier on-demand and resident performance against vLLM

On an RTX 5060 Ti with stock Qwen3-0.6B, a fresh MuxRT process completed 16 sequential 64-token requests in 6.49 s versus 15.15 s for vLLM 0.35.0. Resident throughput was lower at 180 versus 280 tokens/s. [Protocol, raw outputs and independent numerical checks](../replays/evidence/native-stock/README.md)

## Native stock checkpoints

The standalone archive ran three unmodified BF16 checkpoints through two removable profiles. The shared service reproduced 1,024 serial output tokens in batches. Seven of 16 continuations also matched the historical backend exactly. [Independent CPU checks and comparison](../replays/evidence/native-checkpoint/README.md)

## Lightweight runtime qualification

The standalone SDK, isolated CUDA deployment, plugin trimming, operator replacement and worker ownership checks passed. The native generation example matched dense decoding. Four concurrent model outputs and 160 denoiser responses matched serial execution. [Test coverage, scope and reproduction](../replays/evidence/native-minimal/refactor.md)

## Native local deployment and instance batch proposals

An independent Rust selector forms compatible prefixes using worker-supplied next-step work. Machine control admits prefixes within deadline and memory limits. The service replay checks oversized rows through a real worker. The native SDK and service ran a local CUDA package under restricted file access with both scalar projection providers. [Install sizes, dependency list, first-response times and memory samples](../replays/evidence/native-minimal/README.md).

## Confirmed plugin bindings and decoder memory lifetime

The Python worker publishes only confirmed stage bindings and the selected result encoder in its activation receipt. On 14 fixed 8B prompts, median live CUDA pool growth after the first verification fell from 15.21 to 12.31 MiB. Median request peak remained 38.29 MiB. Six service panels matched 388 reference outputs and reached two of twelve historical throughput maxima. Four-model GPU contention, worker replacement, Omni and diffusion with speech were replayed. A physical NPU ran the same denoiser through the service and offline SDK. [Binding ownership, measurements and historical comparisons](../replays/evidence/stage-composition/plugin-boundaries/draft-feature-lifetime/README.md)

## Ordinary admission on occupied compute queues

With 64 eligible profiles, an occupied-queue poll fell from 6.39 to 5.39 µs and a dispatch with half of the profiles blocked fell from 7.31 to 6.94 µs. The final four-model GPU crossover also compared a package-local prefill handoff. Embedding P95 fell from 12.07 to 10.09 ms and decision P95 from 12.37 to 9.92 ms. Active generation throughput went from 363.52 to 362.63 tokens/s. The experimental handoff remains optional. On the established language deployments all 388 output sequences matched and one of twelve metrics reached its historical high. Physical GPU and NPU execution, overlapping diffusion and speech, Omni inputs and fixed-grant ownership after worker replacement were rechecked. [Measurements, model bindings and release receipts](../replays/evidence/stage-composition/owner-routing/occupied-profiles/README.md)

## Per-pass scheduling cost and session-owned draft state

With 64 compatible profiles, one scheduling poll evaluated 64 costs and took 6.64 µs, compared with 816 evaluations and 15.00 µs in the control. Both selected the same plan. In a separate real GPU measurement, a two-token request using the DSpark prefix verifier reduced median incremental prefill peak from 38.29 to 19.16 MiB under the same fixed grant. The six frozen language panels matched all 388 reference sequences. The strict historical throughput gate remains open. [Paired runs, device measurements and workload qualification](../replays/evidence/stage-composition/plugin-boundaries/session-anchors/README.md)

## Independent placements and target-only verification

Two 8B deployment profiles reused one local release snapshot and produced the same normalized catalog as independent reads. The warm catalog comparison took 3.01 seconds before and 1.53 seconds after the change. On the frozen two-token cases the bound prefix verifier reduced median 8B request latency from 86.18 to 80.27 ms with identical tokens. The original short and long service panels and the cross-family results are recorded separately. [Controls, device receipts and frozen workloads](../replays/evidence/stage-composition/plugin-boundaries/target-only-tail/README.md)

## Worker-local verification and cache ownership

CUDA page allocation and cross-stream reuse now live in the CUDA backend. Speculative proposal indexing lives in the decoding plugin. Existing ABI imports retain the same objects. A four-start hardware regression also verifies that changing an installed verifier behind a stable ABI import triggers a new fixed-grant profile. All 388 frozen generation sequences matched in the verifier qualification. The final six-panel run reached zero of twelve historical throughput records. [Device measurements, throughput and reproduction](../replays/evidence/stage-composition/plugin-boundaries/verification-helpers/README.md)

## Stage-local memory providers and placement

A split ASR release bound an installed buffer provider through the regular package, plan and worker interfaces. An incompatible forward was rejected during placement. SDK and service reproduced the transcription. Interleaved sessions and cancellation preserved device state. The isolated handoff saved 6 microseconds at the median. Under four-model contention, speech P95 changed from 37.69 to 35.57 ms and generation P95 from 370.79 to 371.12 ms. Both arms met every speech deadline. Retention stays opt-in. Six unchanged language panels reproduced all 388 outputs and fell short of their twelve historical rate records. [Bindings, measurements and reproducible commands](../replays/evidence/stage-composition/plugin-boundaries/deferred-snapshots/README.md)

The local planner now rejects mistyped device lists, non-boolean optional slots, unknown stage declaration fields and empty bound identifiers before publishing the plan. Other valid profiles of the same release remain selectable. A regression exercises both automatic selection and a request for the invalid profile. Catalog regression

## Machine-wide hard-deadline wakeups

With 512 queued requests and one hard deadline, the scheduler's wake and expiry poll fell from 2.26 µs to 0.096 µs. A 256-request CPU service drain with one hard deadline took 21.55 and 21.59 ms. On the four-model GPU crossover, pooled decision P95 went from 14.00 to 12.18 ms and active generation throughput went from 361.89 to 361.20 tok/s. All 388 frozen generation sequences matched. The candidate reached zero of twelve language records and its final mixed run reached zero of five records. [Measurements, timer ownership and hardware receipts](../replays/evidence/stage-composition/owner-routing/deadline-wake/README.md)

## One installed turn provider across model stages and devices

An optional worker-local provider grouped committed CUDA steps and preserved individual resource receipts on Intel NPU. On one GPU, 48 image requests completed alongside streaming ASR in 2.26 s versus 2.45 s, using 152 versus 576 denoising dispatches. The Omni text stage matched its reference tokens with the same provider. Six independent language panels matched all 388 sequences and reached one of twelve historical throughput records. The last four-role GPU run reached zero of five historical records. [Bindings, timings, controls and reproduction](../replays/evidence/stage-composition/plugin-boundaries/committed-turns/README.md)

## Stage placement and request-owned prefill handoff

Stage placement now rejects ill-typed contracts within the affected profile. Across 158 local target profiles, valid plugin launch options matched the preceding planner. Four CUDA models shared the same GPU while an optional 0.8B prefill provider retained request-local normalization state. Decision P95 went from 10.49 to 8.28 ms and generation P95 from 369.22 to 370.83 ms. All 388 standard language outputs matched, with 0/12 historical throughput records reached. [Layer boundaries, hardware measurements and reproduction](../replays/evidence/stage-composition/plugin-boundaries/prefill-signal/README.md)

## Batch selection alongside deadline traffic

A candidate reduced median single-row batch selection from 20.00 to 0.67 microseconds with 64 unrelated timed requests. Four-model end-to-end P95 increased in all four roles and the default was restored. The candidate matched 388 language outputs and reached 0/12 historical speeds. Separate language diagnostics measured 98.88–99.43% of client time inside worker callbacks on 18 traced short-panel requests. [Crossovers, device receipts and interval measurements](../replays/evidence/stage-composition/owner-routing/batch-forecasts/README.md)

## Admission cost for queued model sessions

With 64 bound sessions waiting on one occupied device, the median admission poll fell from 4.49 to 3.27 microseconds. Separate GPU service runs checked generation, ASR, embedding and decision requests under fixed grants. The six language panels matched 388 outputs and reached 0/12 historical rates. [Host timings, shared GPU results and restart evidence](../replays/evidence/stage-composition/owner-routing/continuation-ranking/README.md)

## Stage validation at instance launch

Raw instance loaders reject incompatible memory backing and undeclared startup probes before spawning a worker. Profile lookup and calibration check the same stage contract. On CUDA the service and SDK selected a compatible release and returned the same 12 reference tokens. On Intel NPU a CPU replica completed the foreground request. All 388 frozen language sequences matched, with 4/12 historical rates reached. [Contract regressions, device receipts and shared-GPU timings](../replays/evidence/stage-composition/plugin-boundaries/instance-launch-contract/README.md)

## Optional ASR feature handoff

A package-selected encoder yielded to an admitted CUDA peer after extracting log-mel features. The control yielded after input convolution. Both matched 73 frozen speech outputs. Across four starts per arm with four models sharing a GPU, audio P95 changed from 35.95 to 35.11 ms and decision P95 from 10.76 to 11.97 ms. The candidate remains an optional benchmark profile. [Session fidelity, device handoff and service comparisons](../replays/evidence/stage-composition/plugin-boundaries/asr-feature-handoff/README.md)

## Measured scheduling across device queues

With BGE queued ahead of a two-class CUDA decision probe, optional measured ordering dispatched the shorter decision first in 64/64 trials on one GPU and 64/64 with an independent CPU peer. Default interactive ordering kept submission order in both cases. With four workloads sharing the GPU, decision P95 rose from 8.93 to 10.84 ms and embedding P95 rose from 11.71 to 13.55 ms. The default remains interactive. All 388 frozen language outputs matched. The measured policy reached 0/12 historical language rates and its last mixed run reached 0/5 historical records. [Queue timings, model outputs and device receipts](../replays/evidence/stage-composition/owner-routing/measured-opens/README.md)

## Deploying multiple profiles of one release

Local and indexed deployments loaded two encoder profiles with independent session caps, workers and fixed grants. A one-second audio input transferred 64,000 bytes under the compact profile. Pooled decision P95 on the four-model replay changed from 12.23 to 10.80 ms, and generation P95 changed from 368.46 to 370.57 ms. [Placement, output fidelity and shared GPU measurements](../replays/evidence/stage-composition/owner-routing/encoder-window-profiles/README.md)

## Session capacity and width-one dispatch

With 512 unrelated queued jobs and a two-session cap, cold-replica handoff selection took 177 ns and the width-one batch check took 64 ns. The four-model GPU crossover reproduced the reference outputs, with different latency changes across roles. Six language panels matched 388 outputs and reached 0/12 historical rates. [Controlled cost, arrival ordering and device replays](../replays/evidence/stage-composition/owner-routing/session-capacity/README.md)

## Foreground handoff as replicas activate

With two launches outstanding, the first confirmed cooperative owner gave up its turn after one of eight controlled units. The later owner completed all eight of its units without an obsolete interruption. The standalone arrival-only API retained its original selection semantics. A real Intel NPU and CPU replica, CUDA diffusion, an opaque pruned INT8 model, a replacement CUDA worker, and Omni stage execution passed their reference checks. On the four-model CUDA replay, pooled decision P95 changed from 12.66 to 12.01 ms. All 388 language requests matched, with 0/12 rates meeting earlier highs. [Evidence, queue timelines and reproduction](../replays/evidence/stage-composition/owner-routing/activation-handoff/README.md)

## Device placement and foreground handoff across replicas

The catalog binds only eligible queues and applies CUDA profiling overrides by physical pool. The instance reports its negotiated execution mode to machine control. With two busy replicas, an urgent request reached a safe point after one of eight background units on both the controlled service and an Intel NPU plus CPU setup. The controlled median fell from 33.27 to 4.54 ms with both replicas loaded. The four-model GPU replay met its speech deadline, while decision P95 increased from 10.35 to 11.27 ms. Six frozen generation panels matched all 388 sequences. The twelve historical language rate records and five mixed-service records remain open. [Measurements and reproduction](../replays/evidence/stage-composition/owner-routing/terminal-handoff/README.md)

## Session ownership across a worker batch

The worker closes completed rows before sampling surviving model state. The scheduler applies the full receipt before advertising capacity. Streaming input boundaries keep their sessions live. CUDA diffusion, native CUDA, Intel NPU and Omni stage execution passed. All 388 frozen generation outputs matched. The twelve language throughput maxima and five mixed-workload records remain open. [Measurements, fixtures and hardware receipts](../replays/evidence/stage-composition/plugin-boundaries/batch-session-ownership/README.md)

## Turn budgets across fixed-capacity replicas

On CUDA a worker completed nine units in two turns under a 1,024 MiB grant while a CPU replica handled the urgent request. The previous controller required nine turns. With 512 plans the mean time to calculate a budget for a model-named peer fell from 8.96 to 4.08 µs. The Intel NPU and Omni tests reproduced their reference outputs. All 388 language responses matched, with the twelve language and five mixed-workload records still open. [Grants, digital outputs and latency comparisons](../replays/evidence/stage-composition/owner-routing/fixed-turn-capacity/README.md)

## Startup of opaque model packages

A CUDA package offering only a single forward completed profiling, fixed admission and inference with the same negotiated protocol. Both the service and the standalone SDK use host-verified startup receipts. Six language panels matched 388 frozen outputs and reached two of twelve historical throughput highs. Four models sharing a GPU met all six audio deadlines and reached none of the five mixed-workload records. [Startup checks, hardware measurements and performance comparisons](../replays/evidence/stage-composition/plugin-boundaries/terminal-profiling/README.md)

## Independently installed stage providers

The service and offline SDK bound a shared installed callable to two slots. A CUDA worker remeasured an updated provider at 64 MiB for an unchanged model release. BGE used the installed tokenizer stage alongside generation, ASR and decision workloads. The Intel NPU denoiser reproduced its prior outputs. On six frozen language panels the final controller matched all 388 sequences and reached 0 of 12 prior throughput highs. The optional Qwen prefill graph improved generation throughput in the mixed replay while decision and speech P95 increased. It remains experimental. [Architecture, receipts and timing comparisons](../replays/evidence/stage-composition/plugin-boundaries/installed-stage-exports/README.md)

## Stage handles, device memory providers and cooperative turns

A release can bind one lazy callable to several stages within an activation. The offline SDK and service both verified handle reuse. The host selected an external CUDA memory provider, remeasured a 64 MiB change and preserved the model output. An Intel NPU diffusion package returned identical service and SDK results. The final GPU controller reproduced all 388 frozen language responses and reached 0 of 12 historical rate records. The four-role workload also preserved outputs, fixed grants and cancellation behavior. [Layer boundaries, qualification and timings](../replays/evidence/stage-composition/plugin-boundaries/worker-devices/README.md)

## Deadline budgets and fixed fallback admission

With 512 deployment plans, the median host cost of computing a turn budget fell from 12.445 to 0.325 µs for a pinned competitor and from 3.903 to 0.176 µs for a bound stream. An Intel NPU service returned a 45 MiB shortfall after one release failed its digest check, while its healthy denoiser retained its grant. A package-owned position table shortened the first safe prefill boundary across two CUDA prompt lengths. All 388 frozen language sequences matched. The historical language and mixed-service rate targets remain open. [Hardware runs, costs and package replays](../replays/evidence/stage-composition/owner-routing/deadline-budgets/README.md)

## Package-defined plugin readiness and instance activation

The service and offline SDK share instance activation for stage binding, startup probes and fixed backing. An Intel NPU denoiser completed two additional cases. A failing sibling released its grant while the healthy instance continued serving. The final GPU executable reproduced all 388 frozen responses and reached four of twelve historical language rates. The four-model service also preserved reference outputs and fixed grants, with five contention records still open. [Hardware results, controls and traces](../replays/evidence/stage-composition/plugin-boundaries/probe-cases/README.md)

## Memory-aware yield routing and package-selected encoder handoffs

An idle replica suppresses a cooperative yield only when it can admit the incoming work. CUDA and host-domain service tests exercised the one-MiB threshold. A Whisper release can expose multiple encoder boundaries and skip polling fences on a detached worker. The release carries its measured pool partition through both local and cloud resolution. GPU decisions at controlled arrival offsets had lower p95. The matched four-task and six language throughput gates remain open. [Hardware, corpus, scheduler and fidelity measurements](../replays/evidence/stage-composition/plugin-boundaries/encoder-handoff-grants/README.md)

## Publish complete worker activations

Python workers now publish the model runner, its selected plugin hooks and its load receipt together. Failed replacements preserve the previous activation. Public-service, offline SDK, GPU and NPU results cover independent packages, Omni stages and cooperative session output recovery. [Hardware, frozen-workload comparisons and reproduction](../replays/evidence/stage-composition/worker-pipe/activation-frames/README.md)

## Release-selected encoder shapes and memory sampler identity

Two shape providers ran through the GPU service and offline SDK. The exact-shape policy matched all nine control responses. Smallest-cover reduced isolated short-request latency with small changes in floating-point values. A failed graph activation preserved its sibling's PID and grant. Replacing the managed worker's CUDA sampler invalidated the stale peak observation. Six frozen language panels reproduced all 388 token sequences. The twelve language rate records and five mixed-workload records remained open on this run. [Traces, measurements and reproduction](../replays/evidence/stage-composition/plugin-boundaries/encoder-shapes/README.md)

## Ready routes and model-owned handoffs

Release preparation and fixed admission determine whether an independent worker can run an urgent request. Device binding preserves each candidate's configuration and verified artifacts. Qualification includes simultaneous GPU and NPU residency, two release preparations, four concurrent socket clients, interleaved GPU model sessions and six frozen language panels. All 388 language outputs matched. The current controller reached two of twelve historical language throughput records and none of five contention records. [Hardware, timings and open performance gates](../replays/evidence/stage-composition/plugin-boundaries/ready-routes/README.md)

## Stage provider placement and memory backing

Local and indexed deployment select providers against the instance backing protocol before worker launch. The service and offline SDK reproduced the same frozen Qwen tokens through an automatically selected fixed CUDA release. A physical NPU denoiser ran through built-in and external queues. The six-panel replay matched all 388 frozen requests and reached four of twelve historical throughput records. The four-model replay retained its fixed grants and passed the speech deadline, with all five historical contention records still open. [Measurements, build identities and reproduction](../replays/evidence/stage-composition/plugin-boundaries/memory-backings/README.md)

## Package-selected streaming input turns

Each runner can opt into one worker command for an input and its next granted step. Service and offline SDK verification covers retries, terminal failures, late replies, recovery across opposite input protocols and a timed peer. On one GPU, unchanged and opted-in speech packages ran alongside generation, embedding and decisions under the same four grants. All 388 frozen language requests matched, with 0 of twelve rates reaching the preceding archive highs. [Costs by input size, queue attribution and package experiments](../replays/evidence/stage-composition/worker-pipe/stream-turn/README.md)

## Matched plugin activations and fixed-grant scheduling

An active Python model retains its live sessions until completion or cancellation. The 16-model CPU dispatch benchmark reduced median warm request cost from 1.906 to 1.712 µs. With pinned deployment identities, six GPU panels reproduced all 388 frozen language requests and reached 5 of twelve prior throughput highs. Two four-model starts preserved the expected outputs and grants, with all five historical performance targets still open. The same qualification covers an opaque pruned model, speech, Omni, diffusion, worker replacement and physical NPU inference through the SDK and service. [Measurements and replay instructions](../replays/evidence/stage-composition/plugin-boundaries/fixed-domain-admission/README.md)

## Speech decoder and shared embedding input providers

Whisper now qualifies an independently selected token-sequence provider, including startup under a fixed grant, reentry after cancellation and an overlapping utterance. BGE can bind the same release tokenizer for ordinary inference and batches without a row-turn plugin. The installed four-task replay clears three of five historical records. Embedding and decision P95 remain open. [Hardware results and remaining gaps](../replays/evidence/stage-composition/plugin-boundaries/speech-token-stage/README.md)

## Stage provider readiness and mixed-device qualification

The final GPU controller reproduced all 388 frozen generation requests. All twelve matched throughput records cleared their previous highs. With four tasks sharing a GPU, the interactive prefill provider met two of five historical records on a fresh start. The same qualification covers worker replacement, NPU diffusion, multimodal inference and isolated session state. [Measurements and remaining gaps](../replays/evidence/stage-composition/plugin-boundaries/provider-readiness/README.md)

## Execution layers and physical memory domains

The CUDA device provider selects the physical allocation domain for profiling and instance startup. A real GPU queue alias was exercised through both public entry points. Worker-local verification helpers are shared by the optional decoding plugins. The qualification includes frozen language requests, a four-task scheduling replay, NPU diffusion and multimodal Thinker outputs. [Results and performance gaps](../replays/evidence/stage-composition/plugin-boundaries/physical-pools/README.md) · [Layer ownership](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/repository-layout.md#execution-layers)

## First cooperative turn

The service and SDK can send the first granted step with the session input. A timed competitor kept the separate open and tick commands. Late replies from a crashed worker could not advance a replacement on either protocol. Four starts per arm on a lightweight three-step package reduced median submission-to-first-step time from 33.10 to 23.61 µs. All 388 frozen language requests matched, and five of twelve rates reached their preceding highs. The mixed replay retained output and fixed grants. Speech P95 fell from 55.40 to 54.50 ms while embedding and decision P95 rose to 15.06 and 13.43 ms. [Raw measurements, crossover and device qualification](../replays/evidence/stage-composition/worker-pipe/first-cooperative-turn/README.md)

## Package planning and interleaved prefill

Two packages with opposite device placements invoked only their selected queue binders. A 0.8B package bound prefill and recurrent verification independently on one worker. Three interleaved requests reproduced 50 uninterrupted-prefill tensors each. In a four-model CUDA replay, speech P95 measured 75.37 ms with whole prefill and 50.81 ms with the bound provider at the same fixed grants. Each arm had twelve arrivals per role. Across six frozen language panels all 388 outputs matched and one of twelve rates reached its historical high. The qualification includes an opaque GPU diffusion forward, a stepped variant and an external Intel NPU provider through the service and offline SDK. [Qualification and raw results](../replays/evidence/stage-composition/plugin-boundaries/resumable-prefill/README.md)

## Release-local stages in language and speech packages

The CUDA service loaded a DSpark package with independently selected verifier attention and request-local draft storage, and a package-owned Whisper worker with a separately imported decoder turn. All 388 language requests matched their frozen outputs. Four of twelve throughput metrics exceeded the preceding peaks, all on the 8B panels. Seven speech inputs and a paired four-model replay preserved output and fixed grants. Modifying an external device context triggered a fresh memory measurement on the next start. [Language and speech qualification](../replays/evidence/stage-composition/plugin-boundaries/staged-models/README.md) · [Device profiling receipts](../replays/evidence/stage-composition/plugin-boundaries/device-context-profile.json)

## Deployment catalog lookup and live routing

A serial crossover compared three-step requests with one, 128 and 512 catalog entries and one warm worker. With 512 plans the median time to the first model step fell from 67.71 to 38.48 µs. With one plan it measured 32.67 and 33.58 µs. Four concurrent CUDA models reproduced their reference outputs and retained their fixed grants. All 388 frozen language requests matched, with all twelve final throughput rates below their matched historical peaks. The qualification also covers native NPU execution, an incompatible registry update, worker replacement, pruned INT8, Omni and image diffusion. [Results and receipts](../replays/evidence/stage-composition/owner-routing/catalog-selectors/README.md)

## Cross-stage compatibility and mixed-model scheduling

A release can require another stage to provide a compatible input or execution contract. A cold HTTP deployment exercised both a compatible package and an update missing a required slot. The local SDK and service returned identical embedding results. In the staggered replay, median decision latency decreased from 4.09 to 3.64 ms. In the simultaneous four-model replay, decision P95 decreased from 14.43 to 12.03 ms while its median increased from 3.02 to 6.76 ms. All 388 frozen language requests reproduced their tokens. The twelve pooled rates were below their historical peaks on this start. [Full replay and archived receipts](../replays/evidence/stage-composition/mixed/embedding-row-turns/prepared-inputs/README.md)

## Plugin composition and fixed device receipts

The same external projection package ran through the SDK and service with default weights, with a stage-selected operator, and with an additional outer adapter in both cases. A model modifying its input configuration and device context could not replace the worker's fixed allocation receipt. A physical Intel NPU denoiser returned the same result through both entry points. The CUDA single-call crossover, concurrent ASR/embedding/generation/decision replay, Omni text responses, DDIM image checksums and per-panel language throughput are recorded separately. [Release qualification](../replays/evidence/stage-composition/worker-pipe/terminal-forward/README.md) · [Layer and ownership diagram](multi-model-execution.md#from-a-deployment-to-a-running-request)

## Native cloud deployment on CUDA and Intel NPU

The Rust release selector and the fixed native worker path passed a cold HTTP install, concurrent GPU and NPU residency, refusal of a competing GPU grant, explicit unload and disconnected SDK restarts. The optional Transformers worker also reproduced the previous 12-token output on a separate host run. See the [runtime dependencies and replay](cloud-releases.md) and [measured results](../replays/evidence/native-cloud-deployment.json).


仓库从 `06ace2b` 独立建立。下表按桌面定稿的需求组织，提交号可以直接用于 `git show <提交号>`。完整顺序用 `git log --reverse --oneline` 查看。源码、真机结果和硬件协议测试分别保留，以便后续迭代单独复测发生变化的模块。

## MuxRT 命名迁移验证

在同一块 GPU 上，新生成的 Qwen3.5-4B 剪枝 W8 清单通过 `muxrt` 运行，原部署清单通过旧命令运行。两次使用同一条请求，生成文本与 12 个 token ID 逐项一致。另用 MuxRT 启动一个 GPU 上的 BGE 实例和两个 Intel NPU 上的 MNIST 实例，完成 36 个混合请求。NPU 总额度差 1 MiB 时第二个实例被拒绝，第一个实例继续返回参考结果。[GPU 输出、设备分配与 NPU 回执](../replays/evidence/muxrt-rename.json)

## 固定额度与串行预启动

RTX 5060 Ti 上的 BGE 实例预约 1824 MiB 显存和 1088 MiB 主存。就绪时 CUDA 私有池已兑现 1504 MiB，边界预热处理 32 条各长 512 token 的输入。Intel NPU 上的两个实例使用同一份 MNIST-12 图，各预约 113 MiB 共享主存。三份并发启动请求的加载区间互不重叠。就绪后完成 36 个混合请求。NPU 的每次结果均与已知参考逐项核对。[启动时间线、设备回执与结果](../replays/evidence/intel-npu/fixed-residency.json)

只给两个 NPU 实例合计 225 MiB 时，第二个缺 1 MiB。共享服务和独立 SDK 都拒绝启动，第一个实例继续返回正确结果。把上限设为 226 MiB，第二个 SDK 实例成功；保持原服务的 225 MiB 上限，显式卸载第一个实例后也能启动第二个。当两个 SDK 同时争用唯一一份 113 MiB 额度时，恰有一个获准。GPU 上也验证了第二个 SDK 缺 1 MiB 的拒绝路径。复测脚本

同一块 GPU 上，Qwen、Kev、Whisper、BGE 分别通过生成、决策、语音识别、嵌入任务的固定额度回放。覆盖范围以报告中的执行计划、输入和并发配置为准。[四模型完整回放，gzip JSON](../replays/evidence/small-gpu/fixed-four-models.json.gz)

## 首版交付与复测

按[当前需求基线](requirements.md)，首版只验收单张 NVIDIA CUDA GPU 上的推理和同卡多模型调度。以下历史回放覆盖生成、决策、ASR、嵌入，也记录了 Intel NPU 和跨设备实验。模型包定义代码、权重和执行能力。仓库外模型以自定义启动器在 SDK 和服务得到相同结果，精简安装验证了 CLI、SDK、共享服务三个入口。[模型包](../replays/evidence/small-gpu/release-packages.json) · [自定义启动器](../replays/evidence/small-gpu/external-profile-identity.json) · [GPU/NPU 并发及故障隔离](../replays/evidence/intel-npu/release-gpu-npu.json)

以下三轮串行回放使用相同的到达计划、音频、参考输出和资源上限。输入窗口为 110 秒，每轮有 341 个普通请求、10 个时限为 250 ms 的决策请求和 10 个取消请求。普通请求全部完成，通过参考输出对照。显存与主存的调度账本峰值分别为 7170 和 7200 MiB。

| 同一负载 | 限时命中 | 普通决策 P95（计划到达至完成） | 窗口内后台生成 | 排空耗时 |
|---|---:|---:|---:|---:|
| [修复前](../replays/evidence/small-gpu/deadline-tiers/admission-observed-full.json.gz) | 9/10 | 592.68 ms | 2023 token | 171.89 s |
| [热工作区复测](../replays/evidence/small-gpu/deadline-tiers/admission-warm-full.json.gz) | 10/10 | 211.42 ms | 2038 token | 171.30 s |
| [独立重复](../replays/evidence/small-gpu/deadline-tiers/admission-final-full.json.gz) | 10/10 | 156.33 ms | 2118 token | 165.43 s |

工作区上界修正后，两轮均无模型权重回收。真机耗时随机器负载变化。复测档位可传给 `src/products/muxrt/tools/catalog.py --execution-tiers`。Rust 工作区通过 140 项测试，关闭服务特性的 SDK 单独通过 11 项，两组覆盖有重叠。[复测档位](../replays/evidence/small-gpu/deadline-tiers/short-input-case.json) · [模块审查与根因](archive/architecture-review.md#首次限时请求与公共模块边界的复验)

### 相同 KV 形状的权重变体隔离

在同一 RTX 5060 Ti 上用已有 4B 权重分别验证了仅量化 MLP 权重、仅裁剪 MLP 和裁剪叠加权重与 KV 量化。每轮先让底座缓存相同输入，再向变体提交。三种变体首次均命中 0 token，各自第二次均复用 48 token。跨页续算和 SDK 快照恢复的选定 logp 均与该变体独立冷算完全一致。跨权重版本导入快照均被拒绝，源会话仍可继续。BF16 KV 每个 8-token 页块为 262144 字节，INT8 KV 为 133120 字节；首次 12-token 前向均实际分配两块。测试在专用模型插件层使用已存在的制品，公共调度协议保持一致。[4B 逐变体回执](../replays/evidence/4b/weight-variant-cache.json) · 复测脚本 · [改变 KV 头结构的独立对照](../replays/evidence/small-gpu/kv-head-variant.json)

## 需求与提交历史

| 需求项 | 模块与验证 | 对应提交 |
|---|---|---|
| 独立项目、架构图、组件职责与四项主协议 | `docs/requirements.md` 固定原需求；Rust 类型描述请求、模型能力、资源及进度 | `06ace2b`、`761eb1f` |
| 两个可独立使用的核心 | `dispatch` 管理整机；`muxrt::Executor` 直接驱动模型；`Client` 可通过服务提交与取消 | `9be7a3d`、`d1440b4`、`b594f19` |
| 多应用、多 Agent、多模型并发 | 每个运行实例独立进程；跨物理设备并行、同一计算设备按安全点交还；真实 CPU 分类与 GPU 生成并行 | `b533436`、`a895deb`、`3c7c36e` |
| 模型、能力、设备、版本、质量路由 | 清单任务类型、物理设备标签、质量分套件、版本化计划，允许请求固定具体版本 | `761eb1f`、`ac22bf3`、`a01a692` |
| 优先级、公平性、取消与时限 | 优先级和等待轮数共同排序，轮转策略可替换；排队超时和运行中安全点取消分开处理 | `d4b2379`、`ac22bf3` |
| 按能力合批与会话隔离 | 终结型任务可声明最大批量，embedding 支持跨请求合批、独立错误与返回；普通贪心生成支持对就绪会话连续合批，KV 与递归状态分别保存，三条不同长度请求经真机核对 | `b797422`、`51db977`、`d2937d3`、`9becfd7` |
| 整机资源准入、驻留、反馈 | CPU 与 GPU UUID 各自计账；区分常驻、会话、临时峰值；反馈包括执行器 RSS、CUDA 峰值、首次派发及在途区间 | `6306c33`、`fcb0af0`、`a9de738`、`3841238` |
| 换入换出、故障释放 | 策略可权衡重载成本与最近使用；子进程退出确认后返还预算。通过冷加载、卸载、重载及超时故障实测 | `d83177d`、`ae20485`、`db7d8d5` |
| 真机调度指标 | 保留前台等待／响应 P95、后台完成量、调度轨迹、执行器峰值和策略比较。整机预算与执行器峰值使用不同口径 | `9094d95`、`127d8b4`、`3c7c36e` |
| 模型前向、KV 与递归状态 | C++ 自研混合注意力、递归、MLP；支持分块续算、映射权重、按预算留存与分层流式加载 | `a51f1f0`、`e6c6f83`、`b797422` |
| 任务头与输入格式 | Qwen 生成、Kev 指针头，CPU embedding 示例；可使用模型原生模板或单独分发的 Jinja 模板 | `370537b`、`096305b`、`88589e6`、`9a08d84` |
| 模型内异构、状态迁移 | 固定计划逐层 CPU/GPU 放置；直连 SDK 可在安全点迁移状态，核对目标模型版本、导入成本及原序列结果。共享调度服务默认绑定会话到原实例 | `74fbc1e`、`9b89154`、`697f74d` |
| 可独立替换算子 | 支持指定层的 MLP 算子替换，其余层沿用原计划。示例仅替换最后一层，BF16 输出逐元素一致。入口为 `options.mlp_operator={path,layers}` | `8e7dddb`、`1c246ab` |
| 单独投机解码插件 | 可部署独立草稿文件。n-gram 实现依剩余内存、活动会话、接受率、实测草稿和验证时间调整预算；目标端批量验证并保留已确认状态。EAGLE 类学习草稿可按此接口扩展 | `63b3934`、`975c322`、`2f86ed4` |
| CUDA Graph 与 Engram 类扩展 | 常驻词表投影的形状分桶、捕获、重放及计时经 GPU 验证；模型专用词表映射、表、投影、预取、缓存及同步经 CPU/GPU 固定测试表验证 | `054a1c3`、`ade046a`、`975c322`、`a6717a0` |
| 设备探测与兼容性 | CPU/GPU/分层执行有真机结果。Intel NPU 有原生图执行和共享主存实测，TPU 有调度协议测试 | `38154cd`、`a01a692`、`471a229` |
| 云端按需交付 | 可信清单可分别引用权重、算子、运行时、执行计划和证据；内容寻址、完整性校验、版本隔离、离线复用和回退 | `b2e6ecd`、`91f4dd8`、`82ff84c`、`ffc7b50` |
| 六模型与两套 27B | 三个语言模型执行生成，三个 Kev 模型按决策任务测试。每个模型独立进程记录 setup、各执行步耗时、峰值 RSS 和显存 | `4e3e51c`、`096305b`、`74a2b07` |

## 首版 GPU 与 NPU 验收矩阵

此表保留原验收范围和实测证据。NPU 与跨设备项目不再作为首版发布条件。

| 要求 | 当前证据 | 状态 |
|---|---|---|
| 纯 GPU 执行 | RTX 5060 Ti 已运行 Qwen、Kev、Whisper 和 BGE。模型输出、资源额度和混合回放见下文。 | 已有真机证据 |
| NPU 发现与访问 | 本机 Core Ultra 7 265K，PCI `0000:00:0b.0`、`8086:ad1d`，驱动 `intel_vpu`，节点 `/dev/accel/accel0`。临时节点 ACL 下实际取得图扩展 1.14；撤权后重新打开返回 `EACCES`。 | 实机访问与恢复均已验证 |
| 插件注册、禁用与共享域准入 | 仓库外协议插件给同一递归模型追加第二份计划，经 SDK 与服务实际执行协议样例；探测失败的兄弟插件单独报告。Rust 调度回归验证两个计算队列共用主存，容量为 109 / 110 MiB 时，同一负载分别等待 / 并行。运行在 CPU 上的协议样例单独记录。[证据](../replays/evidence/device-plugins.json) | 插件与调度协议已验证 |
| 纯 NPU 模型推理 | MNIST-12 的 SDK 与共享服务输出一致，10 项分值的最大绝对误差为 0.05233。 | 固定形状 FP32 I/O 通过。[数值与驱动证据](../replays/evidence/intel-npu/gpu-npu.json) |
| 同机跨设备调度 | GPU 生成期间执行 16 次 NPU 分类；核对无指派时匹配 NPU、固定设备、主存不足排队、取消及双向进程故障隔离。 | 两设备两模型并发以及同一版本按显存额度、质量条件择设备均已验证。[并发准入](../replays/evidence/intel-npu/admission.json) · [同版本择设备](../replays/evidence/intel-npu/same-model-routing.json) |

## 2026-11-27 补充需求的阶段记录

| 目标 | 当前证据与待验证范围 |
|---|---|
| ASR 与决策、生成共享整机资源 | 已有 Qwen 生成、Kev 决策和 CPU embedding 的执行记录。单 GPU Whisper 片段转写与 BGE 交错运行已验证，证据见下文。四类任务在同一服务、同一 GPU 的短混合回放已通过。增量音频已同整段转写逐 token 核对，实时到达的四任务回放见下文。长时间稳定性仍待验收。 |
| 跨任务选择多种量化变体 | 已有 Qwen 4B MLP 逐行 INT8 的数值和运行记录。更多格式、设备与任务的兼容性、实际算子路径、质量约束和选择结果须按组合验证。 |
| 优化变体的缓存计划与隔离 | 已有 4B MLP 剪枝与权重量化的质量及耗时记录。Qwen 0.8B 已通过同变体分页与连续对照，以及改变 Q/KV 头结构后在 BF16、INT8 KV 上的跨页续算、前缀隔离和快照恢复，见文末逐头映射验收。截至 11 月 27 日尚缺的同形状变体已在[首版 4B 复测](#相同-kv-形状的权重变体隔离)补齐。原验收口径覆盖仅改权重精度、仅裁 MLP、改变 KV 头结构、改变 KV 精度和组合变体。以该变体独立冷算核对跨页续算和快照恢复，再与原始模型比较质量退化。检查切换变体后相同前缀不会错误命中，并核对页池实际分配与调度估算。 |
| 多模型并发缓存上限与共享页生命周期 | 已有同设备多实例资源账本。独立页池、Radix 索引与 PagedAttention 共用物理 KV 页已通过 Qwen 0.8B 验证。待验收多模型持续压力。固定设备预算，持续交错创建、分叉、取消并结束多模型会话；验证命中后共享页只计一次、尾页写入隔离、在途页安全、其他模型无错误命中，并分别核对池内空闲和实际归还设备的字节。 |
| CPU、GPU 与混合放置的缓存 | 已有逐层 CPU/GPU 放置和 SDK 安全点迁移记录。统一驻留和搬运统计已接入四类回归负载。分域页池与权重、会话状态并发迁移待验证。在同机并行提交三类计划，分别限制主存与显存，对照每域实际峰值、边界传输量、前缀冷热命中后的恢复时间与输出。触发主存不足、迁移取消和重试，验证在途双份占用、无提前归还和恢复一致性。 |
| 多模型阶段峰值与弹性额度 | 单 GPU 已验证按阶段授额、活动会话的权重回收以及跨模型释放空闲前缀快照。长期动态压力与静态策略的对照仍待验收。用同一到达轨迹对照静态分额与动态分配，交错 ASR 周期输入、决策突发、长 prefill、decode、图捕获及权重预取；分别施加主存、显存和外部占用压力。记录超预算次数、估算与实测峰值、前台超时率、后台完成量、归还延迟及换入换出次数。核对释放后重试、图失效和连续会话输出。 |
| 按需启动与进程故障隔离 | CPU 示例经服务 socket 验证无请求时没有模型进程、指定单实例拉起、另一实例在推理中退出后健康实例继续返回相同结果且无需重载。隔离回归；启动超时回归验证故障子进程回收后排队实例可运行。已用单 GPU 验证预热名单、独立失败退避和同卡流式会话继续执行。[真机隔离记录](#单卡预热实例退出与同卡会话隔离) |

## 本版的验收边界

共享服务支持终结任务合批及普通贪心 decode 的连续合批。当前跨会话共享 MLP 和词表计算，每条序列的注意力与递归仍按其历史单独推进，prefill 按单会话分块。投机解码实测使用提示词查找草稿，学习型草稿按当前需求留待后续迭代。CUDA Graph 当前覆盖词表投影。Engram 使用本项目定义的表和门控投影协议，真实训练权重仍需模型方提供。Intel NPU 已验证固定形状的完整分类图。NPU 动态形状和 TPU 真机执行仍待验证。支持快照的扩散包已在 GPU 与 NPU 间续算，详见文末的设备恢复记录。可独立运行的 Rust SDK 和调度服务已完成；Qwen/Kev 文本插件部署仍需要 Python、ATen/PyTorch 和 tokenizer 依赖。

面板分数用于固定输入回归。任务成功率试验由三道算术题和两个真实工具闭环组成，适合验证调用路径。跨机器性能外推、生产负载稳定性以及大规模自由生成准确率还需要对应评测。

## 外部优化与评测的历史联调记录

以下提交用于追溯变体和质量数据的来源。引擎产品验收覆盖已发布变体的装载、执行和路由。

| 外部工作 | 历史证据 | 对应提交 |
|---|---|---|
| 离线模型与硬件候选 | 全宽融合、结构化 MLP 剪枝、逐行 INT8、CPU/GPU 分区。保留候选布局、参数、底座权重摘要与真实资源测量 | `8e7dddb`、`20105fe`、`74fbc1e`、`37516df` |
| 每轮剪枝或量化快速反馈 | 生成候选、固定教师快筛、调用方指定门槛、记录判定，只有验收通过才能走候选发布。单独量化与单独剪枝分别实测 | `2807027`、`b0ed6f3`、`ef41cbe`、`c84dbb0`、`993ad3d` |
| 独立多领域、Agent 轨迹及模板评测 | 复用同级 prefill-bank-v2 的独立 Git 历史及快测／确认／保留／长上下文面板；冻结模型对应的可见历史、工具、目标区间和教师缓存 | 评测仓库 `cc2ef49`；本仓库 `2807027`、`ff9b648` |
| 三路 4B 数值、计时和准确率 | 120 条／4,749 位置，保存 KL、PPL、模型前向、观测、算术与协议评分时间。另测普通生成冷／热态、精确匹配与工具闭环 | `f32ba0b`、`14d89ae`、`6f5b99f`、`4b99322`、`5148eb8`、`7d73bf5`、`03ba86f`、`518638a`、`37401f4` |

## 单 GPU 小模型首轮记录

下载的多语种 Whisper Tiny 与中文 BGE-small-zh-v1.5 均使用 safetensors，保存在本机模型目录。逐文件校验上游固定修订；权重 SHA-256、修订和单次推理结果见[离线参考记录](../replays/evidence/small-gpu/reference.json)。[Whisper 模型卡](https://huggingface.co/openai/whisper-tiny) · [BGE 模型卡](https://huggingface.co/BAAI/bge-small-zh-v1.5)

参考程序在 CUDA 上运行 Transformers 的已发布模型，用于后续自研插件核对。Whisper 使用 16 kHz 单声道整段录音，BGE 使用中文查询、相关和无关候选，以 CLS 池化后归一化。计时包含 GPU 同步，排除装载和输入预处理。此参考记录只涵盖独立参考路径。引擎插件的后续结果见下文。[音频样本](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav)

```bash
HF_HUB_OFFLINE=1 python -m replays.integration.reference_small_models ~/models /path/to/jfk.wav /tmp/reference.json
```

自研服务用 Qwen 0.8B 和 Kev 0.8B 在同一块 RTX 5060 Ti 上回放。正常预算下，前台决策在后台生成的两步之间完成，生成续跑结果与独占参考逐 token 一致。受限预算取两份计划各自单独运行所需额度的较大值 2572 MiB。两实例的常驻承诺之和超过此值；后台取消后，服务卸载生成实例、归还其 1712 MiB 显存承诺并完成前台决策。归还值来自调度账本。两次决策耗时均为单次端到端观测，受限场景包含等待和模型换入。[同卡交错轨迹](../replays/evidence/small-gpu/coexist.json) · [受限额度轨迹](../replays/evidence/small-gpu/limited.json)

复现时使用装有张量依赖的 Python、匹配 Kev 修订的 Base，以及 README 中的本地构建。两个回放依次执行。

```bash
python src/products/muxrt/tools/catalog.py ~/models/Qwen3.5-0.8B ~/models/kev-0.8b --bases /path/to/bases --gpu-only --chunk 12 > /tmp/small-gpu.json
python -m replays.integration.gpu_replay /tmp/small-gpu.json /tmp/coexist.json
python -m replays.integration.gpu_replay /tmp/small-gpu.json /tmp/limited.json --limited
```

### 自研任务插件与阶段准入

在 RTX 5060 Ti 上通过共享调度服务运行 BGE-small-zh-v1.5 和 Whisper Tiny。三条变长中文文本输出形状为 3 × 512，与独立参考逐元素最大绝对误差为 0。11 秒英文录音的最终转写与参考文本一致。两个实例都已预热，本次轨迹中 ASR 在第 27 轮编码，在第 52 轮结束；优先级较高的嵌入请求在第 31 轮执行。编码工作区额度为 256 MiB，解码每步为 64 MiB，两者是计划承诺值。Rust 调度回归另覆盖可用容量低于下一步所需额度时等待、恢复后派发。[自研引擎原始轨迹与参考核对](../replays/evidence/small-gpu/task-plugins.json)

复现时先按 README 生成两个模型的 GPU 清单，再执行 `python -m replays.integration.small_gpu_tasks ~/models runs/tasks.json /path/to/jfk.wav /tmp/task-plugins.json`。这组数据覆盖短片段、已知语言、贪心解码和批内不同文本长度。

### 调度器的四类真实工作负载回归

使用一个服务进程和一份 GPU 清单，先串行取得四项输出，再提交后台自回归请求，100 ms 后并发提交 ASR、嵌入和决策请求。三个前台请求均在后台生成开始与结束之间执行完毕；四项结果逐项等于同服务单独派发时的输出。另核对 ASR 参考文本、嵌入维度与相似度、Kev 选项及自回归 token 序列。此处记录预热后的单轮功能回归。[完整派发轨迹与输出摘要](../replays/evidence/small-gpu/four-tasks.json)

调度服务对实时余量携带采样开始时间。在新请求及按阶段授额的工作项准入时，扣除尚在执行的工作区，以及采样时尚未确认的常驻和会话预留；终结任务合批时每个新增会话都计入。这个机制按内存域计算，使用计划授额的 MiB 数。独立 Rust 用例覆盖不同计算设备共用主存、加载期间采样滞后和后续采样恢复准入。

复现时使用 README 指定的模型运行环境和与 Kev 适配器修订匹配的 Base。

```bash
mkdir -p runs
python src/products/muxrt/tools/catalog.py ~/models/{whisper-tiny,bge-small-zh-v1.5,kev-0.8b,Qwen3.5-0.8B} --bases /path/to/bases --gpu-only --chunk 12 > runs/four.json
python -m replays.integration.four_gpu_tasks runs/four.json /path/to/jfk.wav runs/four-result.json
```

### 在不中断会话的情况下归还设备容量

Qwen/Kev 共享的文本执行器可在安全点释放可重载的 CUDA 权重。整机调度器按相同内存域的缺额选择实例，通过执行器确认更新额度。确认量取移除的去重权重存储字节和 CUDA 分配器实际归还字节两者的较小值，向下取整到 MiB。投影图持有的权重按底层存储保护，同实例的其他可重载权重仍可释放。低于所需额度的确认只能释放实际确认部分；没有足够权重可回收时仍可执行原有卸载策略。

本机 4348 MiB 显存预算下，保留后台会话给前台决策准入还差 96 MiB。一次回收移除 122927296 字节权重，CUDA 分配器归还 157286400 字节，整机账本确认 117 MiB。后台继续运行后，权重驻留从 996229824 字节降至 873302528 字节，48 个输出 token 与独立运行相同。该路径按需从权重文件重新装入，累计传输量也随执行轨迹记录。[原始结果](../replays/evidence/small-gpu/weight-trim.json)

复现使用仅含两个 0.8B 模型的单 GPU 清单，执行 `python -m replays.runtime.weight_trim CATALOG /tmp/weight-trim.json`。Rust 准入用例覆盖等待回收确认、部分确认和零确认。

SDK 的 `relocate_with_staging_limit` 可为快照张量指定主机暂存字节上限。导出先计算所有稠密目标张量的总量，再逐项复制；导入按实际层放置检查目的实例每会话各域预算。源和目标在恢复确认前同时保留有效资源。额度记录覆盖张量负载，文件元数据和序列化库内部开销另计。使用两个绑定同一 GPU 的执行器和同一请求，0 字节暂存额度被拒绝，随后用 128 MiB 重试同一源会话，实际暂存及恢复均为 19685376 字节，后续输出与独立执行一致。[SDK 迁移结果](../replays/evidence/small-gpu/bounded-relocate.json)；复现命令为 `cargo run --release --example relocate -- CATALOG SOURCE_PLAN TARGET_PLAN REQUEST_JSON --check-staging`。


对照 MNN 的父子分配、vLLM 的块引用和 llama.cpp 的设备完成边界后，将 CUDA Graph 保护范围从整个实例缩小到已捕获图引用的权重。视图指向同一底层存储时一并保护。启用投影图的同卡回放中，前后保持 508559360 字节受保护权重，其余权重释放后账本确认 117 MiB。图重放累计从 48 增至 96 次，累计捕获耗时保持不变，恢复输出与独立执行一致。[带图回收记录](../replays/evidence/small-gpu/weight-trim-graph.json) · [上游源码与采用条件](development-plan.md#按问题选参考实现)

## RTX 5060 Ti 上的分页与前缀复用

- Qwen3.5-0.8B 混合层以 8 token 为一页、12 token 为一个 prefill 步。59 token 的分支与种子请求前 53 个 token 相同，能恢复的最近完整快照在第 48 个位置。剩余 11 个 token 在一步内算完，独立重算需要五步。两条分页路径的 8 个指定词元 log 概率完全一致。与 BF16 连续路径比较，最大差为 0.06663 nat，回归阈值为 0.125 nat。这组输入测量了数值和执行步数，未测吞吐收益。
- SDK 连续转分页、分页转连续都保留贪心结果 `42`。0 字节导出额度被拒绝后可从原会话重试。该位置的可序列化张量占 19,685,376 字节，包含尾页的目标分页状态占 19,734,528 字节。三条不同长度会话连续解码的最大实际 batch 为 3，各自返回的 24 个 token 均与逐条执行一致。[真机记录](../replays/evidence/small-gpu/paged-kv.json)
- 页池测试覆盖跨流交接、尾页写时复制、容量不足与回收。Radix 测试覆盖分裂、压缩、底层张量去重和活动引用保护。一个两页池发生第三次分配时，即使活动会话所在前缀先被逐出，其物理页仍受保护，只有已无会话持有的页被复用。页池回归 · 驱逐回归

### 前台决策从后台生成的前缀缓存取得额度

在 RTX 5060 Ti 上为调度器设定 4,644 MiB GPU 预算。先用 Qwen3.5-0.8B 生成可复用快照，再让它执行 48 token 的后台生成。前台 Kev-0.8B 请求到达时还缺 32 MiB。执行器在安全点逐出两个快照，减少 39,075,840 字节的活动分配，降低同等数量的前缀预算，CUDA 分配器归还 64 MiB。调度器按上述三者的下界计整 MiB，确认 37 MiB。此次回收的权重为 0 字节。Kev 选中 Marie，后台生成在原实例续跑，48 个 token 与独立执行逐个一致。服务回放 · [回放结果](../replays/evidence/small-gpu/prefix-trim.json)

该行为通过 `python -m replays.runtime.weight_trim GPU_CATALOG RESULT --prefix` 复现，清单需包含上面两个 GPU 计划。旧插件仍可单独上报权重。前缀回收目前限于单 GPU 文本实例，持有中的会话状态和留在页池中的物理 KV 页继续计入实例占用。跨实例物理 KV 页池缩放及重新授额的实测见下文。

### 物理 KV 页池的弹性额度

本轮按 vLLM 的引用释放边界、MLC 的一步 prefill 工作量和 MNN 的分配器归还机制核对设计。调度器在 `GrowCache` 发出前把额度记入设备账本，执行器确认后才开始下一步。计划的 `resident_mib` 已含初始额度；`cache_growth_mib` 表示还可申请的容量。单 GPU 文本执行器在冷启动时读取实际 K/V 投影的形状和元素大小，按下一步的 token 数、已占用页和尾页写时复制估计增量。线性注意力的递归状态计入其他会话占用。[固定上游源码与适用条件](development-plan.md#按问题选参考实现)

| RTX 5060 Ti 回放 | 观察结果 |
|---|---|
| 共享服务，Qwen 后台生成、Kev 前台决策 | 整机 GPU 预算 4,449 MiB。前台缺 3 MiB 时，Qwen 的页池额度从 8 MiB 降到 5 MiB。仅空闲物理页被释放，权重保持驻留。Kev 选中 Marie。后台生成随后按需恢复额度，48 个 token 与独立执行完全一致。 |
| 共享服务，冷启动和持续增长 | Qwen 的初始 KV 额度为 0，上限为 512 MiB。运行 610 token 的 next-token 请求共取得 8 MiB。仅给整机多留 1 MiB 时，缓存继续增长所需的容量来自同一实例可重载的权重。两次输出的三个指定词元 log 概率与剩余概率桶均与足额路径完全一致。首步连 1 MiB 都不能授予、实例也没有可回收对象时，请求返回具体的容量缺口。 |
| 连续解码，两个不同提示 | 两个 208 token 会话单独可走一步，合批超出 5 MiB 的页池。执行器拆批，未提交 token；单步推进和授额后恢复两行合批，各自 8 个输出 token 与独立生成相同。另用原始上限即为 5 MiB 的计划验证了两条 201 token 输入拆批后均可完成。 |
| 直连 SDK，宿主管理 | 在同一会话安全点连续两次调用 `step` 均返回零 token 的额度申请。宿主完成授额后继续执行。超过计划上限的授额请求被拒绝，原会话仍可继续。 |

[原始报告](../replays/evidence/small-gpu/elastic-cache.json)收录服务轨迹、设备字节、SDK 与合批结果。使用 [README 的冷启动命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/running-models.md#启用分页-kv-与前缀复用)复现。双模型场景运行 `python -m replays.runtime.weight_trim GPU_CATALOG RESULT --pages`。SDK 与合批示例使用单 GPU、8 token 页宽、12 token 分块、8 MiB 固定初始池、768 token 上下文的 Qwen3.5-0.8B 清单，分别运行 `cargo run --release --example cache_budget -- CATALOG`、`python -m replays.scheduler.paged_batch_pressure CATALOG RESULT`。调度单元测试覆盖等待授额时取消和可用量恢复。真机数据来自短回放，长期多模型负载的 P95 与混合放置的弹性授额仍待验证。

## 架构插件与增量输入

- 调度器按 `input_boundary` 挂起会话，按 `output` 完成。模型自行命名阶段，定义工作单位、可追加的数据和输出含义。清单可通过外部适配器生成；未使用有界上下文或分块的模型可以省略这两项。多文件插件按相对路径导入自己的实现。[架构接入说明](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/model-packages.md#接入不同架构)
- 测试把标量递归网络和多文件入口复制到仓库外，在普通 Python 的 CPU 环境中运行。以 2、1、2 个观测值分三次输入，服务和离线 SDK 的每次估计均等于独立递推计算。12 条不同长度的离线序列按插件给出的下一步兼容键合批，最大实际 batch 为 4，每条最终估计均单独核对。这个示例验证插件边界；真机 CUDA 路径另以 Qwen 原 ABI 的连续合批和 Whisper 验证。外部架构回归
- 在 RTX 5060 Ti 上，Whisper Tiny 接收同一段 176,000 样本的录音，预览间隔设为 4 秒。在 64,000 和 128,000 个样本处产生可修订文本，最终转写与同模型整段执行逐 token 一致。等待第二块音频时，另一实例完成 BGE 嵌入。序号错误和样本偏移错误均未推进游标，偏移更正后可继续同一会话。SDK 也验证了发送空块结束已预览语句。Whisper 的本次实现会重新编码累计音频，各自的编码和解码阶段仍由插件声明。[原始结果](../replays/evidence/small-gpu/architecture-and-streams.json) · GPU 服务回放
- 本次参考 OpenAI Whisper v20250625 中按已到达的时间范围取音频窗口并填充后解码的实现。这里的预览修订协议和设备派发由本引擎实现，当前支持单句最长 30 秒。录音样本只有一条，质量证据限于该样本。[上游转写源码](https://github.com/openai/whisper/blob/v20250625/whisper/transcribe.py#L245-L270)

### 周期音频与三个同卡任务的混合回放

在 RTX 5060 Ti 上先预热四个实例，再按真实时间重放两次 11 秒录音，每 2 秒输入一块，累计 4 秒可产生一次预览。同时按固定到达时间提交 32 次 Kev 决策、20 次 BGE 嵌入和 15 次 Qwen 生成，每条生成上限为 48 token。两轮语音的最终 token 和所有其他请求的结果均与各自独立执行一致。三个配置串行，每个配置运行一次。服务时间线以预热后的同卡锚点与客户端计时对齐。

| 策略与生成合批上限 | 决策首次派发 P95 | 决策端到端 P95 | 嵌入端到端 P95 | 22 秒内生成步已提交 token | 窗口内已完成生成请求的 token | 最后一条生成完成于 |
|---|---:|---:|---:|---:|---:|---:|
| 交互优先，1 | 70.8 ms | 99.8 ms | 76.6 ms | 243 | 96 | 58.0 s |
| 轮转，1 | 75.8 ms | 116.6 ms | 80.2 ms | 242 | 96 | 59.3 s |
| 交互优先，4 | 88.8 ms | 136.9 ms | 83.3 ms | 600 | 528 | 26.2 s |

同一交互策略扩大合批上限后，实际出现了 4 行生成批次。该次回放中，后台在到达窗口内完成了更多工作，前台决策 P95 增加约 37 ms。两段语音的首个包含文本的回复分别在录音起点后 4.11 秒和 4.06 秒到达，末块到达至最终转写分别约 83 ms 和 68 ms。ASR 执行实时率分别为 0.0175 和 0.0115，按服务记录的累计执行时间除以 11 秒计算。整卡显存每 100 ms 采样，包含后台积压排空时段与设备上其他用途，三个配置的观测峰值分别为 3827、3827 和 3725 MiB。这组固定输入用于验证调度与测量取舍，尚需不同语料和重复回放评估波动。[各次请求、时序和原始测量](../replays/evidence/small-gpu/paced-mixture.json)

复现命令为 `python -m replays.integration.live_mixture FOUR_MODEL_CATALOG jfk.wav output.json --policy interactive`。将策略改为 `round-robin` 可重放相同到达序列。上限 4 的清单用相同模型、设备、12 token 分块及 `--decode-batch 4` 生成。四种模型与到达顺序均由回放程序给出，公共调度器通过清单和插件就绪信号执行。回放程序

### 按显存额度、阶段成本与时限选批

在同一张 RTX 5060 Ti 上，四条不同长度的 Qwen3.5-0.8B 请求各生成 24 个 token。清单允许批宽 4，给出的各批宽工作区上限分别为 700、1400、2100、2800 MiB。仅改变设备账本中的总额度，三轮的逐 token 结果都与同输入独立执行完全一致。表中工作区为调度预留值，整卡实际峰值在下一项混合回放中独立采样。

| 单卡逻辑额度 | 单行派发次数 | 两行派发次数 | 四行派发次数 |
|---|---:|---:|---:|
| 3052 MiB | 118 | 0 | 0 |
| 3752 MiB | 26 | 46 | 0 |
| 5152 MiB | 26 | 2 | 22 |

用包含该模型的单 GPU 清单、512 token 上下文、12 token 分块和 `--decode-batch 4` 运行 `python -m replays.scheduler.batch_workspace CATALOG RESULT`。轨迹中的工作区逐步与清单核对。Rust 回归还覆盖不同主存余量下继续合批、终结批申请多个会话、稀缺内存域限制批宽，以及可合批阶段费用与开启会话费用不同的外部架构。[逐次派发计数和参考 token](../replays/evidence/small-gpu/batch-workspace.json)

在相同四模型清单上按“无时间片、150 ms、150 ms、无时间片”的顺序串行重放。每轮重启服务、预热四个模型，22 秒内提供相同的两段音频、32 个决策、20 个嵌入和 15 个生成请求。批宽上限均为 4，所有输出均核对各自的独立运行。时间片是交互策略在尝试增加一行时使用的软目标，允许一个较慢的单步独立执行。

| 顺序 | 合批时间片 | 决策首次派发 P95 | 决策端到端 P95 | 窗口内已生成 token | 窗口内完成请求的生成 token | 整卡峰值 |
|---|---|---:|---:|---:|---:|---:|
| 1 | 无 | 84.1 ms | 113.5 ms | 610 | 528 | 3725 MiB |
| 2 | 150 ms | 82.9 ms | 112.2 ms | 608 | 528 | 3725 MiB |
| 3 | 150 ms | 94.4 ms | 124.4 ms | 543 | 384 | 3785 MiB |
| 4 | 无 | 81.0 ms | 111.8 ms | 608 | 528 | 3725 MiB |

150 ms 的两轮均达到过批宽 4。第二次启用时，纳入耗时统计的单行解码派发达 115 次，首次启用时为 52 次。尚未实测过的宽度会从较小批次按行数外推，早期样本会影响放宽批次的时机。这两轮没有显示稳定的前台延迟收益。时间片默认关闭，保留调度选择与实际耗时供部署方按目标设备校准。用上节四模型回放命令分别运行两份清单，在其中一份的顶层增加 `"batch_slice_ms":150` 即可复现。此回放统计的是工作进程往返时间。[各次请求、批宽估计与实际耗时](../replays/evidence/small-gpu/batch-timing.json)

本次参考 MLC LLM 固定修订里对整次 prefill 动作计时并累计的边界。本项目按计划、任务、自定义阶段或兼容键、批宽估计一次设备派发的耗时。一次合批只更新一次估计，同一轮内每个请求仍有自己的完成结果和耗时记录。[MLC 源码](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/cpp/serve/engine_actions/new_request_prefill.cc#L256-L264)


### 单卡预热、实例退出与同卡会话隔离

共享服务使用 RTX 5060 Ti 按顺序预热三个计划。第一个 BGE 实例实际编码了一条文本、7 个 token，装载至就绪用时 1852 ms，插件报告进程内 CUDA 张量分配峰值 101.4 MiB，计划预留的临时工作区为 256 MiB。第二个 BGE 测试实例收到故意传入的空列表，在 1951 ms 后报告预热失败。第三个 Whisper Tiny 按计划完成装载，用时 1184 ms。Qwen3.5-0.8B 未在预热名单内，收到首条生成请求才创建进程。

Whisper 接收前 64,000 个样本并等待下一块时，测试向本次临时服务中正在生成的 Qwen 子进程发送 SIGKILL。生成请求收到执行步通信中断的错误。释放进程后，指定该计划的立即重试报告剩余退避时间。原 Whisper 会话接收剩余样本，176,000 个样本的最终输出与整段独立转写逐 token 相符；同卡 BGE 输出与故障前完全一致。两者均未重新加载。退避结束后，新的 Qwen 请求生成 48 个 token，与独立运行一致。此次使用 1500 ms 的测试退避窗口。整卡驱动重置和在其他实例上恢复已崩溃会话的已提交状态仍待验证。[各实例结果、耗时及返回错误](../replays/evidence/small-gpu/instance-lifecycle.json)

运行 `python -m replays.integration.gpu_instance_isolation FOUR_MODEL_CATALOG jfk.wav RESULT` 可复现。脚本使用自己的临时服务。单元回归另覆盖按清单顺序预热、启动期间主存竞争、复用已加载实例、连续失败后延长退避、保留已排队请求并选用同模型其他健康计划。旧清单和外部插件默认按需装载。单卡回放程序 · [准入与路由测试](../src/platform/crates/dispatch/tests/admission.rs)

### 共享调度服务的显式会话迁移

单 GPU 上启动两个独立的 Qwen3.5-0.8B 执行实例，用同一个活动请求依次验证超出整机额度、插件拒绝零暂存额度、64 MiB 暂存额度迁移成功。第一个拒绝发生在调度准入，第二个发生在源实例导出前，第三次由目标实例恢复并完成请求。64 个生成 token ID 与单实例对照逐项一致。重放入口为 `python3 -m replays.integration.service_relocation CATALOG REPORT`，结果见 [GPU 回放记录](../replays/evidence/small-gpu/service-relocation.json)。本次覆盖同 GPU、常驻目标、主动发起的迁移。

### 准入压力下合并常驻副本

在一张 RTX 5060 Ti 上将调度额度设为显存 5500 MiB、主存 6500 MiB，预热两个 Qwen3.5-0.8B 实例。两条不同的生成请求并发执行，其中一条固定在第二个实例。在两者均已执行后提交更高优先级的 Kev 决策。按同一提交顺序分别关闭和开启自动合并，串行运行，每种配置各一次。

| 自动合并 | Kev 首次派发等待 | Kev 端到端 | 服务行为 |
|---|---:|---:|---|
| 关闭 | 11.73 秒 | 14.63 秒 | 一条后台生成结束后卸载空实例 |
| 开启 | 1.04 秒 | 3.93 秒 | 将可移动会话迁入另一个已有实例，两条后台会话仍活跃时完成决策 |

本次状态迁移耗时 25.7 ms，源进程卸载耗时 475.5 ms，确认归还的调度额度为主存 2560 MiB、显存 1712 MiB。两种配置下各自的两条 64-token 序列和决策输出均与独立执行相符。时间来自这一组回放，额度是调度账本中的数值。Rust 回归还覆盖同一实例两个活动会话逐一迁移、实际归还前禁止准入、固定计划、不同快照身份、搬运峰值超限及插件拒绝后保留源会话。[回放记录](../replays/evidence/small-gpu/pressure-relocation.json) · 复现程序

### 查询运行中的整机资源账本

在共享服务内完成 BGE 嵌入和 Whisper 整段转写后，两个实例的常驻额度合计主存 2048 MiB、显存 1280 MiB。打开 Whisper 流式会话并等待第一块录音时，服务分别报告 2064 和 1312 MiB，新增额度全部归属该会话，工作区已释放。176,000 个样本转写结束后两域均回到原额度，输出 token 与整段执行一致。三个时刻都逐域验证持有者明细之和等于总账。Rust 回归进一步在迁移期间和卸载确认前查询同一账本。[真机查询结果](../replays/evidence/small-gpu/resource-snapshot.json) · 语音回放

### 单 GPU 的活动实例整组换出与恢复

将显存额度设为 3000 MiB、主存额度设为 4600 MiB。同一 Qwen3.5-0.8B 实例有两条固定计划的生成请求，随后到达 Kev 前台决策。开启换出时，两个快照各约 18.8 MiB，全部保存到服务进程主存并回收原模型进程后才派发 Kev；随后冷装载原计划，从各自提交位置继续生成。两条 40-token 序列和 Kev 输出均与独立执行一致。相同提交顺序，关闭与开启各回放一次，Kev 首次派发等待分别为 6.87 秒、0.59 秒，端到端分别为 9.89 秒、3.57 秒。

另一次运行在主存驻留期间取消第二条请求，另一条恢复并完成。使用 8-token 页、从零额度启动的 KV 池另行回放，恢复第一条会话时重新获得了 1 MiB 的页额度，两条序列均与各自分页计划独立运行相符。单元回归覆盖导出拒绝、主存不足、复制期间取消和恢复进程首次退出后保留快照重试。[真机数据](../replays/evidence/small-gpu/host-park.json) · 复现程序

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

该回放覆盖一个官方样本和一次短并发窗口。16 次重放用于确认调度行为；后续分类器精度测试应另用独立样本。GPU 报告自身分配峰值约 1015 MiB，进程 RSS 峰值约 2209 MiB，NPU 进程逐请求报告 RSS 高水位。各资源域的准入额度与进程实测分开存档。[并发、数值与故障记录](../replays/evidence/intel-npu/gpu-npu.json) · [主存准入与排队取消](../replays/evidence/intel-npu/admission.json) · [本机复现方法](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/model-packages.md#部署-intel-npu-插件)

### 用实测冷装载时间选择实例

在 RTX 5060 Ti 的 2850 MiB 调度额度下注册两个 BGE-small-zh-v1.5 计划，第二个计划在装载时多做一次代表性输入预热。两计划使用相同权重，故意把清单装载估值分别写成 10000 和 1 ms。本机实测分别为 1800 和 1911 ms。两计划预热完成后提交 Kev 决策，调度器先卸载前者；Kev 的工作区仍需空间，随后卸载后者。下一条未指定计划的 embedding 冷请求选择实测装载较快的前者。512 维向量与分别固定两个计划时逐元素一致。另有调度回归验证，整机容量本身放不下的冷候选不会驱逐健康实例。[原始结果](../replays/evidence/small-gpu/reload-cost.json) · 复现脚本

### 后台自然结束与整组换出

将同一张 GPU 的额度设为 3000 MiB，主存设为 4600 MiB。先在独立请求中运行同一提示，再运行固定在该计划的 Qwen3.5-0.8B 生成，在首块 prefill 已派发时提交高优先级 Kev 决策。两个版本均将 prefill 块长设为 64，短提示在同一块完成。旧服务由提交 `a05d46b` 单独构建，使用相同的模型执行插件及请求。三组回放串行进行，每组一次。

| 服务及后台 token 上限 | 调度动作 | 后台端到端 | Kev 首次派发等待 | Kev 端到端 |
|---|---|---:|---:|---:|
| 旧版，6 | 换出并恢复 | 7.73 s | 0.64 s | 3.62 s |
| 新版，6 | 后台自然结束后卸载 | 0.50 s | 1.00 s | 4.00 s |
| 新版，96 | 换出并恢复 | 16.29 s | 0.79 s | 4.28 s |

短请求避免了一次快照和冷恢复；前台在本次回放中多等待约 0.36 秒才获得派发。长请求的换出耗时 0.67 秒，恢复耗时 2.69 秒。各次生成的 token 和决策结果均与相同条件下的独立执行一致。可通过 `python3 -m replays.scheduler.drain_cost CATALOG RESULT --baseline PREVIOUS_ENGINE` 复现。每次是否等待都在安全点重新判断；估时只用于排序，实例额度仍在卸载确认后归还。[原始时间线与输出](../replays/evidence/small-gpu/drain-cost.json) · 回放脚本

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

另用独立仓库外协议文件替换内置 ID，在只启用该协议的配置中调用真实服务，已禁用的路由返回 404。不可用的 Unix socket 返回协议格式的 503。参考 llama.cpp 将各协议处理器绑定到独立路由的设计，本项目通过可选择、可替换的适配器连接共享调度服务。[上游路由入口](https://github.com/ggml-org/llama.cpp/blob/abca6920035ed77c1d80eaf23d066e9d3a7c5b23/tools/server/server.cpp) · [实测输出](../replays/evidence/small-gpu/http-access.json) · [复现与支持范围](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/interfaces.md#离线-sdk-与本机-http)

回放命令为 `python -m replays.plugins.http_api CATALOG JFK_WAV RESULT_JSON`，测试环境需要上述两个官方客户端、aiohttp 和本项目 release 可执行文件。测试以实际调度服务产生的会话额度为断线观测依据，单次时延只代表这次回放。

### SDK 与共享服务的运行日志

在 RTX 5060 Ti 上运行 Qwen3.5-0.8B 和 BGE-small-zh-v1.5。SDK 关闭日志、启用日志、日志目标不可写及共享服务的嵌入输出逐项一致。定向终止生成实例后，服务记录请求故障与进程回收；原 BGE 进程继续完成后续请求。服务本次写入 29 条，按配置采样略过 4 条，队列丢弃和写入失败均为 0。单独的磁盘错误、队列满和双写入者轮转由 Rust 测试覆盖。参考 llama.cpp 的后台日志线程，本实现让推理线程在队列满时计数并继续。复现命令为 `python3 -m replays.runtime.runtime_journal CATALOG RESULT_JSON`。[上游日志线程](https://github.com/ggml-org/llama.cpp/blob/abca6920035ed77c1d80eaf23d066e9d3a7c5b23/common/log.cpp#L312-L341) · [回放数据](../replays/evidence/small-gpu/runtime-journal.json)

### 外部模型代码与权重组成的通用模型包

在 RTX 5060 Ti 上，从仓库外两个目录发现同一逻辑模型的两个变体。每个目录只放入口代码和权重，测试未指定专用目录适配器。模型实现使用二维 latent、带时间条件的噪声预测器和三步确定性 DDIM 更新。控制面未导入模型代码，包内通过 PyTorch 算子计算。单次前向入口另用宿主机上的标量评分函数校验，结果为 42。

| 去噪模型变体 | GPU 三步输出相对独立双精度计算的最大绝对误差 | 直连与服务 |
|---|---:|---|
| 4 通道、FP32 权重 | 8.08 × 10⁻⁸ 以内 | 输出逐项相同 |
| 物理保留 2 通道、3 bit 权重在装载时展开 | 9.14 × 10⁻⁸ 以内 | 输出逐项相同 |

两个会话在同一 GPU 实例执行去噪，各占用三个调度轮次，顺序为 1、3、5 和 2、4、6。两个不同的初始 latent 各自得到参考结果。修改入口代码或权重会改变计划 ID；将同一份包移到其他路径可保持 ID。构建目录后替换源权重会在全新缓存的首次装载时被拒绝；已安装的版本在源目录移除后仍能由 SDK 装载。这是小型扩散数值回归，测试模型承担装载、状态和前向。复现命令为 `python3 -m replays.integration.packaged_models PYTHON_WITH_CUDA_TORCH RESULT_JSON`。[回放数据](../replays/evidence/small-gpu/model-packages.json) · 回放脚本

接口设计参考 Triton Python backend 对实例初始化、执行和设备 ID 的分工。本项目沿用自己的进程协议、制品校验、分域准入和步间调度。[上游实例接口](https://github.com/triton-inference-server/python_backend/blob/r25.06/README.md#initialize) · [DDIM 论文](https://arxiv.org/abs/2010.02502)

复测时，移除全部内置模型描述器，精简安装只保留目录工具、通用执行驱动与设备插件。CLI、独立 SDK 和共享服务对同一个压缩包的输出逐项相同。另以工作进程协议测试普通字典状态在单步完成、合批逐行结束及恢复后取消时的引用释放。有显式清理钩子的状态只调用一次。复测脚本分别为 `replays/integration/packaged_models.py` 和 `tests/runtime/package_state.py`。[精简安装及数值结果](../replays/evidence/small-gpu/model-package-batches.json)

### 通用模型包合批及单行阶段预算

四个会话加载同一个物理剪枝、3 bit 打包的 GPU 去噪器，各运行三个时间步。为同一块 RTX 5060 Ti 设置三档调度预算，记录每次实际派发的批宽、时间步和各域工作区。包在每次推进后报告下一步的兼容键，四行时由同一次 GPU 矩阵计算推进四个独立 latent。

| 配置的显存域预算 | 实际派发 | 四个结果相对独立参考的最大绝对误差 |
|---:|---|---:|
| 396 MiB | 12 次单行，开启时授予 8 MiB，后续单步授予 4 MiB | 9.14 × 10⁻⁸ 以内 |
| 404 MiB | 4 次单行开启，4 次双行去噪 | 9.14 × 10⁻⁸ 以内 |
| 420 MiB | 4 次单行开启，2 次四行去噪 | 9.14 × 10⁻⁸ 以内 |

预算是调度账本的配置值。扩批按全批宽度重新核对每个物理域，Rust 回归另覆盖主存与显存两者同时受限的情形。参考 MLC 将组好的输入、请求 ID 和行边界一起交给模型批计算的分工。本引擎用模型包提供的兼容键与资源预算决定是否组批。[MLC 批执行入口](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/cpp/serve/engine_actions/new_request_prefill.cc#L139-L146)

宿主机的单次前向模型包也通过终结合批验证。12 个请求中，一项返回输入错误，其余 11 项各自得到正确结果，最大批宽为 4。另在临时目录只放 Rust 可执行文件、目录工具、共享 Python 工作进程组件及 CUDA 和主存设备插件，使用同一算子环境装载外部去噪模型包，输出与完整安装逐项相同。复现命令为 `python3 -m replays.integration.packaged_models PYTHON_WITH_CUDA_TORCH RESULT_JSON`。[回放数据](../replays/evidence/small-gpu/model-package-batches.json) · [使用契约](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/model-packages.md#通用模型包)

### 通用模型包会话的换出与迁移

在同一块 RTX 5060 Ti 上运行有输入边界的确定性去噪器。程序按步自行保存两个 FP32 latent 坐标、步号和引导标志，共 10 字节。调度器仅使用兼容组、额度和执行器返回的安全点。

| 场景 | 实测结果 |
|---|---|
| 配置 425 MiB 显存预算，前台需装载另一版本 | 两个后台会话在第 2 步换出，前台在源实例释放后获准执行。保留会话的完整快照为 277 字节，每个快照按账本粒度暂占 1 MiB 主存。取消另一挂起会话后，其额度释放 |
| 在原输入边界恢复 | 错误输入被拒绝，修正后仍使用序号 1。最终坐标为 `[1.0691144466400146, 0.6552677154541016]`，与全程驻留结果逐项相同 |
| 配置 850 MiB 显存预算，同版本两个独立注册实例 | 调度器迁移可移动会话，固定计划的会话留在目标实例。释放源实例后前台获准执行；两个会话的最终坐标均与常驻对照相同 |
| SDK 暂存预算为零，或服务指定另一权重版本 | SDK 在模型写入前拒绝导出，增加额度后同一会话完成迁移。服务在复制前拒绝跨版本迁移，原会话可完成推理 |

显存预算来自调度配置。此次跨实例回放使用同一物理 GPU；GPU 与 NPU 互迁以及完整图像生成管线仍需各自的兼容模型包和设备回放。运行 `python3 -m tests.runtime.package_checkpoint_codec` 可单测额度、长短写和损坏的快照标识；运行 `python3 -m replays.runtime.package_checkpoints PYTHON_WITH_CUDA_TORCH RESULT_JSON` 可重现实机结果。[实机数据](../replays/evidence/small-gpu/package-checkpoints.json) · 回放脚本 · 状态封装

### 同一模型版本在 GPU 和 NPU 间路由

同一份模型包声明两段前向路径。RTX 5060 Ti 使用从官方 MNIST-12 ONNX 提取的权重，在 CUDA 上执行两段卷积、池化和分类头；Intel AI Boost 使用此前由同一 ONNX 生成并校验摘要的原生图。通过 SDK 分别运行官方输入，均预测数字 3。10 个分类分值相对官方参考的最大绝对误差分别为 `2.29e-5` 和 `0.05233`。测试检查了制品摘要和实际 NPU 忙碌计数。

| 共享服务场景 | 预期及实测 |
|---|---|
| 请求固定原始包版本，允许两台设备 | GPU 实例已预热，服务先选 GPU。同一 GPU 上的去噪会话进入输入边界后，可授予显存由 417 MiB 减至 32 MiB，低于分类请求的 65 MiB，服务直接选择 NPU。NPU 忙碌计数增加 958 µs，原 GPU 会话继续完成 |
| 同名模型有两个版本 | 修改分类头的版本只在 GPU 上有兼容计划，预测数字 0；指定该版本和 NPU 被拒绝。原版本继续返回 3。模型清单接口返回两个版本。SDK 指定错误的请求版本也被拒绝 |
| 固定数值要求 | 外部测试记录官方单输入的 10 个分值中绝对误差在 `1e-3` 内的比例，GPU 为 10/10，NPU 为 0/10。要求 1.0 时服务选择 GPU；再指定 NPU 则拒绝。该比例仅验证按设备质量记录路由 |
| NPU 编译目标不兼容 | 更换包声明中的 PCI ID 后，目录保留 GPU 计划并单列 NPU 原因。共存的旧式独立清单不能绕过包目标的限制 |

回放将显存账本上限设为 801 MiB，NPU 冷启动估时设为 5000 ms，以固定无压力时的设备偏好。两个数均为实验输入。此次路由发生在新请求准入时；进行中的 GPU↔NPU 会话迁移仍待验证。令测试解释器可导入 ONNX、NumPy，并按 README 配置 NPU 驱动路径，运行 `python3 -m replays.scheduler.package_device_routing MNIST_FIXTURE CUDA_PYTHON RESULT_JSON`。回放脚本 · [原始记录](../replays/evidence/intel-npu/same-model-routing.json) · 包内声明

### 设备插件实时采样与外部显存压力

在 RTX 5060 Ti 上，独立进程实际创建并写入 512 MiB 的 CUDA 张量。将去噪器的计划预留调高，使这次外部占用会跨过准入门槛。计划注入值仅用于制造可重复的竞争。实际执行三步去噪，核对 SDK 独立参考的全部输出。

| 场景 | 观测及调度结果 |
|---|---|
| 冷请求到达 | 整卡观测余量从 15609 降至 14937 MiB，低于注入的 15362 MiB 冷准入需求。连续两次低样本期间 GPU 实例保持未加载，另一 CPU 模型完成请求。外部进程释放后，排队请求自动完成 |
| 活动会话追加输入 | 两个去噪会话提交首步后等待输入。固定工作区门槛设为 14969 MiB；外部占用时整卡余量为 14748 MiB，一个会话暂缓追加并保留状态，另一个会话在低余量期间取消并释放额度。释放外部占用后，保留会话从原位置完成，结果与对照逐项相同 |
| 仓库外提供方故障 | 使用可控制输出的协议样例。采样器挂起后在 2 秒超时，主存域继续完成请求。恢复的样本漏报一个测试域时，兄弟域可执行；补齐后原排队请求完成。提供方返回的其他提供方域名不影响该域记录 |
| 分域授额 | Rust 回归在装载前后交错两个提供方的样本。显存采样不能提前解除主存的在途承诺。另覆盖缓存增长准入，既有常驻字节和已确认的增长分别计账 |

此处两个整卡读数的差额包含独立进程的 CUDA 上下文等设备开销。运行 `python3 -m replays.scheduler.device_headroom CUDA_PYTHON RESULT_JSON` 可复现两轮外部占用。多个提供方从命令启动时分别计时，`resources` 的域级采样年龄可用于观察采样延迟。设备占用在相邻样本间仍可变化。[数值和逐域资源记录](../replays/evidence/small-gpu/device-headroom.json) · [工作区及在途承诺实现](../src/platform/crates/dispatch/src/queue/headroom.rs)

使用目录工具为 Whisper Tiny、BGE、Kev 0.8B 和 Qwen3.5-0.8B 重新生成清单，启用物理域插件采样和 `--decode-batch 4`，运行 `replays/integration/live_mixture.py CATALOG JFK_WAV RESULT_JSON --clips 4`。44 秒到达窗口中执行了 4 段流式转写、30 个生成、63 个决策和 40 个嵌入请求；积压排空后，所有结果均与独立执行相符。实测决策、嵌入和生成请求的端到端 P95 分别为 132 ms、102 ms 和 6.07 秒，窗口内生成 1323 个后台 token。另行用 nvidia-smi 每 100 ms 取样，共 483 次，整卡峰值为 3687 MiB。这是一次固定到达顺序回归，未施加额外显存负载。[混合回放原始记录](../replays/evidence/small-gpu/provider-live-mixture.json)

### 架构无关的接入和资源竞争

精简安装只包含通用包加载器、设备插件和执行入口。给它一个带 3 bit 权重及两个保留通道的模型包，CLI、独立 Rust SDK 和共享服务在 CUDA 上返回相同的三步 DDIM 结果。每个安全点的工作单位为 `noise_steps`。与包外独立标量参考相比，最大绝对误差为 9.14 × 10⁻⁸ 以内。另用四通道浮点版本检查同一任务名下不同制品的选择。覆盖范围为小型去噪图；完整文生图管线和该模型的 NPU 部署仍需单独实测。[模型包回放](../replays/evidence/small-gpu/model-package-batches.json)

在基线提交 `62c2535`，同卡预热 Qwen3.5-0.8B，将测试采样器报告的显存余量设为 520 MiB。其页池已获 256 MiB、底层存储仍为 0，所以可继续授予 264 MiB。到达的扩散请求冷启动需要 393 MiB，调度器卸载空闲 Qwen 实例后才派发。恢复采样余量后，Qwen 再次装载并执行 next-token 请求，页池实际持有 786432 字节。两种前向均在 RTX 5060 Ti 上执行。520 MiB 是为复现准入边界注入的观测值。测试脚本 · [原始数值](../replays/evidence/small-gpu/pool-commitments.json)

### 撤回未分配额度与保留模型驻留

在 RTX 5060 Ti 上交替运行两种调度器，每个条件各三次，每次重新启动服务。两者加载同一份 Qwen3.5-0.8B、相同的 256 MiB 页池、同一个三步去噪包。表中是服务端端到端耗时中位数。调度器使用测试指定的余量，以固定触发边界；计算、存储和进程装卸均在本机实际执行。

| 可见余量 | 调度方式 | 撤回的闲置额度 | 前台扩散 | 随后的 Qwen 推理 |
|---|---|---:|---:|---:|
| 520 MiB | 卸载实例基线 | — | 1385 ms | 3314 ms |
| 520 MiB | 撤额、权重驻留 | 129 MiB | 824 ms | 862 ms |
| 393 MiB | 卸载实例基线 | — | 1399 ms | 3374 ms |
| 393 MiB | 撤额、权重驻留 | 256 MiB | 809 ms | 927 ms |

撤回后 Qwen 进程保持就绪，原装载记录保持一致。393 MiB 条件下每次后续推理都实际取回 1 MiB。两种执行方式的 Qwen 选定词 log 概率及尾部概率逐项相同。所有去噪结果与包外参考的最大绝对误差小于 10⁻⁶。复现命令为 `python3 -m replays.scheduler.pool_commitments QWEN_MODEL CUDA_PYTHON OUTPUT --baseline ENGINE_AT_62c2535 --repeat 3`。[逐次时间与核算数据](../replays/evidence/small-gpu/pool-revocation.json)

独立的仓库外模型包在主存池中实际保留 1048577 字节，打开会话并等待追加输入。39 MiB 的调度预算下，收回 14 MiB 让第二个模型完成；原会话仍持有完整存储和部分结果。追加输入触发 18 MiB 授额，其中 14 MiB 为本次撤回量，4 MiB 为原先计划的增长空间。会话最终输出 42，对端请求输出 14，期间原实例持续驻留。Rust 回归另验证部分回执、拒绝、绝对额度或底层字节不一致时的准入行为。模型包回放 · [状态记录](../replays/evidence/package-pool-lending.json)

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

共享预算组完成整条轨迹更快，生成的 P95 下降，常规决策、嵌入及语音最终转写延迟上升。两组均在到达窗口内撤回一次 92 MiB 闲置池额度，均未卸载模型。共享组峰值含 5 个生成会话，取消请求具有更高优先级。该次生成实际批宽最高为 2。账本记录承诺，整卡采样包含桌面等其他进程，主存 PSS 取服务及同进程组工作进程。[固定组](../replays/evidence/small-gpu/sustained-fixed.json) · [共享组](../replays/evidence/small-gpu/sustained-dynamic.json)

早期版本曾在一秒内发出 4440 次授额、4439 次撤额，模型没有推进。共享调度器现为授额及等待会话的下一步共同预留资源。另一轮在持续到达时同时绑定了 35 个生成会话。经过约 574 秒只完成 12 个常规生成请求，该轮手动终止。交互策略现优先推进已经够一批的同优先级会话。两份中止记录用于复现问题。[额度活锁](../replays/evidence/small-gpu/sustained-pool-livelock.json) · [会话积压](../replays/evidence/small-gpu/sustained-before-ready-width.json)

复现时填写本机的模型解释器和底座目录，使用 `replays/evidence/small-gpu/reference.json` 指定摘要的 JFK 音频。

```sh
python3 src/products/muxrt/tools/catalog.py ~/models/{whisper-tiny,bge-small-zh-v1.5,kev-0.8b,Qwen3.5-0.8B} \
    --bases "$BASES" --python "$MODEL_PYTHON" --gpu-only --context 512 --chunk 32 \
    --decode-batch 4 --kv-page-tokens 8 --kv-pool-mib 128 > /tmp/four-models.json
for mode in dynamic fixed; do
    python3 -m replays.integration.pressure_mixture /tmp/four-models.json "$JFK_WAV" "/tmp/sustained-$mode.json" --mode "$mode" --clips 8 || exit 1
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

独立 NPU 图清单也从输入端口导出相同的形状条件，已复测原单图分类、跨设备并发和故障隔离。测试结束后核对了设备节点恢复原权限。这次验证的 NPU 图只有一个输入形状。[模型包双设备结果](../replays/evidence/intel-npu/input-routing.json) · 模型包回放脚本 · 独立图回放脚本

在三步 CUDA 去噪样例上，直连 SDK 可以迁入一个对原始输入有额外限制且条件匹配的执行计划；目标条件不匹配时在导出前拒绝，源会话续算至终点与独立运行输出相同。共享调度器对首次准入、首次合批和迁移使用同一计划匹配方法。[迁移回放](../replays/evidence/small-gpu/package-checkpoints.json)

### 同设备多计划与会话兼容性

同一份 MNIST-12 包在 Intel NPU 上声明两份固定图，支持单图和双图输入。在启动任何实例之前，服务查询返回了各自的任务、设备、版本、计划 ID 和输入形状。输入三张图时，服务返回了两份计划的形状要求，此时没有资源所有者，也没有下载文件。

主存逻辑准入上限设为 113 MiB，每份计划声明常驻 96 MiB。发送原图、镜像图、两图合并、再次原图四个请求。每次只有所选图驻留，NPU 忙碌计数均有增长。两图合并的 20 个分值与两个单图请求逐项相等，原图对官方参考的最大绝对误差为 0.05233。HTTP 文件服务共收到三次 GET，分别对应公共入口和两份图。关闭文件服务后，直连 SDK 仍能从本地缓存复现双图结果。双图是一个请求中的两幅图，这项测试测量固定输入形状路由。[原始结果](../replays/evidence/intel-npu/multiple-profiles.json) · 回放脚本

CUDA 另用三步 DDIM 去噪模型进行会话迁移测试。在默认隔离的两个具名计划之间，请求被拒绝后源会话继续运行，得到完整参考输出。在两个显式声明兼容的计划之间，迁移了 10 字节有效状态，目标续算输出与从头运行完全一致。稠密版与剪枝加自定义 3 位打包版另用独立公式逐项核对。此处验证的是模型包、执行和调度协议，扩散样例的输出为二维 latent。[会话结果](../replays/evidence/small-gpu/profile-checkpoints.json) · [两种权重的数值对照](../replays/evidence/small-gpu/model-packages.json)

复现 NPU 双图制品时，`FIXTURE` 指向单图验收用的 MNIST-12 目录，`OUT` 指向已创建的工作目录。`NPU_INCLUDE` 和 `NPU_LIB` 指向本机 Intel 编译器头文件与库。本次离线转换使用 OpenVINO 2026.4.1，产品运行时通过设备插件提交原生图。

```sh
python3 tests/fixtures/mnist12/pair_fixture.py "$FIXTURE/mnist-12.onnx" "$OUT/pair.onnx"
python3 -c 'import openvino as ov, sys; ov.save_model(ov.convert_model(sys.argv[1]), sys.argv[2], compress_to_fp16=False)' "$OUT/pair.onnx" "$OUT/pair.xml"
g++ -std=c++17 -I"$NPU_INCLUDE" tests/fixtures/mnist12/compile_fixture.cpp -L"$NPU_LIB" -lnpu_driver_compiler -o "$OUT/compile_fixture"
LD_LIBRARY_PATH="$NPU_LIB" "$OUT/compile_fixture" "$OUT/pair.xml" "$OUT/pair.bin" "$OUT/pair.blob"
python3 -m replays.plugins.npu_profiles "$FIXTURE" "$OUT/pair.blob" "$OUT/result.json"
```

### 流式 ASR 的私有状态和跨模型显存准入

在 RTX 5060 Ti 上，Whisper Tiny 的流式会话声明 32 MiB 显存和 16 MiB 主存。等待第一段语音时，已确认的私有音频和 KV 存储均为零。回放 11 秒 JFK 录音，分别在 4、8、11 秒触发转写。每次编码后，交叉注意力 KV 持有 18,432,000 字节显存；解码过程中，自注意力 KV 随输出增长，本次最高合计 18,751,488 字节。预览完成返回监听时，GPU 私有 KV 报告回到零。主存报告包含保留的 PCM 字节。最终 token 序列和一次性转写相同，文本与固定参考相同。[设备采样与语音结果](../replays/evidence/small-gpu/private-session-asr.json)

在同一块卡上先预热 BGE 和 Whisper，再开启一个等待输入的 ASR 会话。BGE 的下一请求需要 32 MiB 会话额度和 256 MiB 工作区。为隔离准入算法，将 CUDA 可用显存探针固定为 304 MiB，两个模型均执行真实 GPU 前向。

| 会话记账方式 | 探针返回 | 服务可再授予 | BGE 完成时的语音会话 |
|---|---:|---:|---|
| 旧计划，按首次确认处理 | 304 MiB | 304 MiB | 仍在等音频 |
| 声明延迟分配的私有域 | 304 MiB | 272 MiB | 确认取消后 BGE 才执行 |

两次 BGE 输出均与该实例的预热参考逐项一致。304 MiB 是注入的调度输入。语音回放独立使用正常探针；会话报告只计算已确认私有的张量和音频存储，进程分配器保留空间由设备余量反映。Rust 回归另覆盖采样与增长交错、轮次内缩小、批量执行时其他会话的稳定存储、迁移换主以及主存恢复后重新确认。复现时使用包含这两个模型的新目录清单和上述参考音频。[准入记录](../replays/evidence/small-gpu/private-session-pressure.json) · 准入回放 · 语音回放

### Qwen 和 Kev 的物理存储归属

在 RTX 5060 Ti 上运行 Qwen3.5-0.8B 和 Kev-0.8B，检查连续 KV、原生分页 KV、逐 token/头 INT8 KV 及前缀复用。回放从实际会话、Radix 节点和池中的退休页取得张量，按设备和底层存储地址独立去重，与工作进程的报告逐项比较。七组配置都执行了快照恢复，并与各自从头运行的输出核对。另用其中一组 CPU＋GPU 分层计划核对主存和显存，结论限于该布局。

| 场景 | 观测结果 |
|---|---|
| 12 个 token 的 Qwen 前缀由两个会话持有 | 原生页占 196,608 B，INT8 页含比例因子占 99,840 B。两个布局的递归状态均为 19,537,920 B。索引仍持有时计入实例前缀存储，移除索引后两个会话共用时计一次，取消其中一个后剩余会话可报告为独占。 |
| 两个不同长度的生成请求合批 | 独立枚举两行的状态地址，确认合批之后的非分页状态互相独立。共享服务另以三个请求对照独立推理，生成 token 逐项相同。 |
| Kev 决策 | 选项和决策标记保留的隐藏张量合计 6,144 B。两种 KV 布局都选择 Marie。 |
| 19 MiB 私有额度的 Qwen 恢复 | 目标需要 19,537,920 B 私有张量与 589,824 B KV 页。分别通过会话额度和页池额度后能恢复；目标池额度设为零时，在私有复制开始前拒绝，同一快照保留可用。 |
| 两个 GPU 工作者迁移 INT8 状态 | 两端分别回报源释放与目标恢复后的分配，64 个生成 token 与独立运行一致。 |

在仅支持出借 KV 空闲额度的版本 `a2e6ef6` 上，同卡竞争实验先预热 Qwen 与 Kev，再用 53 个 token 建立可复用的 Qwen 前缀。CUDA 余量探针固定返回 945 MiB，模型实际在 GPU 执行。扣除尚未分配的页与前缀额度后，服务可再授予 852 MiB，Kev 的请求需要 860 MiB。调度器撤回了 8 MiB 空闲页额度。撤回前后，池与索引实际持有的总量均为 79,036,416 B。Kev 完成决策后，Qwen 仍命中 48 个 token，下一 token 的所选 ID、对数概率及其余词表的总概率与第一次相同。[存储逐项对照](../replays/evidence/small-gpu/text-storage-owners.json) · [合批输出](../replays/evidence/small-gpu/text-storage-batch.json) · [迁移回执](../replays/evidence/small-gpu/text-storage-transfer.json) · [额度竞争](../replays/evidence/small-gpu/text-prefix-lending.json)

复现时，`MODELS` 是含上述两个模型的目录，`BASES` 是 Kev 所需的配套底座目录，`MODEL_PYTHON` 是能加载项目张量算子和模型依赖的解释器。

```sh
"$MODEL_PYTHON" -m replays.runtime.text_storage "$MODELS" "$BASES" /tmp/text-storage.json
python3 -m replays.scheduler.prefix_commitments "$MODELS" "$BASES" "$MODEL_PYTHON" /tmp/text-prefix-lending.json
```


## 外部扩散包从同卡语言模型借用空闲额度

RTX 5060 Ti 上先让 Qwen3.5-0.8B 处理 53 个 token。前缀树和页池共持有 79,036,416 字节。随后在两个独立的服务进程中分别回放以下竞争场景，每次都先建立同一个前缀。探针返回受控的空闲显存值，模型在真实 CUDA 设备上运行。

| 前台请求 | 派发所需 / 当时可授予 | 从前缀 / 从页池撤回 | 输出对照 |
|---|---:|---:|---|
| 冷启动三步 DDIM 去噪包 | 393 / 364 MiB | 28 / 1 MiB | 两个 latent 坐标与独立参考计算的最大绝对误差为 9.14 × 10⁻⁸ 以内 |
| 已预热的 Kev-0.8B 决策 | 860 / 852 MiB | 8 / 0 MiB | 选择 Marie，概率约 0.97576 |

两次撤回都保留了全部已分配字节；服务没有卸载模型或要求分配器物理回收。重复原请求均命中 48 个 token，输出与第一次一致。释放压力后，151 个 token 的输入触发前缀扩容，剩余额度欠款归零，随后重放命中 144 个 token。[跨模型执行记录](../replays/evidence/small-gpu/cross-architecture-cache.json)

将模型恢复到初始页额度为零的实例时，目标能把已授予前缀池的 1 MiB 空闲额度转给页池，整域额度不变。两个池都缺少额度时，同一快照在复制张量前被拒绝。Rust 调度测试另行验证了可选还款 10 MiB、下一步工作区 5 MiB 的场景：观测余量为 5 或 14 MiB 时直接步进，为 15 MiB 时还款与步进同时派发。恢复回归 · [准入回归](../src/platform/crates/dispatch/tests/admission.rs)

扩散回放命令如下，省略 `--diffusion` 可运行 Kev 场景。

```sh
python3 -m replays.scheduler.prefix_commitments "$MODELS" "$BASES" "$MODEL_PYTHON" /tmp/diffusion-cache.json --diffusion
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

三张 NPU 图常驻的制品数据共 232,488 字节，绑定的输入输出端口共 48 字节。常驻主存预算为零的计划在创建图之前返回额度错误。驱动和运行时还有额外开销，计划按 128 MiB 常驻上限测试。原有 MNIST-12 的 NPU 单图与双样本图已重新通过路由回归。[实测数据](../replays/evidence/intel-npu/cooperative-denoiser.json) · 双向迁移与并发回放

复现时，构建解释器需要 NumPy 和 OpenVINO，模型工作进程需要可加载 CUDA 前向的 PyTorch 解释器以及可访问的 Intel NPU 节点。`OUT` 为工作目录，`NPU_INCLUDE` 和 `NPU_LIB` 分别含 Intel 离线编译器头文件与库。采用系统已安装的 Level Zero 依赖时可省略 `--sysroot`。运行时由设备插件直接提交图。

```sh
mkdir -p "$OUT"
python3 src/products/muxrt/tools/build_intel_npu.py --sysroot "$NPU_SYSROOT"
g++ -std=c++17 -I"$NPU_INCLUDE" tests/fixtures/mnist12/compile_fixture.cpp -L"$NPU_LIB" -Wl,-rpath-link,"$NPU_LIB" -lnpu_driver_compiler -o "$OUT/compile_fixture"
LD_LIBRARY_PATH="$NPU_LIB" "$BUILD_PYTHON" tests/fixtures/npu_denoiser/build_fixture.py "$OUT/package" "$OUT/compile_fixture"
MUXRT_INTEL_NPU_LIBRARY_PATH="$NPU_LIB" python3 -m replays.plugins.npu_model_steps "$OUT/package" "$MODEL_PYTHON" "$OUT/result.json"
```

## 整数图端口的类型路由与主存额度

在 Intel Arrow Lake NPU 上，将不同元素类型的固定图注册为同一版本、同一任务的具名计划。七个小图均以 `[1, 8]` 为输入形状。服务仅凭调用输入选择正确计划，客户端无需提交计划 ID。SDK 直接装载指定计划时同样检查输入。整数图的 JSON 输入和输出全程按整数处理。测试覆盖 8、16、32 位有符号及无符号共六种整数类型，包括 −2,147,483,648、16,777,217 和 4,294,967,295。独立 SDK、共享服务、包内缓冲区调用均与整数参考排列逐元素一致，硬件忙碌计数均有增长。原有 FP32 请求省略类型时仍选中 FP32 图。

量化查表示例以 INT32 索引读取 8 个 INT8 表项。返回的有符号字节直接作为第二张图的输入，组合输出与独立查表和排列完全一致。边界测试覆盖错误符号、越界、浮点数、布尔值、错误类型以及显式空值。冷态不匹配请求未触发模型装载。设备插件只对接编译图的端口类型，权重编码和量化比例由制品及模型包解释。[真机数据](../replays/evidence/intel-npu/integer-ports.json) · 回放程序

| 输入、输出均为 256 × 1024 | 图文件 | 两个绑定端口 | 图文件与端口合计 |
|---|---:|---:|---:|
| INT8 | 24,424 B | 524,288 B | 548,712 B |
| INT32 | 25,048 B | 2,097,152 B | 2,122,200 B |

测试用 1 MiB 常驻额度检验下界。INT8 通过并完成 262,144 个元素的真机排列。对同形状 INT32，单图目标与包内调用目标都在生成目录时给出额度不足的原因。提高额度后 INT32 全部元素验证通过。手动缩减已分发计划的额度或篡改其端口类型，装载阶段都会拒绝。表中合计仅覆盖图文件和端口。实际部署的常驻额度还要容纳驱动、进程、编译图的执行资源和模型代码。

复现沿用上一节的设备驱动和离线编译器。运行整数测试的解释器只需 Python 标准库。

```sh
LD_LIBRARY_PATH="$NPU_LIB" "$BUILD_PYTHON" tests/fixtures/npu_integer/build_fixture.py "$OUT/integer-package" "$OUT/compile_fixture"
MUXRT_INTEL_NPU_LIBRARY_PATH="$NPU_LIB" python3 -m replays.plugins.npu_integer_ports "$OUT/integer-package" "$OUT/integer-ports.json"
```


### 架构无关的时限选路与合批

通过同一服务向三步 DDIM 模型包提交同一输入，NPU 已加载且正在处理另一个请求，GPU 未加载。为固定到达顺序，测试在 NPU 包入口对校准请求加入 240 ms 等待，对在途请求加入 120 ms 等待。两个版本均使用 2000 ms 的 GPU 冷启动提示、5 ms 的单步提示和 450 ms 的请求时限。设备上的去噪计算实际执行。这是一组受控竞争回放。

| 调度版本 | 客户端耗时 | 结果 |
| --- | ---: | --- |
| `5f918ca` | 968.03 ms | 启动 GPU，返回时限错误 |
| `4a3ceef` | 129.82 ms | 等待热 NPU 121.16 ms，完成三步，GPU 保持未加载 |

新路径相对独立参考的最大绝对误差为 0.0005831。占用者与待测请求共用的 NPU 忙计数在采样窗口内增加 4168 µs。模型包负责持有 latent 和推进时间步，选路仅使用通用计划、资源与耗时。另行复测外部模型包的精简安装、稠密及三比特剪枝扩散模型的 SDK 与服务输出，以及同版本 NPU 和 GPU 之间的安全点迁移。[对照原始数据](../replays/evidence/intel-npu/deadline-routing.json)

复现时按上文构建双设备 DDIM 包，指定能执行包的 Python 解释器，并将对照版服务编译为单独的可执行文件。

```sh
MUXRT_INTEL_NPU_LIBRARY_PATH="$NPU_LIB" python3 -m replays.scheduler.deadline_routing "$OUT/package" "$MODEL_PYTHON" "$OUT/deadline-routing.json" --baseline "$BASELINE_ENGINE"
```

调度回归另外覆盖热实例无空位、时限太短、无需等待、在途步超出估时、其他设备继续工作、同级请求按最迟启动时间排序及批宽为后续工作留时。未声明剩余步数的包只能预测下一安全点。完整流水线延迟与吞吐需要用对应业务负载另行测量。


### CUDA 图桶与同卡模型的显存借用

RTX 5060 Ti 上，Qwen3.5-0.8B 在 5443 MiB 逻辑显存上限内运行 48 token 的后台生成。前台 Kev-0.8B 在同卡提交决策请求，还需要 1 MiB 额度。对照使用同一个调度服务、同一份计划和权重，替换 Qwen/Kev 工作进程代码。两版都在后台生成中途执行了决策，答案为 Marie，后台生成与各自独立回放及跨版本对照逐 token 一致。回放代码 · [原始记录](../replays/evidence/small-gpu/graph-pressure.json)

| 指标 | `3d2ddac` 模型进程 | 图缓存可回收的模型进程 |
| --- | ---: | ---: |
| 移出常驻权重 | 36,705,280 B | 0 B |
| 调度器确认可再分配 | 35 MiB | 2 MiB |
| 回收前后 Qwen 常驻权重 | 1,504,789,184 → 1,468,083,904 B | 1,504,789,184 → 1,504,789,184 B |

本次回收的单行图含 2,048 B 静态输入和 2 MiB 分配器私有池。分配器保留量实际下降 4 MiB，账本按图所拥有的空间向下取整确认 2 MiB。图原先引用的 508,559,360 B 权重解除固定后仍由权重缓存持有。将缺口改为 96 MiB 时，执行器保留热图，回收 117 MiB 权重额度。还回放了分页池独立回收以及前缀缓存与图并存的路径。

通过服务和 SDK 检查了四档配置。单行桶设 0 MiB 时直接执行普通投影；设 1 MiB 时张量下界允许试捕获，实测私有池超额后销毁；设 3 MiB 时执行八次重放。三者返回同样八个 token。设 600 MiB 超过计划扣除权重额度后的空间，SDK 在装载时报错。设备插件测试还验证了两个不同桶共享权重时的回收顺序、最后一个读者退出后的解除固定、历史输出和模拟捕获 OOM 后的普通计算。额度回放

复现使用本机四个小模型清单中的 CUDA 文本计划和已构建的原生算子。以下命令在项目根目录运行，`MODEL_PYTHON` 需包含 CUDA 版 PyTorch，`OUT` 指向空的结果目录。

```sh
git archive 3d2ddac plugins | tar -x -C "$OUT"
python3 -m replays.runtime.weight_trim "$CATALOG" "$OUT/old.json" --graph-only --baseline-runner "$OUT/plugins/qwen/runner.py"
python3 -m replays.runtime.weight_trim "$CATALOG" "$OUT/new.json" --graph-only
python3 -m replays.runtime.weight_trim "$CATALOG" "$OUT/weights.json" --graphs
"$MODEL_PYTHON" -m replays.plugins.graph_admission "$CATALOG" "$OUT/buckets.json"
```

本版覆盖词表投影的独立图池和单进程单卡执行。各桶额度针对常驻分配器空间，捕获时的临时工作区和驱动对象仍需包含在部署计划整体预算中。


### 运行中恢复可选常驻对象

调度器为已释放对象分别记录实例、物理域、对象名和确认的整 MiB。授额和下一步共享一次设备派发；申请未获准时按原预算继续计算。工作进程可以明确拒收并保持原状态，此时撤回预留。进程退出时整份实例记录随该实例回收。[接口与使用](model-packages.md#外部模型包的可选常驻对象)

RTX 5060 Ti 上，用相同输入重放 Qwen3.5-0.8B 后台生成和 Kev-0.8B 前台决策，总预算 5443 MiB。三个场景均归还 2 MiB 图额度，Kev 选择 Marie，Qwen 输出的 48 个 token 逐个相同，权重持续驻留。[逐项数据](../replays/evidence/small-gpu/resident-renewal.json)

| 场景 | Kev 完成后的 Qwen 行为 |
| --- | --- |
| 基线 `bce9c82`，Qwen 工作区 700 MiB | 该实例持续使用普通投影，图占用保持为 0 |
| 当前实现，Qwen 工作区 700 MiB | 两个普通工作步后，用实测成本申请重建；在同一实例收回 2 MiB，图恢复到 2,099,200 B |
| 当前实现，Qwen 工作区 859 MiB | 保留工作区后只剩 2 MiB，低于恢复所需的 4 MiB 空间。48 个后续工作步均走普通路径 |

恢复门槛中的 4 MiB 由 2 MiB 授额和 2 MiB 空闲余量组成。GPU 插件还用上次捕获耗时作为最短冷却时间。两次使用和等额余量是这版策略的选择。这里验证的是预算和计算结果，用户负载的延迟收益需单独测量。

直连 Rust SDK 在同一实例使用 16 MiB KV 池和单行图。图被回收后总池额度为 17 MiB，宿主重新授予该对象 2 MiB 后恢复到 19 MiB，最后输出等于独立运行。超额和重复授予均返回错误。Rust 调度测试还覆盖重建耗时超过请求时限、缺乏重建估时、未知对象和不完整的实际占用报告。[SDK 示例](../src/products/muxrt/examples/renew_resident.rs)

仓库外的单次前向包以主存中 8 MiB 的匿名映射保存可重算的查找表。另一模型进入时，包实际解除映射，实例额度由 32 降到 24 MiB。后续同任务请求的普通计算和恢复查表都返回 21。该回放包含插件拒绝一次恢复，以及调用方在另一次授额确认前取消请求。两次撤销后额度均可继续使用，同一进程最终恢复到 32 MiB。外部包回放

在项目根目录使用与上节相同的模型清单和 CUDA Python 环境运行以下命令。旧版基线由 `bce9c82` 的服务、工作进程及同版本 `replays/runtime/weight_trim.py --graph-only` 生成。

```sh
python3 -m replays.runtime.weight_trim "$CATALOG" "$OUT/renew.json" --graph-only
python3 -m replays.runtime.weight_trim "$CATALOG" "$OUT/hold.json" --graph-only --hold-graph
"$MODEL_PYTHON" -m replays.plugins.graph_admission "$CATALOG" "$OUT/admission.json"
python3 -m replays.scheduler.package_resident_grant "$OUT/package.json"
```

## 独立部署清单加载多文件模型

需求提交 `4301346`，实现与回归提交 `878bf6a`。目录生成器通过 `muxrt_model.json` 的 `entrypoint` 找到模型包内的工厂函数。回归包将 GPU 去噪器、入口和权重分开存放，包内通过跨目录相对导入调用前向实现。模型代码中没有部署声明。

在 RTX 5060 Ti 上，独立服务执行了三个 DDIM 时间步。删除临时源模型目录后，直连 Rust SDK 从已安装制品复算，两个入口得到相同 latent。相对独立标量参考计算的最大绝对误差为 `9.14e-8` 以内。更改入口源码会生成新版本，CUDA 计划的文件子集漏列入口时，目录生成失败并给出原因。另已复跑原有 ABI 1 单文件声明、精简安装及合批测试。此次独立清单实测覆盖 CUDA 小型去噪图。[GPU 结果](../replays/evidence/small-gpu/manifest-model.json)

```sh
python3 -m replays.plugins.manifest_model "$MODEL_PYTHON" "$OUT/manifest-model.json"
python3 -m replays.integration.packaged_models "$MODEL_PYTHON" "$OUT/legacy-models.json"
```

## 排队、在途与超时结算

调度与服务提交 `b7e1d89`，GPU 回放与原始结果提交 `cafa434`。参考 vLLM 将排队、首次调度和端到端耗时分别采集的方式，本项目用执行器往返和插件安全点度量多种任务。资源账本、时限预测和请求结算由自研调度器完成。[vLLM v0.10.2 请求统计定义](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/metrics/stats.py#L52-L81)

同一 RTX 5060 Ti、模型包、输入和到达顺序顺次回放基线 `3d8ccc2` 和新服务。为稳定构造竞争，测试在模型进程的首次去噪步前等待 480 ms，随后执行真实 CUDA 前向。共享服务先用同任务的独立请求校准热态耗时。

| 请求 | 时限 | 新服务结果 |
|---|---:|---|
| 排队请求 | 100 ms | 等待约 100.07 ms，从未占用会话，工作耗时 0 ms。尽管该任务没有热态首次派发样本，当前设备约 476 ms 的预计占用已经足以报告风险 |
| 在途请求 | 240 ms | 到期时检查到会话仍持有预留。去噪步结束后完成取消，约 483.30 ms 结算。回执保留去噪和取消两段轨迹 |

基线日志仅记录两个请求超时。新服务在时限到达前为两者各记录一次风险，终结日志与调用方回执的计时相同。两个请求结束后，账本中会话归属数为零；后续三步去噪正常完成，与独立标量参考的最大绝对误差为 `9.14e-8` 以内。调度回归另外覆盖冷启动的未知估计、同批非首行的在途状态、同阶段尾部估计，以及超时后到达的输入边界和输入拒绝回执。已复测 NPU 热实例与 CUDA 冷实例竞争，450 ms 时限下 130.43 ms 返回 NPU 输出，GPU 保持未装载，设备权限已恢复。[受控 GPU 对照](../replays/evidence/small-gpu/deadline-outcomes.json) · [跨设备选路复测](../replays/evidence/intel-npu/deadline-outcomes-routing.json)

```sh
python3 -m replays.scheduler.deadline_outcomes "$MODEL_PYTHON" "$OUT/deadlines.json" --baseline "$BASELINE_ENGINE"
```

## 比较迁移至副本和主存换出

调度实现提交 `f2b6a27`，GPU 回放与原始数据提交 `ed3d371`。设计参考了 vLLM 旧调度器在显存不足时按序列组能力选择重算或交换的实现。本项目在多实例调度层分别校验兼容副本与主存路径，并从已确认的搬运学习耗时。模型侧只需提供兼容快照和安全点。[vLLM v0.6.6.post1 抢占与交换实现](https://github.com/vllm-project/vllm/blob/v0.6.6.post1/vllm/core/scheduler.py#L1388-L1465)

回放在 RTX 5060 Ti 上运行。共享调度服务的逻辑显存预算为 850 MiB。一个后台会话固定在副本，另一个可以迁移或换出，前台请求在两个后台会话均等待追加输入时到达。先用独立请求采集同阶段的迁移、整组换出和恢复耗时。所有运行使用真实 CUDA 去噪前向，在指定场景仅为目标副本的快照导入增加可控等待。表中时间是该次回放的测量值。

| 场景 | 目标导入额外等待 | 实际选择 | 前台首次派发 | 前台完成 |
|---|---:|---|---:|---:|
| 旧版 `d50bd02`，慢副本 | 3500 ms | 副本迁移 | 3773 ms | 4589 ms |
| 新版，正常副本 | 0 ms | 副本迁移 | 242 ms | 1052 ms |
| 新版，慢副本 | 3500 ms | 主存换出 | 263 ms | 1079 ms |
| 新版，前台时限 1296 ms | 500 ms | 主存换出 | 276 ms | 1093 ms |

最后一项中，可用于释放设备的预计时间为 566 ms。副本迁移连同退出预计需要 771 ms；主存换出预计需要 270 ms，后续后台恢复另需约 706 ms。两条后台会话均恢复到与同版本模型连续计算逐项相同的 latent，前台输出与独立执行一致，结束后会话、主存快照和在途搬运的归属数均为零。单元回归另验证宽松时限、紧时限及轮转策略。此回放尚未度量共享传输链路的长期竞争。[完整结果](../replays/evidence/small-gpu/placement-cost.json)

另行顺次复测两个 Qwen 工作实例与 Kev 前台请求。迁移启用和关闭时，两条 64-token 结果各自与独立生成一致，Kev 分类一致。整组换出时两条会话分别保存约 19.7 MB 的状态；从主存恢复后，各自生成的 40 个 token 与独立参考完全相同。三步去噪器在 Intel NPU 与 CUDA 之间双向续算，NPU→CUDA 和 CUDA→NPU 与参考计算的最大绝对误差分别为 0.000261 和 0.000584 以内。双设备这项回归使用显式迁移，同卡回放验证自动成本选择。[模型与设备回归数据](../replays/evidence/small-gpu/placement-regressions.json)

```sh
python3 -m replays.scheduler.placement_cost "$MODEL_PYTHON" "$OUT/placement-cost.json" --baseline "$BASELINE_ENGINE"
```

## 常驻副本之间的跨设备自动选路

实现提交 `5a460a6`，真机回放和原始结果提交 `9e39db1`。参考 llama.cpp 的设备插件接口，算子可执行性和缓冲区类型兼容性由具体后端判定。本项目由模型包与设备插件声明计划和快照兼容性，全局调度器在可行副本之间比较整组状态搬运样本。[llama.cpp b12723 设备接口](https://github.com/ggml-org/llama.cpp/blob/b12723/ggml/src/ggml-backend.cpp#L948-L955)

RTX 5060 Ti 的逻辑预算为 850 MiB。源 CUDA 实例上有一个待输入会话，另一个 CUDA 实例和 Intel NPU 实例各持有一个固定会话。前台模型需要同一张 GPU。每次测试用独立会话校准指定方向的导出、导入和源状态释放耗时，再通过相同到达顺序触发自动迁移。各候选都是同一版本的三步去噪模型，默认顺序优先第二个 CUDA 实例。下表中的 600 ms 为测试加在目标快照导入中的可控等待。

| 回放 | 本地 CUDA 搬运估时 | NPU 搬运估时 | 实际迁入 | 前台首次派发 |
|---|---:|---:|---|---:|
| 旧版 `7a78947`，本地慢 | 未比较 | 未比较 | CUDA | 874 ms |
| 新版，两端正常 | 0.99 ms | 0.59 ms | NPU | 266 ms |
| 新版，本地增加 600 ms | 602.08 ms | 1.37 ms | NPU | 274 ms |
| 新版，NPU 增加 600 ms | 0.87 ms | 600.99 ms | CUDA | 282 ms |
| 新版，本地增加 600 ms，仅校准 NPU | 无样本 | 0.66 ms | CUDA | 875 ms |

每组都核对了三个去噪时间步的执行计划、设备和最终数值。受控慢 CUDA 时，活动会话先在源 GPU 执行第一步，迁入 NPU 完成余下两步；续算窗口内 NPU 的硬件忙计数增加 1556 µs。与独立标量参考相比，NPU 续算最大绝对误差为 0.000584 以内，CUDA 续算为 9.14e-8 以内。结束时会话、主存快照和在途搬运归属全部释放。本机测试权限已恢复。Rust 回归另覆盖组内两个不同阶段、部分样本缺失以及有历史样本但剩余会话名额不足的目标。同卡的主存换出与副本迁移成本回放也重新通过。[跨设备真机记录](../replays/evidence/intel-npu/automatic-replica-routing.json)

复现时使用包含 CUDA 和 Intel NPU 兼容目标的 DDIM 包、已配置设备依赖的模型解释器和前一版服务二进制。

```sh
python3 -m replays.scheduler.replica_routing "$PACKAGE" "$MODEL_PYTHON" "$OUT/replicas.json" --baseline "$BASELINE_ENGINE"
```

## 架构无关模型包在三个应用入口的验收

同一份三步 DDIM 包通过原生 HTTP、共享服务和离线 Rust SDK 完成推理。同设备三个入口的输出逐值相等。CUDA 输出与独立标量计算的最大绝对误差为 9.14e-8 以内，Intel NPU 为 0.000584 以内。查询模型列表与实例时两端均保持未装载。测试使用两个 latent 坐标，度量的是推理与调度正确性。完整文生图流水线与图像质量留待对应模型验收。[结果](../replays/evidence/intel-npu/http-model-packages.json)

通过原生 HTTP 在 GPU 完成第一步，保留会话等待引导输入。零暂存额度的迁移按预期遭拒。使用 1 MiB 上限导出 10 字节模型状态后，在 Intel NPU 接受第 0 片输入并完成剩余两步。续算期间设备忙计数增加 1835 µs。核对了错序输入拒绝、最终三步的实际计算设备及结束后的请求资源归属，测试结束时已校验设备节点权限恢复。硬件回放

仓库外的增量测试包在聊天任务中请求追加输入。旧网关在 OpenAI 和 Anthropic 两条单次请求端点分别返回 502，各遗留一个活动会话。修正后均返回 422，资源账本中的活动请求归零。原生端点使用自动或应用指定的 ID 均可续算。协议回归

## 外部模型包按设备预热与冷启动

从 `fe5478f` 的目录生成器部署同一份仓库外 CUDA 模型，目标中的 `warmup` 被丢弃，首个请求报告图尚未准备。现版本由包在获准启动时捕获 CUDA Graph。单次前向计划按需装载，步进计划提前装载，两组输入的输出分别为 `[6, 0]` 与 `[-7, -3]`，逐值等于包外标量点积。离线 SDK 与服务首个有效请求的输出相等。常驻预算 512 MiB、启动临时预算 64 MiB，在 GPU 总额度 575 MiB 的对照中预热被跳过，资源账本为空。错误的预热形状只使相应实例失败。[GPU 回放](../replays/evidence/small-gpu/package-warmup.json) · 测试入口

按需装载的实例将预热回执和普通加载回执分别保留。测试在冷启动后先提交错误宽度的请求，预热回执中的输入与输出缓冲仍记录为 20 字节。调度器把失败步之后可确认的实际占用降为零，直到下次成功步进再次报告 20 字节。这里度量的是两块缓冲的张量存储，设备上下文和 CUDA Graph 分配器有额外开销。离线 SDK 另有不依赖 GPU 的回归，覆盖数值零预热配置、缺少钩子的明确拒绝和省略配置时可正常装载。[SDK 回归](../src/products/muxrt/tests/sdk_package_warmup.rs)

Intel NPU 的 MNIST-12 单图计划先用全零图像预热。用户提交样本前，硬件忙计数增加 1080 µs，预热回执确认一次图提交。首个用户样本由同一进程完成第二次提交，分类为 3，十个分数与参考值的最大绝对误差为 0.05234 以内。直接 SDK 和共享服务返回相同分数。另一计划因预热形状不兼容而失败，健康计划继续处理请求。单图、双图既有回放通过，NPU 节点临时权限在测试后恢复。[NPU 记录](../replays/evidence/intel-npu/native-warmup.json) · 测试入口

## 已编译模型作为独立模型包

使用旧目录生成器 `bf81929` 重放只含 C++ 可执行文件、权重和 JSON 清单的 CUDA 包，目录生成失败并要求 Python 入口。新目录生成器从目标的 `native_worker` 生成程序角色。用无效的模型 Python 路径部署同一程序的两个压缩版本，在 RTX 5060 Ti 运行。分别保留输入列 `[0,2]` 和 `[0,1,3]`。三组输入的六个结果与独立稠密矩阵点积逐值相等。量化解包发生在模型的加载函数，设备乘法使用 FP32。这个用例验收接入与正确性，性能需另行测量。

服务在首次调用时从回环 HTTP 获取一个程序、一份共同清单和两份权重。核对了两个工作进程的实际可执行路径及安装权限。移除源目录并关闭制品服务后，直接 Rust SDK 仍能运行两个版本。另用空缓存尝试加载校验值不符的二进制，安装阶段返回摘要错误。多步 C++ 会话向客户端交付中间值，错序或错误宽度的分片可重试。另一会话可在等待期间取消。杀死同 GPU 上另一个版本的进程后，原会话从首次采样继续，累计 `[-65.5,21]`，与离线 SDK 相同。结束后资源账本中已无请求持有者。[GPU 结果](../replays/evidence/small-gpu/native-model-package.json) · 回放脚本

Intel NPU 以同一原生制品入口安装 MNIST-12 的 C++ 工作进程与编译图。设备插件校验图签名，返回匹配条件、图选项及驱动库环境。从进程实际路径核对安装程序摘要。预热期间硬件忙计数增加 962 µs，首个用户样本在同一进程完成第 2 次提交，分类为 3。删除包来源的程序与图后，从缓存加载的 SDK 输出与共享服务逐值相同。已重新运行原设备后端路径，设备权限在测试后恢复。[NPU 结果](../replays/evidence/intel-npu/packaged-native-worker.json) · NPU 回放

## 原生 C++ 的连续合批与批后常驻池确认

在 RTX 5060 Ti 上回放剪枝投影包，旧 C++ 驱动在装载宽度为 4 的计划时报告只支持宽度一。新驱动采用同一 Rust 调度器选宽。分别提供 8、9、11 MiB 的运行工作区，固定每批宽度的需求为 8、9、10、11 MiB，启动阶段在此次回放中预留 8 MiB。结果如下。每一栏各提交八个请求，其中一个含错误宽度的输入。七个有效结果均与包外稠密点积或逐步求和逐值一致。

| 可用工作区 | 实际最大批宽 | 八个单次前向请求 | 八个不同长度的多步请求 |
|---|---:|---|---|
| 8 MiB | 1 | 逐条前向 | 逐条步进 |
| 9 MiB | 2 | 4 次批量矩阵乘 | 10 次批量矩阵乘，另有单行步进 |
| 11 MiB | 4 | 2 次批量矩阵乘 | 6 次批量矩阵乘，另有单行步进 |

批量算子由示例模型调用 cuBLAS SGEMM。核对每次调度的预算、参与行的算子调用序号与有效行数。另通过共享服务在一个 640 步请求执行期间加入 5 步请求，短请求后四步与长请求共享四次矩阵乘，短请求先结束。两项输出均正确，结束时请求所持额度归零。上述计数用于验证真实合批与准入，吞吐增益还需按实际模型和输入长度测量。[真机记录](../replays/evidence/small-gpu/native-batching.json) · 测试脚本

旧调度器在同一批内先处理错误行或先处理成功行，可能分别保留 1 MiB 或零字节的已确认池存储。新版遇到失败行后统一撤回行内确认，再接受工作进程在完成整批后的独立回执。GPU 回放将两个无效请求排进同一批，旧服务在批后可确认的缓冲为零，新服务正确记录模型仍然保留的 16 字节输入与输出缓冲。该数字只计两块张量存储。协议测试另核对部分行拒绝、整个回调抛异常、结果数不匹配、等待输入会话的保护，以及局部故障后其他会话续算。C++ 协议回归 · [Rust 资源准入回归](../src/platform/crates/dispatch/tests/admission.rs)

## Intel NPU 按预算合并独立模型请求

本机 Intel NPU 在同一模型实例装载 MNIST-12 单样本图和双样本图。向调度器依次提交 16 个带单样本形状的请求，交替使用官方图像及其镜像，其中一个请求的最后一个像素为无效值。每次回放有 15 个正确结果和 1 个逐行错误。单样本输出与官方图像的参考分数通过容差检验，原图与镜像的结果可区分。双样本执行的每一行与对应单样本执行的十个分数逐值相等。

| 可用工作区 | 执行批宽 | 图提交次数 | 单次回放累计提交并等待时间 |
|---|---:|---:|---:|
| 8 MiB | 1 | 15 | 9976 µs |
| 16 MiB | 2 | 8 | 7587 µs |

两图的制品共 250416 字节，绑定的输入输出缓冲共 9528 字节，统计范围为保留的二进制与张量。混合批中用有效行填充被拒绝的槽位，随后只返回有效行的计算结果。整批无效时设备提交数为零。上表是一次正确性回放的设备调用计时，包含等待，不含排队和数据编解码。另复测按原始输入形状选择单图或双图的 SDK 与服务，以及原先单图的预热流程。[实测记录](../replays/evidence/intel-npu/native-batching.json) · 真机回放 · 离线端口和预算回归

## 大输入停读时的实例隔离与设备周转

在本机 Intel NPU 队列上预热 MNIST-12 分类器。另一个故障注入插件取得同一队列后，在读入 1 MiB 请求前停顿 1600 毫秒。其命令超时配置为 400 毫秒。观察到管道已开始传输，再发送分类请求。故障插件模拟输入停读，分类计算在真实 NPU 上执行。

| 同一到达顺序 | 故障请求 | 后续分类端到端 | 完成后资源账本 |
|---|---|---:|---|
| 基线 `b716a7c` | 停顿后返回成功 | 1607.59 ms | 两个实例均常驻 |
| 修复后 | 写入 `open` 期间超时 | 404.92 ms | 仅分类器常驻 |

两次回放内分类器均沿用各自预热的进程，图提交序号增加一次，输出十个分数与对照逐项相等。修复后通过进程号和资源账本核对了故障进程已回收。表中为各一次注入测试的端到端观测。直连 SDK 另测了整条管道停读，以及写入和等待回执分别短于时限但合计超时的情况。两种情况下，保留在应用中的旧执行器均拒绝继续派发。通过流式 Whisper 的 176000 个音频样本回归，同卡 BGE 在音频块之间完成，最终转写和整段执行逐 token 相等。[NPU 对照记录](../replays/evidence/intel-npu/worker-timeout.json) · NPU 复现 · [SDK 回归](../src/products/muxrt/tests/sdk_worker_timeout.rs) · 音频回放

## SDK 与共享服务并发获取同一设备制品

两个直连 SDK 进程和一个共享服务使用同一空缓存。三份清单指向不同 HTTP 地址，图内容和权限一致。服务端暂缓首个响应，确认后两个调用方均已开始安装各自的清单，再从独立 SDK 冷装载另一份权重并完成 CPU 推理。此场景验证共用磁盘缓存时不同对象可并行安装。NPU 执行采用本机 Intel AI Boost 与 109944 字节的 MNIST-12 编译图。

| 回放 | 同一图的 HTTP GET 次数 | 结果 |
|---|---:|---|
| 基线 `c79f12a`，正常响应 | 3 | 三个调用分别下载 |
| 新版本，正常响应 | 1 | 三个调用复用已校验的图 |
| 新版本，持续分片传输超过配置的 1 秒停滞窗口 | 1 | 完整图校验通过，推理正常 |
| 首个响应包含错误字节 | 2 | 首次摘要校验失败，一名等待者接续，另一名复用 |
| 首个来源连接后停传 | 2 | 首次获取超时，等待者从自己的来源取得完整图 |
| 首个安装进程在写入部分文件后被终止 | 2 | 等待方重新下载，后续检查无遗留的部分文件 |

每组分别验证了共享服务的设备提交、NPU 忙计数增加、SDK 与服务输出逐项相等，以及原始发布清单可再次从缓存运行。分类器十个分数与公开测试样本在既定容差内相符。另在 RTX 5060 Ti 复测两份剪枝布局不同的原生包，共同的可执行程序只下载一次，两套权重分别安装并可离线执行。下列命令可先回放 CPU 测试，再用配置了驱动路径、ONNX 和 NumPy 的测试环境运行 NPU 版本。[NPU 记录](../replays/evidence/intel-npu/concurrent-install.json) · GPU 回归脚本

```sh
python3 -m replays.integration.concurrent_install /tmp/cpu-install.json
python3 -m replays.integration.concurrent_install /tmp/npu-install.json --mnist "$MNIST_NPU_FIXTURE"
```

两个命令均可追加 `--baseline-sdk /path/to/old/stream_input --baseline-engine /path/to/old/edge` 复测基线。

## 下载期间同设备热请求的调度

将同一组 MNIST-12 输入和权重部署为两个执行计划，一个实例完成加载后留驻 Intel NPU，另一个计划需要从本地 HTTP 测试源取得编译图。服务端收到 GET 后暂缓发送正文，再向同一服务提交热实例请求。两组主存额度均按引擎资源账本设置。编译图的十个分数核对公开样本，热请求的进程号和递增的图提交序号也逐次核对。

| 主存额度 | 基线 `c87b319` 在 GET 期间的行为 | 新版本在 GET 期间的行为 |
|---|---|---|
| 209 MiB，可同时留驻两个实例 | 冷计划已占用工作区和会话额度，热请求等待 | 冷计划显示安装中，热实例在源端发送正文前完成请求 |
| 113 MiB，只容得下一个执行中的实例 | 驱逐热实例后开始下载，热请求等待 | 热实例持续驻留并执行；账本中只有热实例常驻额度 |

两个预算下，允许自动选路的请求在下载期间都由热实例完成。113 MiB 时另行取消冷请求并复用请求 ID，一项 80 ms 时限的冷请求在首次派发前到期。允许 HTTP 传输完成后查到冷计划已安装、实例尚未加载，再次调用才启动该实例。每组回放均只有一次 GET。[真机记录](../replays/evidence/intel-npu/staged-activation.json) · 复现脚本

调度器回归还验证了一个工作步已经占用设备时开始安装、安装成功后按当时的额度重新准入，以及安装失败后固定计划返回错误、自动路由改选兼容计划。可用的备选计划全部失败时，零退避设置下的单次请求也会结束。预热安装失败有独立回执，预热队列可继续推进。[调度器回归](../src/platform/crates/dispatch/tests/admission.rs)

## 扩散采样作为普通前向或可调度步骤

在 RTX 5060 Ti 上，将相同的两通道、3 bit 权重和三步 DDIM 计算分别封装为两个外部模型包入口。普通前向只对外声明任务 `apply`，直接接收并返回数值数组，把迭代和状态清理留在模型内部。该包省略模型名，在计划中声明输入根数组最多有两个元素。三元素请求在实例装载前被拒绝。协作入口在每个时间步交回执行权。两者分别经共享服务运行，随后删除源目录，由独立 SDK 进程加载已安装的版本。四次调用均得到相同的两个 latent 坐标，与独立双精度参考值的最大绝对误差为 9.14 × 10⁻⁸ 以内。服务轨迹分别为 1 个 `calls` 单位和 3 个 `noise_steps` 单位。这个小型回归模型验证模型包边界和调度粒度。模型包回放 · [GPU 输出和参考值](../replays/evidence/small-gpu/manifest-model.json)

再将两种入口放进同一包版本。两个 CUDA 计划共享同一个 3 bit 权重文件，整次前向计划继承包级入口，逐步计划声明独立装载函数并仅安装所需源码和权重。按任务提交，服务分别选择对应计划，记录 1 次调用和 3 个去噪步。两条路径经服务与独立 SDK 得到逐元素相同的 latent。第三个计划漏列入口模块，目录生成时拒绝该计划，其余两条仍可调用。[同版本逐计划结果](../replays/evidence/small-gpu/manifest-model.json)

## 冷计划从本机安装或按需下载

同一个服务在两个设备计划均未装载时接受 SDK 后续写入的缓存。旧版在本地可用时仍下载一个额外配置。新版在已安装版本和跨来源共享对象两种情况下均直接使用本地计划。将缺失制品的预计传输时间分别设为 2 ms 和 200 ms，服务分别选择远端和本地。这两个数是用于验证策略的配置值。固定远端的请求等待下载时，另一个自动请求能使用本地计划先完成；即使 SDK 在该请求入队之后才写入缓存也能完成。将远端配置设为 HTTP 503 后，本地路径仍返回与 SDK 一致的输出，固定远端的请求返回制品错误。相同回放通过宿主 CPU 和 Intel NPU，两者均对照独立计算结果。每次 NPU 自动请求均提交原生图，设备忙碌计数增加。[真机记录](../replays/evidence/intel-npu/cache-routing.json) · 回放

独立参考了 Hugging Face Hub 对版本目录、可共享文件对象的区分，以及只读本地查询的语义。本项目按引擎自己的制品清单和已安装目录做探测，安装、调度和策略均使用仓库中的实现。[Hub 缓存说明](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache)

## 工作进程在两条命令之间退出

在 RTX 5060 Ti 上启动两个独立的去噪模型进程。为服务配置 1536 MiB 主存预算，各实例预留 768 MiB，一个实例保留两条等待输入的会话，另一个保留一条。第三个计划的请求已被服务接受，正在等额度。测试只向自己创建的服务子进程发送 SIGKILL。

| 可观测结果 | 基线 `e940728` | 实现 `0765731` |
|---|---|---|
| 故障实例和额度 | 1.5 秒观测结束时仍显示 ready，账本保留该实例 | 服务确认子进程退出并回收，在无新客户端命令时推进原队列 |
| 已排队的第三个模型 | 仍在等待 | 无需重提，输出与控制请求逐项相等 |
| 其余会话 | 基线到等待观测结束为止 | 健康进程原地继续，输出与控制请求一致；故障会话下一次追加取得退出信号与计划名，复用另一条会话的 ID 可正常重启 |
| 全部会话结束后再次终止驻留实例 | 未测 | 无新命令时也能回收，健康实例仍可执行 |

主存数字是调度预算。程序同时核对了操作系统的子进程状态、服务账本和实际 GPU 输出。宿主进程隔离、Qwen 在执行中退出时 Whisper 流继续运行、GPU 会话迁移和 Intel NPU 命令超时均另外回放通过。[GPU 对照记录](../replays/evidence/small-gpu/idle-worker-exit.json) · 回放脚本

参考了 vLLM v0.10.2 的 `MultiprocExecutor.start_worker_monitor`。它用工作进程的退出通知监控一个并行执行组。本项目以独立的模型实例为故障边界，复用调度循环，在获取该子进程的退出状态后结算其账本。[vLLM 源码](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/executor/multiproc_executor.py#L121-L146)

## 计算队列离线、会话隔离与恢复

在 RTX 5060 Ti 和 Intel Arrow Lake NPU 上用同一份三步扩散模型包回放。通过暂时替换 NPU 插件的状态报告注入故障。健康采样仍调用原生 NPU 探针，所有去噪工作均在实际设备上执行。基线 `5c0606f` 始终沿用目录中的设备状态；提供方切换为离线后，固定 NPU 的请求仍能进入 NPU 实例。

| 注入或竞争条件 | 观察到的行为 |
|---|---|
| 首次探针被暂缓 | 90 毫秒时限的请求在排队中到期，首次派发时间为空、无 NPU 资源归属 |
| 探针命令失败 | 已打开的 NPU 会话暂停，GPU 继续执行自动请求。取消一条 NPU 会话后账本释放其会话额度，另一条在重新采样成功后从原位置完成 |
| 提供方明确报告 NPU 离线 | 旧实例退出后归还主存额度，等待追加输入的会话收到含设备原因的故障回执；指定 NPU 计划的新请求收到相同的设备原因。已有 GPU 会话继续完成 |
| 恢复 | 同版本模型重新装载到 NPU，三步输出与独立双精度参考的最大绝对误差为 0.000584 以内。故障期间的自动请求走 GPU，误差为 9.14 × 10⁻⁸ 以内 |
| 正在执行的命令横跨离线与恢复 | 调度器协议回放确认，旧命令先结算，再回收该实例，新请求保留队列位置。设备故障不会计入模型重启退避；另一台设备上的进程退出也不会结算无关请求 |

这次验证覆盖插件报告到调度、回收和重新装载的路径。操作系统驱动的真实复位未做注入。周期采样能发现采样时可见的设备状态，两次采样之间发生并恢复的硬件故障还依赖执行器命令报告。[双设备记录](../replays/evidence/intel-npu/compute-health.json) · 回放脚本

设备健康的职责划分参考 Kubernetes 设备插件 `ListAndWatch`，由设备提供方报告队列变化。这里的端侧调度器独立实现同一模型的重新选路、在途命令结算、实例重新装载和共享主存记账。[设备插件及健康报告](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/#device-plugin-and-unhealthy-devices)

## 长预填充与前台请求共用 GPU 时的单步预算

在 RTX 5060 Ti 上同时驻留 Qwen3.5-0.8B 和 Kev-0.8B。Qwen 的输入为 228 个 token，最多生成 5 个 token，采用 16 token 的 KV 页，部署块长上限为 96。服务预热两个模型，每组串行重复五次；每次均在 Qwen 忙碌后提交较高优先级的 Kev 决策。表中等待时间从 Kev 被服务接受至首次派发，后台耗时包括交还 GPU 的时间。

| 服务与配置 | 第一次回放的 Qwen 预填充分块 | Kev 等待中位数 | Qwen 端到端中位数 |
|---|---|---:|---:|
| 基线 `373e6b5`，清单写入 30 ms | 96、96、36 | 51.23 ms | 562.66 ms |
| 新服务，固定块长 | 96、96、36 | 51.23 ms | 546.95 ms |
| 新服务，30 ms | 39、41、43、44、44、17 | 29.69 ms | 587.40 ms |
| 新服务，3000 ms | 96、96、36 | 52.59 ms | 564.15 ms |

四组的贪心生成 token、用量和终止原因相同。Kev 的决策选项一致；改变块长会改变浮点计算的分组，每组相对本组独立决策的最大概率绝对差为 0.001475 以内。在另一条回放中，先确认已有 Qwen 会话生成了首个 token，再提交长提示。30 ms 配置下，新请求的 6 次预填充之间穿插了 5 次原会话的解码，两条输出均与对照一致。以上时间来自指定模型和本机负载。设备上另有桌面进程，测量未独占整卡。[GPU 实测数据](../replays/evidence/small-gpu/prefill-slice.json) · 复现脚本

通用模型包另用外部逐批求和模型复测。SDK 和服务都能让模型在 2 ms 提示下自行选择每步处理两条读数，交付相同的总和。未配置时间片时，一个共享队列上的高优先级请求仍可约束当前模型的下一步；异设备请求在调度器测试中独立推进。原生 C++ 会话通过带小数毫秒的钩子回放，原生 NPU 分类器通过兼容路径对照参考输出。外部模型测试 · 原生协议测试

研究参考了 Sarathi-Serve 对预填充分块和解码等待的分析。本项目把可用时间传给模型包，生成插件持有块长、分页需求和递归状态；决策、扩散及其他模型可以各自定义可拆分的工作单位。[OSDI 2024 论文](https://www.usenix.org/conference/osdi24/presentation/agrawal)

## 在现有缓存额度内推进预填充

RTX 5060 Ti 上的 Qwen3.5-0.8B 处理 241 个输入 token，最大块长为 241，页宽为 16，池上限为 32 MiB。回放固定调度器的逻辑预算，设备采样继续开启。第一组给实例 1 MiB 初始页额度，整机没有额外可授额度。第二组从零初始额度启动，整机留 1 MiB。使用 `1579727` 的文本工作进程，两组在首步均因申请整个块而失败。当前版本在两组均可完成。调度器用同一授额协议，插件按该模型实际各层的页大小选取块长。

| KV 格式 | 1 MiB 内首批完成 | 完成时的池额度 | 相对同格式单块对照的最大 log 概率绝对差 |
|---|---:|---:|---:|
| BF16 | 80 token | 3 MiB | 0.01726 |
| 每 token、每 KV 头 INT8，含 FP32 缩放因子 | 160 token | 2 MiB | 0.00126 以内 |

两种布局各自的首选 token 都与足额对照相同。误差取首选项 log 概率与其余词表总概率的 log 值两者的最大差。给足可用额度时，零初始额度请求在一次授额后整块运行，两项数值都与对照相同。

另在 2,959 MiB 的整机 GPU 调度预算下，让一个 3 bit 扩散模型会话在第一步去噪后等待输入。此时到达的 BF16 文本请求最少需要 1 MiB，整块需要 3 MiB，可授予 2 MiB。调度器先授予 2 MiB，处理 160 个 token。余下 81 个 token 再需 1 MiB。在 `98310e3`，调度器将扩散会话换出到主存。在 `4c0a675`，文本实例回收可重载的权重，账本确认 35 MiB，KV 页回收量为零。按整个张量回收产生了超过缺口的释放量。扩散会话保留在 GPU，追加输入后得到与独立运行完全相同的 latent。两种调度方式的文本输出也一致。这次回放验证准入、状态与数值，未测量反复回收权重对长期吞吐的影响。[原始轨迹摘要](../replays/evidence/small-gpu/prefill-cache-budget.json) · 回放脚本

在仓库根目录设置模型路径 `QWEN`、具有 CUDA PyTorch 的解释器 `MODEL_PYTHON` 和输出目录 `OUT` 后，可复测当前实现。历史对照另支持传入 `--baseline-runner` 指向从 `1579727` 导出的完整插件目录下的 Qwen 入口，以及 `--baseline-service` 指向用 `98310e3` 构建的服务。

```sh
for fmt in native int8-token-head; do
  python3 src/products/muxrt/tools/catalog.py "$QWEN" --gpu-only --python "$MODEL_PYTHON" \
    --context 512 --chunk 241 --kv-page-tokens 16 --kv-format "$fmt" \
    --kv-pool-mib 32 --kv-initial-mib 1 > "$OUT/$fmt.json"
done
python3 src/products/muxrt/tools/catalog.py src/products/muxrt/examples/latent_denoiser --gpu-only --python "$MODEL_PYTHON" > "$OUT/peer.json"
python3 -m replays.scheduler.prefill_cache_budget "$OUT/native.json" "$OUT/int8-token-head.json" \
  --denoiser-catalog "$OUT/peer.json" --report "$OUT/prefill-cache-budget.json"
```

## 按权重张量回收与持续推理

RTX 5060 Ti 上的逻辑预算固定为 2,959 MiB，一个扩散会话完成第一步去噪后等待输入。Qwen3.5-0.8B 在同卡依次处理 16 个 next-token 请求。第一个 241-token 请求造成 1 MiB 的缺口。随后串行重复相同输入 12 次，再依次增加到 321、401 和 481 个 token。对照使用 `938ae39` 的文本插件，两个版本使用同一服务和设备计划。扩散会话在两次回放中均保持 GPU 驻留，追加输入后的两个坐标与独立计算相同。

| 本次回放 | 原整层回收 | 按张量回收 |
|---|---:|---:|
| 第一次移出的权重 | 36,705,280 B | 1,048,576 B |
| 12 次热请求累计主机到 GPU 权重搬运 | 6,240.06 MiB | 5,832.00 MiB |
| 热请求端到端中位时延 | 199.31 ms | 190.53 ms |
| 热请求数除以其累计端到端耗时 | 4.99 请求/秒 | 5.19 请求/秒 |

权重搬运减少 408.06 MiB，计数来自执行器的跨设备传输回执。时延由本机客户端逐请求计时，排除首个冷请求。样本来自同一桌面 GPU 的连续回放，长期收益会随权重驻留预算、请求长度和其他任务而变。每个请求都另外在足额池中按相同分块独立执行，首选 token、对应 log 概率和剩余概率桶逐项相同。481-token 输入还暴露出一项数值差异。按 `[241,240]` 计算时首选为 256，按 `[241,159,16,65]` 计算时为 303。两个分块顺序在新旧权重插件上均得到各自的结果。比较回收策略时必须同时记录分块。[逐请求结果和两个候选项的概率](../replays/evidence/small-gpu/weight-pressure-series.json) · 回放脚本

分配器回放使用两个共享同一 CUDA 段的 1 MiB 张量，固定其中一个。只释放同段的另一个张量时，驱动归还量和调度器确认量均为零。另有一个 2 MiB 的可重载张量独占普通段的活动部分时，执行器根据分配器快照选中该段。总计移出 3 MiB 权重，驱动归还 20 MiB，其中含原有空闲块，账本确认 3 MiB。此路径使用本机 PyTorch 2.8 原生 CUDA 分配器，段选择排除私有图池、仍有设备事件的块、活动会话存储和已知固定引用。[分配段回执](../replays/evidence/small-gpu/weight-segment-reclaim.json) · 物理存储测试

模型制品回放复用了已有的两份 4B 变体。对每份制品只装载第一层，回收下投影后重新访问该层。逐行 INT8 变体读取含 scale 的 23,603,200 B，恢复 47,185,920 B 的权重。保留 87.5% 中间通道的 BF16 变体读取 41,287,680 B，形状为 2560 × 8064。两个张量均与回收前逐元素相同，各自的另外 12 个参数保持原存储地址。这里验证的是部分重载，整模型的数值回放见前述 0.8B 结果。[变体验证记录](../replays/evidence/4b/partial-weight-reload.json) · 验证脚本

沿用上一节的 `native.json` 和 `peer.json` 可执行下列命令。需要历史对照时，将 `938ae39` 的完整插件目录导出到独立位置，再向回放传入 `--baseline-runner` 及该目录中的 Qwen 工作进程路径。

```sh
"$MODEL_PYTHON" -m replays.integration.weight_pressure_series "$OUT/native.json" "$OUT/peer.json" "$OUT/weight-series.json"
"$MODEL_PYTHON" -m tests.runtime.placement
```

## 压力解除后恢复热权重

RTX 5060 Ti 的逻辑预算为 2,962 MiB。3 bit 扩散会话在首个去噪步等待追加输入，测试给该会话设定 4 MiB 的 GPU 会话预算。Qwen3.5-0.8B 在同卡运行。对照组使用从 `de06b17` 导出的文本插件，两个版本使用同一共享服务和权重。每组共执行 27 个文本请求和三次有追加输入的扩散会话。文本输出逐请求与对照相同，三个扩散会话全程保持 GPU 驻留并各自得到独立运行的结果。

| 同一 GPU 的状态 | 调度账本与实测搬运 |
|---|---|
| 扩散会话等待输入 | Qwen 移出 1 MiB 投影，常驻额度为 1,714 MiB。两个不同工作步读取该权重后，插件报告恢复需求。稳定的 241-token 请求每次搬运 486 MiB 权重。 |
| 扩散会话结束 | 调度器为原对象重新授予 1 MiB，Qwen 常驻额度增加到 1,715 MiB。执行授额的请求承担一次重读，后续同一输入每次搬运 485 MiB，KV 池额度保持原值。旧插件仍搬运 486 MiB。 |
| 重新开启竞争 | 新会话占用预算后，热文本实例从自己的权重中腾出 1 MiB。第二次释放会话额度后，再次授额并命中。 |
| 四个热参数争取部分余量 | 输入逐渐增长到 481 token 后，四个 1 MiB 权重均在流式路径上。扩散会话结束让出 4 MiB。调度器在三个请求中分别恢复 1 MiB，常驻额度从 1,714 增为 1,717 MiB。最后 1 MiB 保留作余量，后续 241-token 请求稳定搬运 486 MiB，对照为 489 MiB。 |

初始流式路径还包含分块读取的词表权重，表中数字是每次请求的主机到 GPU 权重搬运总量。最后一个可选对象未获授符合当前策略，设备和账本在预留下一步工作区后须能容纳两倍对象额度才进行可选恢复。这个回放验证额度变化、常驻字节和传输量，未建立吞吐或时延收益。可使用上一节的 `native.json` 与 `peer.json` 运行 `python3 -m replays.scheduler.weight_renewal TEXT_CATALOG PEER_CATALOG RESULT_JSON`。传入 `--baseline-runner` 后会逐项比较新旧输出。服务回放 · [逐请求原始数据](../replays/evidence/small-gpu/weight-renewal.json)

直连 Rust SDK 在执行步之间收回并授还 1 MiB 权重。超额和重复授还均被拒绝，恢复后的输出与独立推理一致。已存在的两份 4B 制品另行验证了单层重建。逐行 INT8 投影获得 45 MiB 的额度。保留 87.5% 通道的 BF16 投影获得 39 MiB，并使用原账本保留的 393,216 字节。两者均逐元素恢复，随后一次访问的增量权重搬运为零。共享运行时回归还验证了多个不足 1 MiB 的参数按整组计费、重建中途分配失败后继续流式运行的状态前提，以及重新授额后的共享存储记账。[SDK 回执](../replays/evidence/small-gpu/weight-renewal-sdk.json) · [变体回放](../replays/evidence/4b/weight-renewal.json) · 运行时测试

## 跨架构权重驻留与有限缓存冷启动

在 RTX 5060 Ti 上，全局调度器通过同一组驻留接口处理三种执行图。BGE 每批文本一次返回，Whisper 在编码和各解码步之间让出设备，包外查表模型按自己的工作单位逐步累加。是否反量化、用哪个张量做投影和怎样维护会话都由各自的模型代码决定。

| 测试 | 真机结果 |
|---|---|
| BGE 与等待追加输入的扩散会话同卡 | 逻辑容量设为 1,348 MiB。两轮中，BGE 各出借 4 MiB 实际显存，稳定阶段每次请求多搬运 4 MiB 权重。扩散会话结束后调度器归还额度，稳定阶段每次权重搬运为零。18 次嵌入输出均与全驻留对照逐值相同。 |
| Whisper 离线 SDK | 在编码后、解码前回收权重。移出 1,056,768 B，调度账本确认 1 MiB，剩余 8,192 B 留在原额度。解码中授额后转写与 token 序列均与独立全驻留调用相同。超额与重复授额均被拒绝。 |
| 从部分驻留开始推理 | BGE 指定 48 MiB 权重缓存，实际持有 49,682,432 B，重复请求搬运 45,088,768 B。Whisper 指定 82 MiB 权重缓存，实际持有 85,848,576 B，重复请求搬运 729,925,632 B。两者输出仍与全驻留对照相同。以上额度仅指权重缓存，整实例另有上下文、会话和工作区预算。 |
| 外部自定义两位编码 | 包带入 131,072 B 权重文件，在主存按包内码表解包，再把 2 MiB 查找表装入 GPU。共享服务在 GPU 上执行五次查找和累加，所得分值与独立解释权重文件的计算均为 −2。SDK 在会话中释放该表、以临时重建方式推进，再恢复其驻留，输出与全驻留执行一致。声明 2 MiB 流式窗口、某阶段仅有 1 MiB 工作区的包在生成计划时被拒绝。 |

独立 Transformers 参考路径核对了同批三个 512 维嵌入与一段英文转写，嵌入最大绝对误差为零，转写文本相同。GPU 回放固定了输入和设备，搬运量来自执行器的逐请求计数。[语音与嵌入记录](../replays/evidence/small-gpu/encoder-weight-residency.json) · [自定义编码权重回执](../replays/evidence/small-gpu/package-weight-residency.json)

```sh
python3 src/products/muxrt/tools/catalog.py "$MODELS/bge-small-zh-v1.5" "$MODELS/whisper-tiny" src/products/muxrt/examples/latent_denoiser --gpu-only --python "$MODEL_PYTHON" > "$OUT/encoders.json"
python3 -m replays.integration.encoder_weight_residency "$OUT/encoders.json" "$JFK_WAV" "$OUT/residency.json"
"$MODEL_PYTHON" -m replays.integration.small_gpu_tasks "$MODELS" "$OUT/encoders.json" "$JFK_WAV" "$OUT/reference.json"
python3 -m replays.runtime.package_weight_residency "$MODEL_PYTHON" "$OUT/packed.json"
```

## 多个实例共同满足同一次准入

RTX 5060 Ti 上同时驻留两个执行相同查表任务的仓库外模型包，一个从两位编码重建权重，另一个直接加载密集 INT32 表。每个实例各有 2 MiB 可回收存储。先访问重建成本较高的实例，再访问较低的实例，随后提交一个会等待追加输入的扩散任务。

| GPU 缺额 | 策略和实际动作 |
|---|---|
| 2 MiB，轮转策略 | 按最近使用时间选择两位编码实例。下次授额时实测重建表用时 16.83 ms。 |
| 2 MiB，交互策略 | 两个包都提供实测估计，调度器保留成本较高的表，回收密集表。下次授额时实测重建表用时 0.23 ms。 |
| 4 MiB，交互策略 | 两个实例各归还 2 MiB。驱动每次释放的段中还含分配器的原有空闲空间；调度账本合计确认 4 MiB。 |

三次回放的扩散结果均与独立运行一致。两张表恢复后继续得到参考分值 −2。表中的耗时为各自单次重建时间，具体数值随运行负载变化。[CUDA 实测记录](../replays/evidence/small-gpu/reclaim-donors.json) · 回放脚本

同一算法另在调度测试中同时限制主存和显存。前台请求需要补足 5 MiB 主存和 10 MiB 显存。调度器先确认主存归还，随后向一个实例申请 6 MiB 显存，实际仅归还 5 MiB，再向另一实例申请剩余的 5 MiB。旧的设备采样期间没有追加多余的回收，更新采样后前台才开始。供给总量不足的对照场景走已有的实例卸载策略。[多域准入测试](../src/platform/crates/dispatch/tests/admission.rs)

### Whisper、BGE 和扩散会话的同卡对照

共享服务先用 Whisper Tiny 转写同一段录音，用 BGE-small-zh-v1.5 对同一批三个文本计算嵌入。此时两个实例仍在 GPU 上，两条请求均已结束。新到的扩散会话需要再腾出 90 MiB 才能运行。设备逻辑上限为 1,990 MiB；测试为扩散会话声明了 384 MiB 会话额度，以形成可重复的竞争。Whisper 能借出 68 MiB，BGE 能借出 50 MiB。

使用 `cd1ba00` 的共享服务作为对照，两个版本使用相同的模型文件、当前执行插件和容量设置。串行运行五对试验，交替两版本的先后顺序。

| 结果 | 原共享服务 | 多实例回收 |
|---|---:|---:|
| 发生整实例卸载的轮数 | 5/5，每次卸载 Whisper，撤销 640 MiB 常驻额度 | 0/5 |
| 确认的权重归还 | 由卸载满足缺额 | 每次共 90 MiB，4 次为 Whisper 40 + BGE 50，1 次为 Whisper 68 + BGE 22 |
| 扩散结束后下一次 ASR 与嵌入请求的耗时之和，中位数 | 1,479.07 ms | 94.76 ms |

每轮都逐项比对了两个模型恢复服务后的输出。Whisper 转写与 token 序列、三个 512 维嵌入和扩散输出均与各自全驻留对照相同。表中时间包含这两条后续请求的调度、推理及所需重建，采自单机五轮回放；节省的时间主要来自保留 Whisper 实例。单看 BGE 请求，本轮新调度器的五次耗时均高于对应的原服务，它承担了部分权重重读。

另一组回放把两个扩散会话都留在输入边界。BGE 在两次准入之间没有接到新请求，第一次归还 4 MiB 并上报仍可借 44 MiB，第二次再归还 24 MiB。两笔额度分别记账，实例持续驻留，两个扩散结果相同，下一个嵌入请求也与独立结果一致。[逐轮原始记录](../replays/evidence/small-gpu/encoder-reclaim-donors.json) · 回放脚本

```sh
python3 -m replays.scheduler.reclaim_donors "$MODEL_PYTHON" "$OUT/reclaim-donors.json"
python3 -m replays.integration.encoder_reclaim_donors "$OUT/encoders.json" "$JFK_WAV" "$OUT/encoder-donors.json" --repeat 5 --baseline "$OLD_ENGINE"
```

`encoders.json` 的生成方式见上一节。`OLD_ENGINE` 为 `cd1ba00` 构建的 release 版 `edge`。省略 `--baseline` 时只回放当前服务。

### 流式输入到期后的资源归属与调用结果

同一 GPU 上预热 Whisper Tiny，开始一个 500 毫秒时限的会话并送入一秒 PCM。服务返回下一块序号 1。客户端等资源查询确认会话额度已释放，再送入余下音频。旧版报告会话不存在，现版报告时限到期、原计划和已释放状态。复用相同 ID 重新提交整段语音，转写文本和 token 序列与预热对照一致。调度测试另覆盖仍在等待取消确认、主存中持有检查点、取消期间进程退出、旧回执还未读时复用 ID。原生 HTTP 的包外输入测试检查 504 和响应正文。[前后对照](../replays/evidence/small-gpu/stream-deadline.json) · 音频回放 · HTTP 回归

```sh
python3 -m replays.scheduler.stream_deadline "$OUT/encoders.json" "$JFK_WAV" "$OUT/expiry.json"
```

同卡内存竞争的另一次回放使用 Whisper、两个外部权重缓存实例和扩散请求。在 2204 MiB 逻辑额度下，旧版向等待输入的语音会话回收 4 MiB。新策略在语音持有 5 秒时限时向两个实例各回收 2 MiB。去掉语音时限，或为借入方设更早的 1 秒时限，选择恢复为由语音实例归还 4 MiB。所有带时限请求均按时完成，这组回放验证了出借对象的选择。[四实例对照](../replays/evidence/small-gpu/deadline-reclaim.json)

### 同一模型可用副本的启动峰值

用 100 MiB 物理域测试同一模型的两个计划。快副本占 70 MiB 常驻、30 MiB 启动工作区、5 MiB 会话额度。随首个请求冷启动需要 105 MiB。此前时限预测仍选择它，漏报唯一可运行的慢副本所面临的超时风险。现版使用与准入相同的容量计算，预测和派发均选择慢副本并报告风险。若先单独预热快副本，预热恰好占 100 MiB，之后推理只需 80 MiB，预测与派发都能选回快副本。此项为调度器确定性预算测试。[测试实现](../src/platform/crates/dispatch/tests/admission.rs)

### 物理剪枝变体的逐头映射与状态隔离

在本机 Qwen3.5-0.8B 的 6 个全注意力层中，夹具将第 3 层的 K/V 投影从 2 个头物理裁为 1 个，第 7 层从 8 个 Q 头保留并重排 7 个，显式映射至 2 个 KV 头。层号从 0 开始。基础权重只读。独立对照沿用夹具的 Q、门控与输出投影，按 Q 的原始归属复制各自的 K/V 权重，通过已有规则分组路径计算。调度器照常按设备额度运行这两种制品。回放脚本

| 8-token 页组，跨全部分页层计 | 原模型字节 | 变体字节 | 变体前 12 个 token 实际分配 | 与同格式展开对照的最大 log 概率差 |
|---|---:|---:|---:|---:|
| BF16 KV | 98,304 | 90,112 | 180,224 | 0.0731 |
| 每 token 每头 INT8 KV，含 FP32 尺度 | 49,920 | 45,760 | 91,520 | 0.0887 |

先在基础模型中填充 63 个 token，再将相同前缀和共享范围交给变体，首次命中为 0。随后变体自身的分支命中 48 个 token，输出和同变体私有冷算逐值一致。在直连 SDK 中从含 12 个 token 的状态导出，恢复至同变体另一实例，最终输出与不间断执行逐值一致。向原模型迁移在快照传输前拒绝，原实例继续到达同一结果。两种 KV 格式均通过。表中 log 概率差取固定分支的八个指定词项，用于核对运行时数值。相对基础模型的输出变化单独记录。[GPU 数据](../replays/evidence/small-gpu/kv-head-variant.json)

连续合批另取两条不同的会话历史，在相同输入 token 上推进三步，每行比较 248,320 个词表分值。宽度 2 时，展开对照与紧凑制品的最大全词表 KL 分别为连续 BF16 的 0.00180、分页 BF16 的 0.00184 和分页 INT8 的 0.00449 nat 以内。在服务的自由生成对照中，两种分页格式的宽度 1 与 2 输出一致。连续 BF16 路径有一处贪心分歧，固定相同历史复核后，单请求两个候选 logits 为 19.75 和 19.875，合批后均为 19.75。快照恢复的逐值对照使用同一批宽。此次记录覆盖固定结构与输入的执行精度，模型业务质量由外部测评项目衡量。

从仓库根目录运行下列命令。`MODEL_PYTHON` 使用本机模型环境，含 PyTorch、safetensors、Transformers、Triton 和与该 Python 版本配套的开发头文件。

```sh
"$MODEL_PYTHON" "$MODEL_PACKAGES/tools/build_native.py"
cargo build --release --locked -p muxrt --bins --examples
"$MODEL_PYTHON" -m tests.runtime.kv_pages
"$MODEL_PYTHON" -m replays.plugins.kv_head_variant "$QWEN_08B" "$OUT/kv-head-variant.json"
```

## 计划输入规模与物理 KV 页上限

在 RTX 5060 Ti 上，以本机 Qwen3.5-4B 的 64-token 页宽配置验证。旧版本 `5c4871f` 生成了上限 1 MiB 的纯 GPU 计划，首次提交一个 token 时返回 `KV page pool exhausted`。按各层实际布局计算，一组 BF16 页需要 2,097,152 字节，一组含比例因子的 INT8 页需要 1,064,960 字节。两个纯 GPU 方案均在建目录时被筛除。同次生成的纯 CPU 和四层放在 GPU 的混合计划保留，这一项检查只验证目录筛选。

同一模型注册了 2 MiB 和 4 MiB 的纯 GPU 计划。小计划从零初始页额度开始，在 64 个输入 token 时实际分配 2,097,152 字节。固定小计划的 65-token 请求在实例冷态被拒绝，自动路由选中大计划，输出与固定大计划逐值相同。129-token 输入得到两份计划各自的上限。直连 SDK 拒绝把 65-token 会话迁移到小计划后，源会话的结果仍与参考一致。[实测数据](../replays/evidence/small-gpu/page-pool-admission.json) · 回放脚本

## 打开会话后才可判定的计划输入限制

Qwen3.5-4B 使用自己的聊天模板后，重复 65 次的字符串占 77 个提示位置。旧版本 `f93d50a` 在已驻留的 64 位置计划上返回错误，直接指定 128 位置的同模型计划可以生成。新版让已驻留计划在创建会话前报告容量限制，调度服务在同一请求中转向 128 位置计划，最后输出与固定大计划相同，均为 token 9419。指定小计划时返回其容量原因。请求使用该模型不支持的采样参数时仍然直接返回输入错误。[GPU 对照](../replays/evidence/small-gpu/page-pool-admission.json)

同一份三步去噪器分别提供 Intel Arrow Lake NPU 的单样本固定图和 RTX 5060 Ti 的批量前向。外部模型包自行解码十六进制字符串，得到 FP32 坐标对。一个样本在 NPU 完成三步。两个样本到达已驻留的 NPU 实例时，该计划在提交图之前报告容量限制，设备忙计数增量为零，服务随即将同一请求的三个去噪步分派给 GPU。两个输出与固定 GPU 逐值相等，与独立参考计算的最大绝对误差为 9.47 × 10⁻⁸。指定 NPU 时返回其单样本上限。复现时沿用上文 NPU 去噪器包及驱动库环境，运行 `python3 -m replays.scheduler.npu_open_routing "$OUT/package" "$MODEL_PYTHON" "$OUT/packed.json"`。这组数据验证格式解码后的跨设备选路和数值。[真机结果](../replays/evidence/intel-npu/packed-open-routing.json) · 回放

调度器回归覆盖多份计划依次拒绝、版本选择、取消、请求时限以及成功打开后仍会避开原先拒绝输入的迁移目标。另在独立包中分别于打开和执行阶段抛出相同类型的异常，只有前者触发改选。服务与 SDK 回放


## 同一实例的 KV 页池并发准入

RTX 5060 Ti 上使用 Qwen3.5-0.8B、页宽 8、每步最多 8 个 token，将纯 GPU 实例的物理 KV 页池上限设为 1 MiB。对三个没有共享前缀的请求分别输入 72、67、70 个 token。基线 `f937e64` 仅完成一个请求，其余两个在执行中报告页池耗尽。修改后，同一批请求在 BF16 和逐 token、逐头 INT8 两种 KV 布局上均全部完成。每条请求观察的三个 token 的对数概率及其余词表的总概率均与同布局的独立执行逐值一致。

| 同一个 GPU 实例 | 观察到的执行行为 |
|---|---|
| BF16 KV，三个长请求 | 一个会话推进，其他请求等待。实例上报的物理页分配最大值为 884,736 字节。 |
| INT8 KV，同样三个长请求 | 同时处于首次和最后一次 prefill 之间的会话从 1 个增加到 2 个。 |
| BF16 KV，三个 24-token 请求 | 三个会话的执行区间相交，均在 1 MiB 上限内完成。 |
| BF16 KV，共有 56-token 前缀的两个分支 | 两个会话在任一分支继续执行前都成功打开，各自命中 56 个 token。两个不同后缀的输出均与独立执行相同。 |

并发数按同一请求首次 prefill 派发至最后一次 prefill 完成的区间计算，反映同一实例可同时保有并轮流推进的会话数。回放还核对了 0.8B 固定和弹性页池的 decode 拆批与恢复，以及 4B 聊天模板触发的换计划路径。本轮验证有限容量下的完成性与数值。多模型长期压力和不同页池策略的吞吐对照仍待验收。[实测数据](../replays/evidence/small-gpu/page-pool-peers.json) · 回放脚本

设计时参考了 vLLM v0.9.2 中 `KVCacheManager.allocate_slots` 对已计算块、追加位置和草稿预留的处理。本项目由文本插件估算共享页与尾页复制成本，跨模型调度器只接收临时占用、资源释放和完成回执。[vLLM 对应源码](https://github.com/vllm-project/vllm/blob/v0.9.2/vllm/v1/core/kv_cache_manager.py#L168-L245)

## 同一物理 KV 尾页可跨调度轮次续写

RTX 5060 Ti 上使用 Qwen3.5-4B，页长 64，输入为 64 个 token，每轮处理 16 个。基线 `bad7f98` 在 2 MiB 页池下两种 KV 布局均报池耗尽。放宽到 4 MiB 时，八个分页层各复制三次尾页。实现 `424a271` 在 2 MiB 下完成同一请求，各层共 24 次原地续写。两个版本在各自布局下的三个指定 token 的 log 概率与其余词表的总 log 概率逐值相同。

| KV 布局 | 基线在 4 MiB 额度下分配 | 续写后实际分配 | 尾页复制次数 |
|---|---:|---:|---:|
| BF16 | 4,194,304 字节 | 2,097,152 字节 | 24 → 0 |
| 每 token、每头 INT8，含缩放因子 | 2,129,920 字节 | 1,064,960 字节 | 24 → 0 |

启用前缀共享后，两个 2 MiB 场景均在下一步前淘汰一次快照，累计三次，随后复用当前会话的尾页。双分支 CUDA 回归覆盖另一读者仍然持有旧视图的情形，并逐项核对分支的键、值及量化缩放因子。0.8B 的两个 201-token 请求在固定 5 MiB 池内直接双路解码，另两个 208-token 请求在额度被收回后先拆批，重新获授后恢复双路解码，两组输出均与各自的逐请求执行相同。这里计量页池分配与输出；总显存还包括权重、工作区和其他状态。[原始数值](../replays/evidence/small-gpu/private-page-tail.json) · 4B 回放 · CUDA 分支与跨流测试

参考了 vLLM v0.6.6 使用物理块引用计数判断写时复制的条件。本项目的可写条件还核对页表可见长度与页上已写位置，处理已封满的页仍有较短历史视图的情况。该行为由使用分页存储的模型插件选择。[vLLM 块管理实现](https://github.com/vllm-project/vllm/blob/v0.6.6/vllm/core/block/common.py#L88-L111)

## 模型输出的精度与逐请求错误隔离

在 RTX 5060 Ti 上，通过原生 HTTP 给三步 DDIM 包输入两个有限的 JSON 数值 `[3e38, -3e38]`。模型使用 FP32，去噪计算产生了无穷大。基线 `ec76dc1` 的工作进程在编码回执时退出，另一条已完成一步、正等待输入的扩散会话也丢失了。修复后，同一请求返回 HTTP 500 和 `model_output_error`。等待中的会话在原进程完成，输出与独立运行逐值相同，错误请求的 ID 可立即复用。另一次四请求合批包含一个相同的溢出输入，其他三个成员都交付独立执行的结果。Rust SDK 在同一执行器中也能区分输出错误、继续其他会话并复用原请求 ID。GPU 与 HTTP 回放 · [直接 SDK 回归](../src/products/muxrt/tests/sdk_model_output.rs)

另外用仓库外的双精度 GPU 模型包测试正常数值。模型返回收到的输入位模式，并独立从权重文件读取另一组数值作为输出。使用 1,024 个有限的 binary64 值，涵盖正负零、次正规数、相邻浮点数与最大有限值。旧解析配置在 SDK 和原生 HTTP 的输入、输出两个方向上各出现 304 个位模式不一致。启用现有 serde_json 1.0.154 的 `float_roundtrip` 后，四项均为零。输入来自可往返的十进制表示，输出按浮点位模式比较。GPU 往返回归 · [serde_json 配置](https://github.com/serde-rs/json/blob/v1.0.154/Cargo.toml#L67-L74)

本机同一 CPU 核上，对一条含 768 个数值的 15,905 字节 JSON 消息做单独解析。两个版本均预热 100 次，每轮连续解析 4,000 次，七轮交替执行。每次解析耗时的轮均值中位数从 19.313 µs 增至 20.669 µs。该测量仅包含 Rust JSON 解析。模型运行与协议回放的原始结果、逐轮耗时已落盘。[实测数据](../replays/evidence/small-gpu/package-output.json)

## 四模型在相同的 110 秒到达轨迹下竞争 GPU

在 RTX 5060 Ti 上，用同一引擎二进制（代码版本 `2fef8f8`）、音频、到达轨迹和各任务的独立参考输出串行回放两组。输入包括 10 段流式转写、74 个生成、157 个普通决策和 100 个嵌入请求，另有 10 次取消和 10 个限时决策。两组均检查普通输出、取消后的归属释放及账本额度。每 11 秒把真实探针返回的 GPU 或主存余量限制到预设值，以重放相同的资源竞争。固定组限制每个模型同时接纳一个会话，两组均可回收实例空闲缓存。

| 本机一次回放 | 每模型一个会话 | 共享预算下动态接纳 |
|---|---:|---:|
| 自首个请求到全部完成 | 380.85 s | 273.28 s |
| 110 s 到达窗口内实际生成 token | 640 | 555 |
| 生成 P95，自预定到达起 | 263.98 s | 165.21 s |
| 普通决策 P95，自预定到达起 | 3.17 s | 4.72 s |
| 嵌入 P95，自预定到达起 | 2.95 s | 5.57 s |
| 250 ms 限时决策按期完成 | 0/10 | 0/10 |
| GPU 已用显存峰值，含桌面和其他进程 | 3573 MiB | 3707 MiB |
| 账本抽样次数 | 3282 | 2368 |

共享预算组较早排空生成积压，同时出现更长的前台尾延迟。限时请求都安排在 GPU 余量受限的时间内。这一压力场景的时限目标仍未达成。两组的到达轨迹、参考输出、音频、二进制摘要已逐项核对一致。可分别以 `replays/integration/pressure_mixture.py CATALOG JFK_WAV OUTPUT --mode fixed --clips 10` 和 `--mode dynamic --clips 10` 重放。[固定组记录](../replays/evidence/small-gpu/four-model-110s-fixed.json) · [共享组记录](../replays/evidence/small-gpu/four-model-110s-shared.json)

## 大数值输入的扩散会话和同卡嵌入请求

四个仓库外模型包会话分别输入 262,144 个整数。CUDA 模型先计算奇偶位置的两个条件均值，然后执行 80 步二维 DDIM 去噪。每个会话的输入不同。打开会话后，连续合批共执行 320 个去噪步，同时向已预热的 BGE-small-zh-v1.5 提交 16 个前台嵌入请求。引擎仅使用模型包声明的批宽、包返回的批键和安全点。这个负载用于测量原始输入较大时的派发开销，去噪张量本身只有两个坐标。

| 指标，同一台 RTX 5060 Ti 各回放一次 | 基线 `260dd75` | `af21395` |
|---|---:|---:|
| 四个后台会话从恢复到全部结束 | 1612.42 ms | 187.39 ms |
| 16 个嵌入请求自预定到达起的 P95 | 106.02 ms | 94.98 ms |
| 最大实际批宽 | 4 | 4 |
| 去噪输出相对独立标量参考的最大绝对误差 | 9.21 × 10⁻⁷ 以内 | 9.21 × 10⁻⁷ 以内 |

两个版本的最终 latent 逐项相同，两个版本均把 16 个嵌入结果与热实例独立运行的输出逐值核对。原始请求在队列中只读，派发动作共享同一份请求。批量输出和终结轨迹直接移交给下一层；首次 JSON 编解码和跨进程传输仍有开销。

另以 80 轮四会话合批单独计时调度器，不执行模型前向。基线观察到 320 份不同地址的输入数组，累计 1278.88 ms；共享请求后观察到 0 份，累计 0.21 ms。可用 `cargo run --release -p dispatch --example large_inputs` 重放调度器，并用 `python3 -m replays.scheduler.large_batch_inputs BGE_DIR MODEL_PYTHON OUTPUT --baseline-engine OLD_ENGINE` 重放 GPU 对照。[原始数据](../replays/evidence/small-gpu/large-batch-inputs.json) · 模型包与独立参考

vLLM v0.10.2 的 V1 调度输出区分首次请求和已缓存请求，后续传递会话标识和变化的数据。本项目的调度动作共享任务无关的只读请求，模型进程持有本次推理状态。调度协议无需识别原始数组对应音频、图像还是其他输入。[vLLM 调度输出源码](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/sched/output.py#L107-L117)

## 其他会话已获额度时的热实例保留

同卡运行三个外部 DDIM 计划。一个热实例空闲，另一个等待输入、持有 24 MiB 尚未体现在设备采样中的会话承诺，第三个冷请求需要 473 MiB。测试探针先报告 540 MiB，再报告 485 MiB，可授予的额度对应为 516 和 461 MiB。恢复原采样后，冷请求可以在保留热实例的情况下运行。

基线 `260dd75` 在低值期间卸载热实例；`af21395` 等到采样回升，保留热实例并完成冷请求。两组的三个模型输出完全一致。为使探针的一秒采样间隔短于重载成本，测试给热实例的启动器加了 1.5 秒延时，实测装载时间分别为 2.39 和 2.37 秒。仅当近期余量恢复后仍可承担当前全部承诺，且等待仍处于实测重载时间内，交互策略才延缓这次卸载。调度器回归同时覆盖了恢复后仍不足的情形。[完整记录](../replays/evidence/small-gpu/warm-session-commitments.json) · GPU 回放

## 限时请求的物理内存采样与分页模型会话预算

单独预热 Kev-0.8B 后，同一决策请求从提交到完成为 22.29 ms，实际工作为 22.17 ms。随后在同卡回放 33 秒的四模型轨迹。三个 250 ms 请求均在首次派发前过期，执行耗时为零。设备探针报告 1024 MiB，账本在三个请求排队时分别观测到可授予 346、0、329 MiB。旧 Kev 计划每次开会话需 860 MiB，其中 700 MiB 为工作区。

另以两个仓库外模型验证等待下一次采样的成本。GPU 上的查表模型解码二位权重，向调度器确认出借 2 MiB。前台扩散请求需 33 MiB，受控探针的上一次读数为 31 MiB。两个版本下一次探针均读到 33 MiB，周期采样版在 250 ms 过期，按回收回执唤醒探针后在 13.93 ms 完成。新版本的负对照一直报告 31 MiB，请求在队列中过期。三组均核对两个模型随后运行的输出和账本。[原始记录](../replays/evidence/small-gpu/deadline-memory-probe.json) · 回放脚本

在相同的 512 上下文和 32 块长下，Qwen 纯 CUDA 分页计划的私有会话预算从 160 调整到 26 MiB，Kev 从 160 调整到 28 MiB。计算使用权重描述得到的层形状、实际存储类型、卷积窗口和任务输出头。工作区、常驻权重和共享页仍有各自的额度。将 Qwen 的输入推至 512 个位置，Kev 的输入推至 511 个位置、255 个保留标记，两者均执行 16 个工作步。逐步枚举可达 CUDA 存储、按地址去重，测到的私有峰值分别为 19,537,920 和 20,060,160 字节。两版输出及私有峰值分别相同。另行复测稠密、分页、INT8 KV、混合放置及受限恢复案例。[接近上下文上限的逐步核验](../replays/evidence/small-gpu/paged-session-bounds.json) · 检查脚本

研究时查阅了 vLLM v0.10.2 的 GPU 内存剖析入口。它在执行模型剖析后区分权重、活跃峰值等开销，并计算可用于 KV 的预算。本项目用模型包的结构信息给出会话上界，运行时以各物理域的独立样本核销已兑现的承诺。[vLLM GPU worker 源码](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/worker/gpu_worker.py)

### 等待已分配的存储反映在采样中

在同卡两个扩散计划之间保留一个等待输入的会话。探针的上一次原始读数为 400 MiB。此后另一个实例装载，旧样本仍须扣除该笔承诺，可授予额度为 15 MiB。到达的热请求需 33 MiB。仅在物理回收后唤醒探针时，该请求在 250 ms 过期；允许限时请求唤醒探针核对已兑现的分配后，新读数仍为 400 MiB，首次派发为 1.65 ms，完成为 3.65 ms。将新读数改为 25 MiB，请求则在队列过期。三组的等待输入会话均能续算到参考结果。这里的余量由测试控制，实际推理运行于 GPU。[独立回放记录](../replays/evidence/small-gpu/deadline-backing-probe.json) · 回放脚本

### 四模型同预算复测

相同的 110 秒到达轨迹包含 341 个常规请求、10 个取消和 10 个 250 ms 限时请求。各组的到达时间表、独立参考输出和音频摘要相同。所有普通结果均核对通过。GPU 逻辑上限统一为 7272 MiB，主存为 7200 MiB。资源探针每 11 秒经历相同的受控余量下降，限时请求均在 GPU 余量受限的阶段提交。

| 各组单次回放 | 原共享组 | 按结构计算会话预算、物理回收后按需采样 | 另允许限时请求核对已兑现的分配 |
|---|---:|---:|---:|
| 自首个请求到排空 | 273.28 s | 169.31 s | 169.37 s |
| 110 s 窗口内实际生成 token | 555 | 2072 | 2064 |
| 普通决策 P95，自预定到达起 | 4.72 s | 0.34 s | 1.08 s |
| 嵌入 P95，自预定到达起 | 5.57 s | 1.25 s | 1.19 s |
| 限时决策按期完成 | 0/10 | 2/10 | 1/10 |
| GPU 已用显存峰值，含其他进程 | 3707 MiB | 3669 MiB | 3669 MiB |

33 秒的分组对照中，保留原会话预算、只在回收后唤醒探针时，三个限时决策仍全部过期，普通决策 P95 从 3.45 秒增至 7.48 秒。换用结构预算后，同一负载下普通决策 P95 为 121 ms，有一个限时请求完成。110 秒复测中，新增分配核对在专门构造的两模型用例中有效，四模型混合场景未观察到限时命中率的进一步提升。留在队列的请求也会与运行中的生成和音频步骤竞争设备，时限目标仍需继续验收。[33 秒分组对照](../replays/evidence/small-gpu/deadline-pressure-33s.json) · [原共享组](../replays/evidence/small-gpu/four-model-110s-shared.json) · [结构预算与回收采样](../replays/evidence/small-gpu/pressure-110s-session-budgets.json) · [限时采样完整回放](../replays/evidence/small-gpu/pressure-110s-timed-sampling.json)

重放时用 `python3 -m replays.integration.pressure_mixture NEW_CATALOG JFK_WAV OUTPUT --mode dynamic --clips 10 --capacity-catalog ORIGINAL_CATALOG` 固定整机额度。原目录存有上下文 512、块长 32、解码宽度 4、KV 页长 8、页池 128 MiB 的原始计划。

### 采样与其他模型的工作步重叠

在同一 GPU 上，让一个使用二位查表权重的模型保持工作步进行中，同时提交需要 33 MiB 的扩散请求，时限为 250 ms。受控探针报告 34 MiB。由于采样与工作步重叠，调度器暂时将查表模型的 2 MiB 权重缓存按零字节计入已采样的存储。旧版本在队列中过期。当前版本等到工作步结束，重新读取设备余量，随后在 112.01 ms 首次派发扩散请求，114.77 ms 返回参考结果。若第二次读数降至 31 MiB，请求在队列中过期。两种模型在三组回放中均核对了输出并检查会话释放。此处使用真实 CUDA 计算，显存读数由测试提供。回放脚本 · [三组结果](../replays/evidence/small-gpu/deadline-pool-overlap.json)

使用相同的四模型到达时间表、独立参考、设备额度与二进制选择参数，进行了 110 秒混合负载回放。在旧版的单次回放中，10 个限时请求中有 1 个按期完成。在新版的一次诊断回放中，10 个中有 5 个完成，341 个常规请求均与单独运行一致。该诊断回放记录每个不一致请求并继续排空。另有两次新版严格回放都在核对第 21 号常规 Kev 请求时报告输出差异。第二次记录的胜出选项相同，其概率由 0.975651 变为 0.976906。单独改变模型预填充分块也能改变概率，但尚未复现这组差值的具体成因。该轮尚未通过四模型数值一致性验收，单次命中率不能代表长期表现。后续定位见下节。[对照与失败记录](../replays/evidence/small-gpu/overlap-pressure-comparison.json)

### 评分分块与混合负载下的概率一致性

在同卡四模型回放中，对一条出现概率差异的 Kev 请求保留了两个工作步的完整输出。独立运行用一块处理 21 个位置。混合运行收到同卡竞争请求留下的 224.73 ms 时间预算，分成 7、14 两块，两个步骤的常驻权重均为 996,229,824 字节，页池额度均为 128 MiB。在独立进程中使用相同权重、输入和这两种分法，分别精确复现两组概率。胜出选项的概率为 0.9756507277 和 0.9769062400。PyTorch 2.8 的数值文档也指出，改变张量分块可能改变浮点结果。[复现数据](../replays/evidence/small-gpu/decision-prefill-reproduction.json) · [PyTorch 2.8 数值说明](https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html#batched-computations-or-slice-computations)

Kev 评分现在在模型侧采用计划中的预填充分块，整块所需的页额度不足时先交回调度器。以 21 和 158 个位置的决策输入分别验证普通执行、1 ms 软时间片、页池从零额度起步及两者叠加。四组的分块分别为 `[21]` 和 `[32, 32, 32, 32, 30]`，服务返回的两项概率逐值相同。页池从零起步时可在授额后继续；常规和限时片配置下另用独立 SDK 核对长输入。固定块长限定了这条评分路径可以交还 GPU 的位置。回放程序 · [逐组结果](../replays/evidence/small-gpu/decision-prefill.json)

执行器在同一调度命令中补充页额度或重建常驻对象后，会在模型即将步进时计算并传递余下的时间预算。用外部包分别回放两种操作，确认设定的 2 ms 软时间片到达随后的模型步，重建被拒绝和中途取消也沿用原有语义。缓存授额回放 · 常驻对象重建回放

相同的 110 秒到达轨迹又严格回放了两次，每轮含 157 个普通决策、100 个嵌入、74 个生成及 10 段流式音频。两轮的参考结果摘要、音频、设备上限和到达时刻摘要相同。两轮常规请求均通过原来的相等性检查。10 个额外的 250 ms 限时决策分别有 10 个和 4 个按期完成。普通决策自预定到达算起的 P95 分别为 143.42 ms 和 271.52 ms；从开始到排空分别耗时 173.77 s 和 167.99 s。当前结论限于本卡、本计划与这些输入。限时命中率仍有明显波动。[第一轮完整记录](../replays/evidence/small-gpu/decision-prefill-pressure-110s-1.json) · [第二轮完整记录](../replays/evidence/small-gpu/decision-prefill-pressure-110s-2.json)

### 离线 SDK 会话迁移的提交边界

两个独立模型进程各自持有会话。目标已有同名会话时，SDK 在导出前拒绝迁移，原目标会话可以完成。释放该名称后重试，目标恢复并确认 1 字节模型状态，随后故意使源模型的会话清理钩子失败。SDK 返回已提交的迁移回执并列出源故障和同一源实例失效的另一条会话；返回时源进程已被回收。迁入的会话和目标上已有的另一会话都从原来的进度继续并各完成一次。另行复跑 CUDA 去噪模型的正常 SDK 迁移、暂存额度拒绝与服务端换出恢复。[故障注入回归](../src/products/muxrt/tests/sdk_relocation_commit.rs) · CUDA 迁移回放

### 权重驻留连续时复用跨工作步的采样

在 RTX 5060 Ti 上，一个包用 2 MiB 常驻存储执行二位查表，另一个包提交需要 33 MiB 的 DDIM 去噪请求。测试将可见余量固定为 34 MiB，并让一次采样与查表工作重叠。工作尚未结束时，两个版本均按零字节计入已采样的查表存储。将后续采样延迟 350 ms，旧式回执使请求在 250 ms 时限内过期；带连续分配代号的回执使请求在 169.35 ms 获得设备，171.81 ms 返回参考结果。若重叠采样只读到 31 MiB，同一代号仍使请求在队列中过期。设备计算使用真实 GPU，采样数值与延迟由测试控制。独立 SDK 另行核对了权重回收、临时重建和重新驻留的回执及输出。[七组回放](../replays/evidence/small-gpu/deadline-pool-generation.json) · [权重驻留回放](../replays/evidence/small-gpu/package-weight-residency.json)

再以相同到达时刻、参考输出和设备限额串行运行两次四模型回放。110 秒内提交 341 个常规请求及 10 个额外的限时决策请求，GPU 和主存余量按原脚本在指定时间窗内压低。两次均核对了全部常规结果。下表是每个版本各一次的观测，限时命中和排空时间均会随运行变化。回放脚本 · [变更前](../replays/evidence/small-gpu/pool-generation-pressure-before.json) · [变更后](../replays/evidence/small-gpu/pool-generation-pressure-after.json)

| 观测项 | 仅使用未重叠采样或重采样 | 可确认跨步连续驻留 |
|---|---:|---:|
| 250 ms 内完成的额外决策 | 6 / 10 | 10 / 10 |
| 常规决策从预定到达至返回的 P95 | 237.86 ms | 157.19 ms |
| 窗口内生成的后台 token | 2142 | 2089 |
| 到全部排空 | 166.56 s | 181.02 s |
| 设备采样峰值 | 3669 MiB | 3669 MiB |

### 模型包自定义合批键与旧式工作进程

在同一计划中提交三个会话。两个会话上报显式字符串 `legacy_decode`，第三个仅上报旧式布尔就绪标记。在修改前，调度器将三个会话合在一起；修改后只把两个显式键相同的会话合批。交换两类会话后，同样只对两个旧式就绪会话合批。调度器和耗时估算都使用协议转换后的组标识，包作者可以自由定义阶段名与键。[调度器回归](../src/platform/crates/dispatch/tests/admission.rs)

在 RTX 5060 Ti 上复测同一份两通道三位权重的三步 DDIM 采样。整次调用及逐步调用分别经 SDK 和服务运行，四次得到相同的 latent，最大绝对误差为 9.14 × 10⁻⁸ 以内。同一引擎另运行三个 Qwen3.5-0.8B 请求，旧式文本插件成功按 2 行和 3 行合批，每个请求的 24 个输出 token 与各自独立运行相同。[扩散包结果](../replays/evidence/small-gpu/manifest-model.json) · [文本合批结果](../replays/evidence/small-gpu/legacy-batch-groups.json)

### 并发主存中转与副本选择

在 RTX 5060 Ti 和 Intel NPU 上，各装载两个兼容的去噪模型实例。GPU 会话在导出之后、目标恢复之前等待，另一对 NPU 实例同时完成迁移，两个操作都记录峰值 2。反向顺序时故意给予 GPU 导出零字节额度，GPU 源会话仍可继续，NPU 完成迁移。随后在两条队列各完成一次独立迁移，峰值恢复为 1。六组最终 latent 全部与各自在原设备从头运行的结果逐值相等。NPU 上的三次续算均记录到硬件忙时间增量。测试结束后核对了设备节点原始权限。[六组设备记录](../replays/evidence/intel-npu/staging-overlap.json)

在同一测试中，另将 CUDA 额度设为 1250 MiB。两个目标副本均已装载，前台请求需要原计划让出显存。在单独迁移的校准中，给目标 A 增加 180 ms 的恢复等待；在迁移与 NPU 中转重叠的校准中，改为给目标 B 增加 220 ms。每个版本各运行一次。旧版 `4a7d0ed` 混合两组历史，选择 B，实际迁移 222.54 ms，前台用时 1311.33 ms。新版在有 NPU 操作未结束时只比较重叠样本，预测 A 为 1.40 ms、B 为 221.69 ms，选择 A，实际迁移 1.26 ms，前台用时 1092.73 ms。前台与后台数值均核对过。恢复端等待由测试设置，用来验证选择方向，此实验没有测量总线吞吐。选路脚本和复现参数

最后将 CUDA 额度降至 480 MiB，使前台请求需要将整个后台实例换出到主存再恢复。NPU 迁移在途时，CUDA 换出与恢复分别记录峰值 2；随后重复同一任务，两步均记录峰值 1。两组均从原来的去噪步继续，并核对了结束后的会话与中转额度。另复跑已有 CUDA 放置用例，快速恢复选副本，慢恢复和前台剩余时间紧张时选主存路径。[并发换出与恢复](../replays/evidence/intel-npu/staging-overlap.json) · 原有放置回归

### 会话快照的完整文件额度

在 RTX 5060 Ti 上导出 Qwen3.5-0.8B 的一次预填充状态，张量为 19,685,376 字节，Safetensors 头和会话 JSON 共 4,801 字节。旧插件在额度仅够张量以及比完整快照少 1 字节时均允许导出与恢复。现插件先根据密集张量和有效 KV 页的形状确定布局，再按实际文件总长检查。两种不足的额度均在设备张量开始搬运、目标打开张量文件之前被拒绝。额度为 19,690,177 字节时，恢复后的两项 log 概率和剩余概率质量与独立续算逐值一致。另用原生 Safetensors 写入器重写归档，核对了旧格式兼容性。序列化按格式规范写入长度、JSON 头和连续数据，现有读取器沿用 Safetensors。[格式说明](https://github.com/safetensors/safetensors#format) · 逐字节回放 · [原始数值](../replays/evidence/small-gpu/snapshot-directory-budget.json)

独立工作进程协议用例模拟一个只在回执中报告 1 字节数值状态、另外写出嵌套历史文件的模型。额度为 1 MiB、实际导出为 1,048,577 字节时，旧服务调用了目标。现 SDK 与服务均在目标恢复前拒绝，源会话仍能接受输入，把状态从 42 更新为 43。将历史文件缩短 1 字节后，同一会话重试成功。两个入口均返回执行器核对的 1,048,576 字节，并保留模型原始报告的 1 字节。执行器通过目录项核对已导出的内容，外部插件负责其写出期间的临时分配。[SDK 与服务回归](../src/products/muxrt/tests/snapshot_directory_limit.rs)

真机服务迁移了一条 Qwen 生成会话。目录为 19,911,136 字节，后续 64 个 token 与单独运行逐项相同。GPU 与 Intel NPU 间双向迁移三步 DDIM，会话数值载荷为 10 字节，两次完整目录均为 277 字节。模型继续在目标设备完成余下两步，测试后已核对 NPU 节点权限恢复。另复跑了文本与决策模型的七种配置，包括密集状态、分页、INT8 KV、混合放置及受限会话额度，各自对照原实例续算结果。[硬件回放记录](../replays/evidence/small-gpu/snapshot-directory-budget.json)

### 架构无关的逐会话主存预算

RTX 5060 Ti 上的三步 DDIM 模型在第二个去噪步后等候外部输入。测试将源计划每个会话的设备预算设为 32 MiB。模型包只需报告其当前 10 字节的数值状态，执行器加上会话元数据后给出的上界为 279 字节，与导出目录的实测大小相同。调度账本按 MiB 向上取整。

| 场景 | 主存逻辑预算 | 原调度器 | 按当前会话上界调度 |
|---|---:|---|---|
| 同卡两个实例，向兼容副本迁移 | 1,537 MiB | 前台请求到期 | 申请 1 MiB 中转，迁移完成，前台请求成功 |
| 单实例换出再恢复 | 770 MiB | 前台请求到期 | 归档和临时目录各预留 1 MiB，前台请求成功，原会话恢复 |

对照使用同一模型包、同一 GPU 及 5 秒前台时限，原调度器按源计划的 32 MiB 会话预算申请中转。四次回放中，追加最后一段输入后，两个输出坐标均与各自的连续执行参考逐项相同。另以不同载荷大小的并发会话验证逐行额度、分批拷贝的峰值、缺失或失效的上界回退。这次真机回放针对二维扩散样例，分别验证副本迁移和主存换出。硬件回放 · [结果](../replays/evidence/small-gpu/checkpoint-staging.json)

### 按输入形状为下一步激活申请工作区

在 RTX 5060 Ti 上，一个外部 CUDA 模型包收到输入长度后，报告下一步仿射变换的单行工作区上界。执行器用相同阶段名执行两种输入。两个进程各预留 384 MiB，整机配置的逻辑设备额度为 776 MiB，因此同卡另一个会话等待输入时，仍有 8 MiB 可派发。通过 CUDA 张量分配前后的已分配字节数核对激活大小。

| 输入样本数 | 激活实测 | 原调度器的工作区 | 按会话报告的工作区 | 另一会话释放前完成 |
|---:|---:|---:|---:|---|
| 524,288 | 2 MiB | 32 MiB | 2 MiB | 原版等待，新版完成 |
| 2,359,296 | 9 MiB | 32 MiB | 9 MiB | 两版均等待 |

9 MiB 请求等待时，服务资源查询显示其下一步需要 9 MiB，两个实例的已授额度合计仍是 768 MiB，工作区在派发时才计账。原版取自 `f7171a3`，两组使用相同模型包和逻辑设备额度。共享服务与直接 SDK 的样本数均匹配，末元素与独立公式 `2 × 3 + 1 = 7` 相符。此用例测量张量的已分配字节和调度账本，进程整体显存包含 CUDA 上下文和分配器保留空间。真机回放 · [原始数据](../replays/evidence/small-gpu/session-workspace.json)

调度回归另覆盖两个物理域、缺少域或无效上报、恢复到新副本后的额度替换，以及合批后的逐行反馈。单个会话的较小上界只用于单行派发，合批前按计划的整批工作区重新准入。追加输入后原预测失效，追加动作沿用阶段或单行部署额度。[调度回归](../src/platform/crates/dispatch/tests/admission.rs)

同一版服务另回放了 22 秒的同卡四模型到达轨迹。两段 Whisper Tiny 流式转写、32 个 Kev 决策、20 个 BGE 嵌入和 15 个 Qwen 生成请求均与各自独立执行对照。到达窗口内后台生成 601 个 token，设备显存采样峰值为 3,679 MiB。此轮使用原模型插件的既有工作区声明，用于检查兼容性。[混合回放记录](../replays/evidence/small-gpu/session-workspace-four-models.json)

### NPU 图输出缓冲与跨设备主存准入

Intel Arrow Lake NPU 对 262,144 个 INT32 元素执行编译好的转置图。RTX 5060 Ti 上的扩散会话同时驻留并等待输入。共享主存域的逻辑额度设为 899 MiB，两实例连同活动会话预留 898 MiB。NPU 包在安全点查询本次端口绑定需要的额外数据字节，再预留 1 MiB 给 Python 调用开销。四次回放均从 NPU 忙碌计数确认设备执行。服务和直接 SDK 的整块输出各自与独立转置公式的 SHA-256 摘要相同。

| NPU 调用方式 | 绑定额外分配的数据 | 单步主存授额 | CUDA 会话释放前完成 |
|---|---:|---:|---|
| 原地写回，省略工作区报告 | 0 | 16 MiB | 否 |
| 原地写回，报告当前上界 | 0 | 1 MiB | 是 |
| 另建输出数组 | 1 MiB | 2 MiB | 否 |
| 只读输入，写回原数组 | 1 MiB | 2 MiB | 否 |

原地写回时，新输出复用会话的可写数组。当时的适配器为只读输入额外复制了一份数据，另建输出也需要完整的数据空间。后续版本已验证可在同步调用期间直接借用只读输入。[新版真机回放](#npu-图间传递与共享主存准入)原生图的已绑定设备端口计入实例驻留，提交和完成时仍有主机与设备可见缓冲间的复制。回放用 `tracemalloc` 检查 Python 侧调用峰值，并在 CUDA 会话释放前查询整机账本。这些数字分别对应 Python 分配与调度额度，驱动实际占用另计。两设备服务与 SDK 回放 · [硬件结果](../replays/evidence/intel-npu/session-workspace.json)

三步 DDIM 扩散包另在 NPU 上把每一去噪步的输出写回本会话的 latent。直接 SDK 在两个 NPU 实例间迁移，目标按恢复后的状态报告 1 MiB，完成后与原实例连续执行逐元素相同。共享服务从 CUDA 迁至 NPU 后，首次追加输入按部署额度授予 16 MiB，下一去噪步按新报告授予 1 MiB。双向迁移的最终 latent 对独立参考的最大绝对误差均小于 0.0006。可使用 `replays/plugins/npu_model_steps.py PACKAGE PYTHON OUTPUT --check-workspace` 复现当前去噪包的恢复回执及轨迹。跨设备回放 · [迁移结果](../replays/evidence/intel-npu/denoiser-session-workspace.json)

### 多个限时请求竞争同一计算队列

RTX 5060 Ti 的受控回放在同一安全点放行一个先到的普通请求和两个 300 ms 时限请求。三个请求都通过同一个外部扩散模型包运行，测试在每次前向中另加 120 ms 工作进程等待，以复现借用一轮时间就会错过截止的情形。旧版先派发普通请求，第二个限时请求在 376 ms 返回过期。新版资源查询显示两个串行步骤共需约 240 ms，截止窗口只余 59 ms；先运行两个限时请求，分别在 130 ms 和 253 ms 返回。普通请求随后完成。成功结果均与各自单独运行一致。回放程序 · [派发时刻与队列快照](../replays/evidence/small-gpu/serial-deadlines/controlled.json)

另在四模型混合负载中，以 44 秒为到达窗口，每轮提交 4 段流式语音、30 个后台生成、63 个普通决策、40 个嵌入，以及 4 组每组 3 个同时到达的 250 ms 限时决策。模型为 Whisper Tiny、Qwen3.5-0.8B、Kev-0.8B 和 BGE。四轮按旧、新、新、旧串行执行。已逐项核对到达时间表、参考输出摘要及逻辑设备额度一致；各轮所有常规请求与各自独立执行对照相符。GPU 额度为 7,272 MiB，主存为 7,200 MiB，沿用原回放在指定时间窗注入可见余量压力。

| 执行顺序及调度版本 | 限时决策按期完成 | 普通决策从预定到达到返回的 P95 | 窗口内生成 token | 全部排空 |
|---|---:|---:|---:|---:|
| 1 · 旧版 | 9 / 12 | 168.24 ms | 800 | 68.97 s |
| 2 · 新版 | 12 / 12 | 118.70 ms | 847 | 67.58 s |
| 3 · 新版 | 12 / 12 | 123.10 ms | 861 | 67.25 s |
| 4 · 旧版 | 9 / 12 | 136.70 ms | 876 | 66.22 s |

混合负载的旧版调度器为 `e3241d0`，新版使用 `0ea48dd` 的派发逻辑。队列快照字段另在 `a9f5aa5` 加入。此次对照覆盖同卡突发，历史上单个限时决策也会受到在途语音工作和显存余量影响。使用 `replays/integration/pressure_mixture.py CATALOG JFK_WAV OUTPUT --mode dynamic --clips 4 --deadline-burst 3 --capacity-catalog ORIGINAL_CATALOG` 可复现到达轨迹。[旧版第一轮](../replays/evidence/small-gpu/serial-deadlines/burst-before.json) · [新版第一轮](../replays/evidence/small-gpu/serial-deadlines/burst-after.json) · [新版第二轮](../replays/evidence/small-gpu/serial-deadlines/burst-after-2.json) · [旧版第二轮](../replays/evidence/small-gpu/serial-deadlines/burst-before-2.json)

### 同一个扩散包在 GPU 与 NPU 上竞争限时请求

两个请求使用相同的三步 DDIM 采样代码、权重版本和噪声输入。普通请求先到，允许使用两台已预热设备。随后到达的限时请求固定使用 GPU，时限为 1,000 ms。测试在工作进程里额外等待 100 ms（GPU）或 130 ms（NPU），并在同一调度边界放行两个请求。重叠按引擎派发至收到完成回执的时间区间计算，包含上述等待。NPU 驱动忙碌计数另行读取。

| 调度版本 | 普通请求设备及响应 | 限时请求设备及响应 | 两请求在途重叠 | NPU 忙碌时间增量 |
|---|---|---|---:|---:|
| `5810f89` | GPU，104.27 ms | GPU，206.96 ms | 0 ms | 0 ms |
| `4008ee8` | NPU，135.46 ms | GPU，103.20 ms | 101.78 ms | 2.18 ms |

交互策略在首次派发时比较两个请求到达下一安全点的预计时间，并检查候选设备的内存和会话余量。独立设备足够快时，两台设备可以同时接单。单元回归还覆盖候选设备过慢、成本相同、余量不足、冷实例、限时请求也有替代设备、优先级较低的情形。GPU 和 NPU 的最终 latent 对独立参考的最大绝对误差分别为 9.14 × 10⁻⁸ 以内和 0.000584 以内。回放脚本 · [硬件结果](../replays/evidence/intel-npu/parallel-deadline-routes.json)

### 按初始输入规模为首步授额

RTX 5060 Ti 的逻辑显存额度设为 776 MiB。两个 CUDA 实例各声明常驻 384 MiB，其中一个停在输入边界。另一个模型从文件读取权重，在 GPU 上对每行 262,144 个 FP32 元素执行仿射变换。模型的单请求上界为 32 MiB，按输入行数声明了 4 和 8 MiB 两档，装载工作区另设 6 MiB。使用相同模型、计划和各请求时限串行对照旧版 `c77d565` 与新版 `12778b0`。

| 输入行数 | 旧版在另一会话占用期间 | 新版首次派发授额 | CUDA 张量实际分配 |
|---:|---|---:|---:|
| 3，首次冷装载 | 排队至截止 | 6 MiB | 3 MiB |
| 4，实例已热 | 排队至截止 | 4 MiB | 4 MiB |
| 8，实例已热 | 排队至截止 | 8 MiB | 8 MiB |
| 9，超过分档上界 | 排队至截止 | 排队至截止 | 释放另一会话后为 9 MiB |

超过上界的请求在释放竞争会话后按 32 MiB 派发。两个版本的逐行输出均与独立乘法结果相符，新版另以直连 SDK 核对 9 行结果。分配值来自 CUDA 的张量分配器增量，设备总使用量还包含运行时和驱动开销。CUDA 回放程序 · [逐请求记录](../replays/evidence/small-gpu/input-workspace.json)

同一台机器上，另一组回放把共享主存额度设为 898 MiB。已预热的 Intel NPU 三步 DDIM 实例和正在等待输入的 CUDA DDIM 实例保留各自资源，NPU 接纳新会话后只余 1 MiB。两个版本使用相同的 500 ms 时限。旧版按计划的 16 MiB 上界等到超时，NPU 忙碌计数增量为零。新版根据输入数组长度为首个去噪步授予 1 MiB，后两步根据会话状态分别获授 1 MiB。NPU 忙碌计数增加 2.067 ms，输出与该 NPU 的独立运行结果逐值相同，对包外参考的最大绝对误差为 0.000584 以内。CUDA 会话随后接收追加输入并完成，结果也通过参考核对。两设备回放程序 · [主存额度与设备记录](../replays/evidence/intel-npu/opening-workspace.json)

### 模型进程退出后的流式输入边界

三步 DDIM 在前两个去噪步分别交付部分结果，调用方依次追加两个不同的引导偏移。测试在源设备完成最后一次真实前向、模型驱动写回结果前结束该模型进程，以覆盖“设备已经算过，应用尚未收到”的情况。SDK 在两次输入边界各保存 279 字节，其中模型数值载荷为 10 字节。源进程回收后，目标只接收未确认的第 1 号分块。应用收到的序号依次为 0、1，随后收到一次最终结果。

| 源设备 → 恢复设备 | 相对源设备连续执行的最大绝对误差 | 相对目标设备连续执行的最大绝对误差 |
|---|---:|---:|
| RTX 5060 Ti → Intel NPU | 0.000183 以内 | 0.001435 以内 |
| Intel NPU → RTX 5060 Ti | 0.000334 以内 | 0.000919 以内 |

共享服务在请求未启用输入边界快照时另行重放相同故障。处理中会话的故障回执指出下一块序号及未确认分块均为 1，同一源进程上等待首个分块的另一会话只报告最后边界序号 0。另一设备上的会话完成剩余计算，输出与该设备独立运行完全相同。服务发布的边界以服务生成回执为准，应用保存的游标以自身收到并提交的结果为准。双设备回放 · [完整数值与故障回执](../replays/evidence/intel-npu/stream-checkpoint-recovery.json)

SDK 回归还覆盖较小额度替换失败后保留原快照、布尔与数字部分结果的区分、已经发布更新的快照失效、源仍存活、目标 ID 冲突、目标拒绝后重试和健康会话继续前向。测试另用共享客户端核对故障回执字段可由 Rust 宿主读取。[SDK 回归](../src/products/muxrt/tests/sdk_stream_recovery.rs) · [共享客户端回归](../src/products/muxrt/tests/client_worker_failure.rs)

### 共享服务从输入边界自动续算

三步 DDIM 模型在最后一次设备计算完成、工作进程回执发出前退出。调用方为两条流各指定 4096 字节额度，其中一条已提交最后分块，另一条正等待首个分块。固定设备的两组回放在原设备重新加载模型。两条流的最终输出均与各自设备连续运行逐值相同。另一设备上的会话正常完成。未确认分块由服务重放，客户端只提交一次。运行轨迹各记录一次恢复。受保护的已发布快照占用 279 字节目录空间，两条流的主存记账各为 1 MiB。仅给 1 字节的独立请求收到正常边界及跳过原因。全部请求完成后查询资源，剩余请求级所有者为零。

另两组回放允许服务选择设备。在源会话绑定后加载另一设备的兼容实例，再结束源进程。结果与两端各自连续推理对照如下。这里验证的是二维 latent 的数值误差及调度语义。

| 实际恢复方向 | 相对源设备最大绝对误差 | 相对目标设备最大绝对误差 |
|---|---:|---:|
| RTX 5060 Ti → Intel NPU | 0.000183 以内 | 0.001435 以内 |
| Intel NPU → RTX 5060 Ti | 0.000334 以内 | 0.000919 以内 |

调度回归另测了保存期间取消、时限到期、主存不足、追加输入后经过私有计算步骤再退出以及重放时再次退出。保存失败可以继续按原序号提交，重复故障结束该请求并释放快照。[调度回归](../src/platform/crates/dispatch/tests/admission.rs) · 双设备回放 · [完整真机结果](../replays/evidence/intel-npu/service-stream-checkpoints.json)

### 源设备离线后按需启动兼容设备

在同一工作进程内建立两个 DDIM 流，均在序号 1 等待最后一个输入分块。其中一个请求固定源设备，另一个允许两台设备，目标模型从未在该服务加载。将源队列的健康探针切到确认离线，调度服务回收原实例。旧版 `6557836` 在 NPU 离线后结束两条流。新版对固定设备的请求交付原设备离线原因和序号 1；可换设备的请求仅占用主存快照，收到最后一个分块后才在另一台设备冷装载，恢复并交付结果。

| 源设备 → 冷目标 | 相对目标独立连续运行的最大绝对误差 | 完成后的请求级资源所有者 |
|---|---:|---:|
| Intel NPU → RTX 5060 Ti | 0.000919 以内 | 0 |
| RTX 5060 Ti → Intel NPU | 0.001435 以内 | 0 |

目标制品声明和装载回执不一致时，服务返回恢复失败、最后边界和未确认分块序号。该目标仍可完成后续独立推理。这里用受控探针触发离线，模型在实际硬件运行；破坏性整卡驱动重置仍待单独验收。可复现程序 · [基线与双设备结果](../replays/evidence/intel-npu/cold-stream-recovery.json)

## 单卡 GPU 显存校准和运行中启动模型

2026-11-30 在 RTX 5060 Ti 上，用同一调度服务按需运行 BGE、按计划 ID 单独启动 DDIM，并在服务运行时用另一个进程调用离线 SDK。每个模型的临时 worker 先加载真实权重，再执行代表性输入；正式 worker 独立启动。服务重启后报告命中缓存，回归检查了缓存文件时间戳和两模型实际输出。

| 模型及测量输入 | 原清单常驻 | 加载后进程占用 | 前向完成后常驻 | 调度器常驻额度 |
|---|---:|---:|---:|---:|
| BGE small zh v1.5，两条短文本组成一个请求 | 640 MiB | 230 MiB | 286 MiB | 329 MiB |
| 小型 DDIM，两维 latent 连续去噪三步 | 384 MiB | 130 MiB | 184 MiB | 212 MiB |

以部署参数把显卡保留量临时提高到 14,984 MiB，复现接近满载的准入条件。服务内 DDIM 运行后物理空闲 15,417 MiB，扣除保留量可用 433 MiB。BGE 独立加载需要 593 MiB，服务单独启动和离线 SDK 两条路径均拒绝第二个模型，DDIM 继续返回相同输出。另一次试验让两份 BGE SDK 从空服务同时启动，其中一个进程获准并完成推理，另一个收到显存不足回执。

合成负载通过普通模型包入口在双行 batch 中短暂申请并释放 40 MiB。测量捕获到完整的 40 MiB 额外前向峰值，配置 30% 余量后有效工作区至少为 52 MiB。正式进程第一次调用的计数为 1。让校准输出无效后，该计划的预约全部释放，也没有发布失败报告。Rust 工作区 116 项测试通过。以上数值来自指定样例；更长上下文、不同形状和额外 KV/图池应单独覆盖。

- 需求及实现提交包括 `8bd477a`、`dd5b1ca`、`2a49829`、`6701272` 和 `d427455`。
- 复验先按 [部署说明](deployment.md) 生成双模型清单，执行 `cargo build --release --workspace --locked --bins --examples`，再运行 `python3 -m replays.integration.gpu_memory_profiles catalog.json /tmp/gpu-memory-profiles.json`。[真机原始记录](../replays/evidence/small-gpu/gpu-memory-profiles.json)

## 终结前向的按需档位与固定宽度 NPU 图

2026-11-30 的 RTX 5060 Ti 回归使用真实 BGE 和 Whisper。同一份部署清单同时启动两个实例。BGE 只收到单条请求时只有单行档位有观测，首次实际合批后才出现四行档位的观测。回归在设备提供方的实际空闲显存读数上加临时上限，保持相同进程和模型权重，先后测得最大派发宽度 4 和 1。宽度 2、3 缺少对应档位时沿用原清单的成本。被拒绝的宽度及所差 MiB 可以在请求 trace 中看到。两组 embedding 与各自逐行基线一致，最大绝对误差为 0。Whisper 仍是原实例，收紧预算前后对同一段音频的输出一致。未匹配形状回到清单预算。[GPU 回归记录](../replays/evidence/small-gpu/execution-tiers.json)

Intel NPU 使用本机 MNIST 基础图和双行图。启动时基础图和端口共占 113,120 字节，首次宽度 2 的派发使已兑现的图与端口预算增加 146,824 字节。重复派发重用同一图。两个宽度各有 15 条有效样本和 1 条按预期拒绝的输入，有效输出相对单行基线最大绝对差为 0。将宽批图摘要改错后，宽批收到错误，同进程的基础图仍交付输出。测试后设备节点 ACL 已还原。上述字节数为图文件和端口缓冲，驱动的其他占用由设备探针观测。[NPU 回归记录](../replays/evidence/intel-npu/lazy-batch-graphs.json)

当前 GPU 回归用独立进程实际申请与释放显存，下文记录结果。按 README 生成带执行档位的 BGE、Whisper 清单后运行 `python3 -m replays.scheduler.execution_tiers catalog.json /tmp/tiers.json`。NPU 复验使用 `replays/plugins/npu_batch.py` 及本机兼容的单行和双行编译制品。两个设备的测量均服务于资源准入。CUDA 首次前向的耗时可能包含初始化，不能直接作为稳态吞吐。

## 混合前缀的恢复边界与并发读者

2026-11-30 在 RTX 5060 Ti 上运行 Qwen3.5-0.8B。KV 页宽 8、prefill 上限 12、完整快照间隔 20。63 个 token 的输入按 12、8、12、8、12、8、3 分步执行，留下位置 20、40、60 的快照。原生 BF16 和逐 token、逐头的 INT8 KV 布局分别与自己的冷启动输出对照。比较项为五个指定 token 的 ID、对数概率和其余词表的合计对数概率。[两种布局实测数据](../replays/evidence/small-gpu/prefix-boundaries.json)

| 请求 | 输入长度 | 索引匹配 | 实际恢复 | 匹配部分重算 | 总 prefill |
| --- | ---: | ---: | ---: | ---: | ---: |
| 在第 53 个 token 后分叉 | 59 | 53 | 40 | 13 | 19 |
| 输入正好结束在快照位置 | 40 | 40 | 20 | 20 | 20 |
| 来自另一共享域的相同分支 | 59 | — | 0 | — | 59 |

前两条请求在各自布局内均与冷算逐项相同。位置 40 的快照在 GPU 上引用 20,029,440 字节（BF16 KV）或 19,787,520 字节（INT8 KV），包含递归状态和引用的分页存储。另以默认快照间隔复跑分页与连续布局对照，并在 1 MiB 页池内让三个请求交错执行，三条结果均与各自独立运行一致。

双读者测试让两个 CUDA 流读取同一页。快读者结束时慢读者仍在执行，此时逐出前缀并尝试回收，128 字节计为设备在途，可释放量为 0。第三条流在同一地址覆写，两位读者都得到旧值，新读取得到新值。最后一条流完成后页池降至 0 字节。两个 KV 布局均通过。[并发实测数据](../replays/evidence/small-gpu/kv-readers.json)

复验时，分别以 `--kv-format native` 和 `--kv-format int8-token-head` 生成两个 GPU 清单，均设置 `--context 160 --chunk 12 --kv-page-tokens 8 --kv-pool-mib 8 --prefix-cache-mib 104 --prefix-share-scope local-regression --prefix-checkpoint-tokens 20`。构建 release 服务后运行以下命令，第二条使用带 CUDA PyTorch 和 Triton 的 Python。

```bash
python -m replays.runtime.prefix_boundaries runs/native.json runs/int8.json runs/boundaries.json
python -m replays.plugins.kv_readers runs/readers.json
```

## 物理显存压力下合批，以及按共享主存启动 NPU

RTX 5060 Ti 上，Whisper-tiny 与 BGE-small-zh 同时驻留，第三个进程通过 CUDA 持有 2,421 MiB 的张量。部署给设备设置了 12,249 MiB 保留量，使这笔分配能触及模型的调度边界。下表中的空闲值来自设备探针，可授予值来自共享服务账本。[完整回放数据](../replays/evidence/small-gpu/live-tier-pressure.json)

| 阶段 | 物理空闲 MiB | 可授予 MiB | BGE 最大派发批量 |
| --- | ---: | ---: | ---: |
| 外部申请前 | 14,773 | 2,524 | 4 |
| 外部进程持有张量 | 12,351 | 102 | 1 |
| 归还后 | 14,773 | 2,524 | 4 |

三阶段的 BGE 输出相对各自逐行参考的最大绝对误差为 0；两个模型都保持驻留，Whisper 复测的转写输出相同。调度器另有固定时间成本的 Rust 回归：两行和三行超出 20 ms 时间片，而四行实测成本设为 8 ms 时可合成四行；改为 28 ms 或将总容量压到四行需求以下时保留单行。这里的毫秒数是调度测试输入。

Intel NPU 分类图在其计算队列提交，启动预算来自 `cpu:0`。测试以探针上限模拟共享主存紧张，104 MiB 的启动请求在可授予 103 MiB 时返回 `skipped_capacity`，账本预约为 0。恢复真实主存读数后，再次显式启动达到 `ready`，真实 NPU 完成一次分类，预测为参考类别 3。节点临时访问权限在进程退出后核对还原。多提供方和并发首请求使用独立调度回归覆盖。[NPU 回执与参考误差](../replays/evidence/intel-npu/manual-start-headroom.json)

GPU 复验使用 `python3 -m replays.scheduler.execution_tiers catalog.json /tmp/tiers.json`。具备节点读写权限和 Level Zero 驱动环境时，NPU 复验使用 `python3 -m replays.scheduler.npu_start_headroom MNIST_FIXTURE PAIR_BLOB /tmp/npu-start.json`。

## NPU 宽批图的按需授额与回收

在本机 Intel NPU 上使用同一 MNIST 制品的两个独立实例，基础图驻留额度各为 2 MiB。第一个实例同时提供单行图和双行图。目录工具根据制品推导的双行图增量为 1 MiB。以下 4、7 MiB 是测试设置的调度域容量，用来稳定复现竞争；设备上的分类提交和图的加载、释放均为实际执行。[图摘要、派发和回收回执](../replays/evidence/intel-npu/batch-resident-grants.json)

| 场景 | 实际行为 |
| --- | --- |
| 4 MiB 预算 | 基础图接收并发请求，全部以单行完成。双行的额外常驻额度和工作区无法同时容纳。 |
| 7 MiB 预算，首个实例连续双行派发 | 首次派发申请 1 MiB，之后复用同一图。已加载图文件和端口合计 259,944 字节。 |
| 第二个实例到达 | 第一个实例单独销毁双行图。调度器收到 1 MiB 额度回执，其中已销毁图及端口为 146,824 字节，基础图仍持有 113,120 字节。第二个实例完成分类。 |
| 再次提交并发请求 | 第一个实例重新获批并装载双行图，两实例均保持驻留。成功行的输出均在固定参考误差内。 |
| 宽批图摘要错误 | 双行加载失败，实例保持 2 MiB 基础额度，后续单行分类仍能完成。 |

Rust 调度回归另用两条可并发的计算队列共享一个内存域，在第一条队列的图加载尚未返回时提交第二个请求，核对在途授额对其他请求立即生效。成功回执转入常驻，失败回执释放临时预约。自动估算覆盖制品及端口；驱动工作区和额外常驻应使用模型包的加载、工作区或显式图额度覆盖。

复验使用构建好的 Intel NPU 原生 worker 与 release 服务，在 Level Zero 环境和设备节点授权下运行 `python3 -m replays.scheduler.npu_batch_grants MNIST_FIXTURE PAIR_BLOB /tmp/npu-grants.json`。旧布局的单行及双行回归使用 `replays/plugins/npu_batch.py`。

### Intel NPU 上下文内存校准

Intel AI Boost 真机以单行和双行 MNIST 静态图运行校准。每个图分别使用形状相符的零输入，完成设备提交和等待。以下均为字节。图常驻估算另计 worker 持有的图文件。

| 批量 | 图文件 | 输入输出端口 | 首次前向完成时上下文 DDR | 图常驻估算 |
|---|---:|---:|---:|---:|
| 1 | 109,944 | 3,176 | 107,018 | 216,962 |
| 2 | 140,472 | 6,352 | 164,098 | 304,570 |

模型包内六个独立上下文引用同一图，按实例累计 1,301,772 字节。在 15% 余量下，基础常驻预算由声明的 1 MiB 提升到 2 MiB。共享域总额度为 2 MiB 时，服务因缺少 1 MiB 工作区跳过启动。额度提高到 3 MiB 后，六个上下文均输出与固定参考值相符的分类分数。请求完成后账本保留 2 MiB。原生图服务首次业务前向也返回了 107,018 字节。模拟驱动版本不一致时，单模型启动失败，预约归零。[真机原始回执](../replays/evidence/intel-npu/driver-memory-profile.json)

复验使用编译好的 release 服务和 Intel NPU worker，在已配置的 Level Zero 环境运行 `python3 -m replays.plugins.npu_driver_profile MNIST_FIXTURE PAIR_BLOB /tmp/npu-memory.json`。无设备的预算回归运行 `python3 -m tests.plugins.npu_profile_budgets`，分别构造加载期间采样占用高于稳态的预加载图和按需图，核对工作区所属阶段与宽度。

### 离线 SDK 和服务在创建模型进程前复查共享主存

在本机 Intel AI Boost 上先用共享服务运行一个 MNIST 实例，再从另一个进程通过离线 SDK 加载同一个模型。探针读取 Linux 主存可用量，并给返回值施加可调上限；试验期间系统保有充足主存。模型本身实际在 NPU 上执行。测试关闭服务周期采样，以单独验证紧邻 worker 启动的复查。

| 条件 | 从正常入口观察到的结果 |
|---|---|
| 模型声明常驻 96 MiB，加载工作区 16 MiB，探针报告 111 MiB | 变更前离线 SDK 加载并完成推理。变更后离线 SDK 和服务均拒绝第二个实例，读数和所需量进入回执。原服务进程继续交付相同分类分数。 |
| 原生 HTTP 业务请求在同一压力下触发冷启动 | HTTP 返回 503，错误类别为 `launch_capacity_denied`，物理域为 `cpu:0`。服务没有新增重启退避，常驻预约保持 96 MiB。 |
| 探针读数提高到 112 MiB | 独立 SDK 完成推理。服务也能再次启动被拒绝的实例，分数与之前相同。两个托管实例共保留 192 MiB。 |
| 探针可用 112 MiB，部署上限降到 111 MiB | 离线 SDK 按部署上限拒绝启动。 |

Rust 调度回归另用两个计算队列申请同一个主存域，每个冷启动需要 20 MiB。另一个队列已获批但未确认装载时，第二次启动须保护 40 MiB；首个请求完成、常驻已确认后，第二次启动只需再保护 20 MiB。跨进程启动锁覆盖初始化，后续推理走各自的执行队列。

准备 release 服务、SDK 示例和 Intel NPU worker，在可访问设备节点、已配置 Level Zero 且安装 ONNX、aiohttp 的环境中运行 `python3 -m replays.integration.shared_host_launch MNIST_FIXTURE /tmp/shared-host-launch.json`。[真机回执](../replays/evidence/intel-npu/shared-host-launch.json)

### 校准额度进入模型执行器和延迟分配的设备池

RTX 5060 Ti 上的一个外部 CUDA 包在双行前向申请并释放 40 MiB。修复前，服务账本给该实例 198 MiB 常驻、52 MiB 工作区，包内仍读到 384 MiB 和 48 MiB。修复后，普通业务请求读回服务批准的值和部署配置的 30% 余量。独立 SDK 首次校准及命中缓存的装载也分别按对应报告传入预算。复验运行 `replays/integration/gpu_memory_profiles.py`。[正式模型包读取的预算](../replays/evidence/small-gpu/profiled-worker-budget.json)

另一个包声明 96 MiB 常驻池。装载时驱动占 168 MiB，池已分配 16 MiB。代表性前向结束时驱动占 184 MiB，池已分配 32 MiB。两个阶段计入未分配额度后均为 248 MiB；加 20% 余量后授予 298 MiB。正式实例随后填满整个池，六个真实 CUDA 缓冲区的校验和为 42，常驻授额保持 298 MiB。复验使用 `python3 -m replays.integration.gpu_profiled_pool MODEL_PYTHON /tmp/pool.json`。[CUDA 池的逐阶段回执](../replays/evidence/small-gpu/profiled-resident-pool.json)

Qwen3.5-0.8B 同时开启 8 MiB KV 页池和 104 MiB 前缀缓存。BF16 和逐 token、逐头 INT8 KV 计划分别校准，实测阶段末最高进程占用均为 1,268 MiB，含尚未分配池容量的上界均为 1,380 MiB，15% 余量后授予 1,587 MiB。两份计划均通过原有前缀分叉、精确边界和共享域隔离回放。输入在第 53 个 token 分叉时，从位置 40 恢复，输出与各自冷启动一致。复验在原两份前缀回放清单上为 `next-token` 增加代表输入（token ID 42 至 65，选取 ID 42 至 46，最多 10 步）及部署版本，再运行 `replays/runtime/prefix_boundaries.py`。[Qwen 两种布局的完整回放](../replays/evidence/small-gpu/profiled-qwen-prefix.json)

### Whisper 启动期间的分层前缀缓存

RTX 5060 Ti 上使用 Qwen3.5-0.8B 和 Whisper-tiny 的实际权重执行。服务的 GPU 可用额度设为 3302 MiB，ASR 加载工作区申报为 900 MiB 以触发资源争用。Qwen 每 20 个 token 保存完整状态，先用 63 个 token 建立三个快照，再用 41 个 token 触发一次位置 40 的复用。Whisper 冷启动处理 100 ms 音频后，Qwen 收到一个长度为 59、共享前 53 个 token 的分叉请求。每种 KV 布局和每种策略各运行三次，轮换顺序。下表是端到端耗时中位数，Qwen 列测量返回 next-token 评分的完整请求。

| KV 布局 | 写回条件 | 每轮写回字节 | Whisper 请求 ms | Qwen 分叉请求 ms | 实际重算 token |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | 关闭 | 0 | 1515 | 187 | 59 |
| BF16 | 全部 | 60,088,320 | 1511 | 112 | 19 |
| BF16 | 曾复用 | 20,029,440 | 1510 | 113 | 19 |
| INT8 逐 token 逐头 | 关闭 | 0 | 1485 | 180 | 59 |
| INT8 逐 token 逐头 | 全部 | 59,362,560 | 1514 | 110 | 19 |
| INT8 逐 token 逐头 | 曾复用 | 19,787,520 | 1530 | 118 | 19 |

三种策略均保持 Qwen 实例存活，分叉请求评分与独立共享域冷算结果逐项相同，Whisper 输出也相同。两种写回策略均从位置 40 恢复。只保留曾复用位置使写回量降到三分之一；三次试验不足以判断 Whisper 启动耗时是否稳定受益。主存额度为 96 MiB，统计的字节包括 KV、INT8 布局的缩放张量和非分页递归状态。复验时，Qwen 清单使用 `--gpu-only --chunk 12 --kv-page-tokens 8 --kv-pool-mib 8 --prefix-cache-mib 104 --prefix-checkpoint-tokens 20 --prefix-share-scope local-regression --prefix-host-mib 96`，分别设置 `--kv-format native` 与 `--kv-format int8-token-head`。运行 `python3 -m replays.integration.host_prefix_asr QWEN_CATALOG WHISPER_CATALOG OUTPUT --pairs 3`。[BF16 回执](../replays/evidence/small-gpu/host-prefix-asr-bf16.json) · [INT8 回执](../replays/evidence/small-gpu/host-prefix-asr-int8.json)

### NPU 冷启动时回收另一个模型的主存前缀

在同一服务内运行 Qwen3.5-0.8B、Whisper-tiny 和 Intel NPU 上的 MNIST 分类图。沿用上一节的 3302 MiB CUDA 额度和三个前缀快照，打开全部写回。测试将服务主存容量设为 3821 MiB，给 NPU 冷启动申报 96 MiB 加载工作区，制造 52 MiB 共享主存缺口。执行使用真实权重和硬件。Qwen 全程驻留，Linux 的进程 RSS 从 `/proc/<pid>/smaps_rollup` 读取。

| KV 布局 | 归还未使用额度 | 淘汰后另行归还额度 | 实际解除映射 | Qwen RSS 下降 | 后续写回获批额度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 38 MiB | 14 MiB | 20,275,200 字节 | 19,796 KiB | 14 MiB |
| INT8 逐 token 逐头 | 39 MiB | 13 MiB | 19,914,752 字节 | 19,448 KiB | 13 MiB |

每次只淘汰一个主存快照，映射按整个快照释放。本次调度只收回缺口所需的整数 MiB。其余两份快照仍可命中。NPU 忙时计数分别增加 1044 和 960 微秒，两次输出均满足参考张量容差。Qwen 随后从位置 40 恢复，对 59 个输入 token 重算 19 个，返回的 next-token 评分与私有域冷算相同。新分叉产生写回需求后，主存额度分别从 44 MiB 回升到 58 和 57 MiB。

在有 NPU 驱动、模型 Python 和 ONNX 的环境中，使用上一节两份 Qwen 清单，分别运行 `python3 -m replays.integration.host_prefix_npu QWEN_CATALOG WHISPER_CATALOG MNIST_FIXTURE OUTPUT`。每种布局记录一次完整的资源借还和正确性验证。[BF16 真机回执](../replays/evidence/intel-npu/host-prefix-bf16.json) · [INT8 真机回执](../replays/evidence/intel-npu/host-prefix-int8.json)

### NPU 模型包跨请求恢复多块递归状态

在 Intel AI Boost 上用三个已编译的去噪图执行四步轨迹。每步对两个 FP32 向量分别提交一次图调用。模型包把任务、起始向量和逐步选择的图编码为前缀键；通用缓冲池保存同一已提交位置的两个状态。服务和直接加载的 Rust SDK 均以独立实例执行，设备忙时计数在实际派发后增加。下表记录共享服务的步数。

| 请求 | 恢复位置 | 实际执行步数 |
| --- | ---: | ---: |
| 私有域冷算、首次建立共享轨迹 | 0 | 各 4 |
| 前两步相同、后两步分叉 | 2 | 2 |
| 重复分叉请求，保留末步计算输出 | 3 | 1 |
| 更换初始状态、共享域或模型实例 | 0 | 各 4 |
| 原实例归还 1 MiB 主存额度后重复 | 3 | 1 |

两次命中都从一份 4096 字节的映射复制 16 字节到活动会话。分叉与重复的两个输出向量均与私有域冷算逐项相等。共享主存容量设为 276 MiB，第二个 NPU 实例冷启动时，第一个实例的前缀池从 2 MiB 收缩到 1 MiB，已分配的 28672 字节得以保留。离线 SDK 单实例连续执行冷算、建立、分叉和重复请求，步数分别为 4、4、2、1。该回放验证主存可访问的递归状态与同步图调用。

用 `tests/fixtures/npu_denoiser/build_fixture.py` 生成测试图，构建 release 服务和 `stream_input` SDK 示例，在可访问 NPU 节点且已配置 Level Zero 的环境运行 `python3 -m replays.plugins.npu_buffer_prefix COMPILED_PACKAGE OUTPUT`。独立的缓冲区校验和按页计费测试为 `python3 -S -m tests.runtime.buffer_prefix`。[逐请求真机回执](../replays/evidence/intel-npu/buffer-prefix.json)

### NPU 图间传递与共享主存准入

同一份已编译的转置图在 Intel AI Boost 工作进程内加载成两个独立实例，依次执行，每个实例处理 262,144 个 INT32 元素。一个 RTX 5060 Ti 扩散会话同时等待追加输入，服务共享主存额度固定为 899 MiB。两种路径仅改变中间结果的绑定方式，最后一张图均写回会话原有数组。

| 中间结果 | 原生端口复制总量 | Python 追踪分配峰值 | NPU 单步主存授额 | CUDA 会话释放前完成 |
| --- | ---: | ---: | ---: | --- |
| 返回独立数组后传给消费图 | 4 MiB | 1,058,987 字节 | 2 MiB | 否 |
| 直接传递生产图输出句柄 | 3 MiB | 10,230 字节 | 1 MiB | 是 |

直接传递保留了消费图的 1 MiB 输入复制。生产图省下 1 MiB 的输出复制，两个端口各自计入所属图的常驻预算。端口复制量取自原生适配器的 `memcpy` 字节计数。两种路径在共享服务和直接 SDK 的整块结果均与独立两次转置公式的 SHA-256 一致。单图只读输入也已复验：原地写回时 Python 额外张量暂存为零，单步授额 1 MiB，CUDA 会话释放前完成。[双图回执](../replays/evidence/intel-npu/port-forwarding.json) · [只读输入与三组对照](../replays/evidence/intel-npu/readonly-workspace.json)

同一工作进程又依次挂起三条请求，每条使用不同输入。第一条在让出设备前把输出存入自有数组；第二、三条借用端口。恢复第二条时，执行器在提交前拒绝已经过期的句柄，该次 NPU 忙时增量为零。第一条和第三条随后分别得到与各自输入对应的完整摘要，工作进程持续可用。[三会话回执](../replays/evidence/intel-npu/port-lifetime.json)

复验时先用 `src/products/muxrt/tools/build_intel_npu.py` 构建当前原生适配器。使用 `tests/fixtures/npu_integer/build_fixture.py` 生成的宽 INT32 图，运行 `python3 -m replays.scheduler.npu_session_workspace BLOB MODEL_PYTHON OUTPUT --chain` 对照双图，去掉 `--chain` 可复验单图。三会话回放使用 `python3 -m replays.plugins.npu_port_lifetime BLOB MODEL_PYTHON OUTPUT`。

### GPU 正在执行时单独启动 NPU 模型

在 RTX 5060 Ti 上保持一个实际执行矩阵乘法的 GPU 请求，依次提交同卡扩散模型和 Intel AI Boost MNIST 分类模型的启动请求。先等第一个启动请求涉及的物理域返回新采样，再提交第二个请求，使两版的排队条件一致。旧版（`0f2b601`）在三秒观察窗口内一直让 NPU 等待。修复后（`1a95b9f`），NPU 在 GPU 仍忙时就绪并正确完成数字分类，同卡扩散模型继续排队，GPU 请求最终返回 256。两版分类均为 3。单轮就绪观察时间包含服务轮询，不能用来估计一般启动性能。[两版真机回执](../replays/evidence/intel-npu/independent-prewarm.json)

在具备设备权限、模型 Python 环境和 MNIST 编译图的主机上，构建 release 版后运行 `python3 -m replays.scheduler.independent_prewarm MNIST_FIXTURE MODEL_PYTHON OUTPUT`。加 `--baseline OLD_ENGINE` 可重放旧版三秒观察窗口。

### 共享主存工作区归还后自动启动 NPU

在 RTX 5060 Ti 上执行矩阵乘法的 worker 为当前步分配并持有 64 MiB 主存暂存区。整机调度器的主存上限设为 896 MiB，GPU 实例常驻额度 768 MiB。在途合计 832 MiB，剩余 64 MiB。Intel AI Boost 的 MNIST 模型启动需要 112 MiB，其中常驻 96 MiB，工作区 16 MiB。两条设备队列均可独立计算。

| 对照条件 | GPU 工作区持有期间 | GPU 请求返回后 | NPU 启动请求数 |
|---|---|---|---:|
| 旧版 `873d79e` | 立即报告容量不足 | 再次提交才启动 | 2 |
| 修复版 `9a80713` | 保留请求，等待工作区 | 重新采样并自动启动 | 1 |
| 修复版，另将主存探测值限制到 111 MiB | 保留请求，等待工作区 | 复查后报告容量不足；移除探测限制并重试成功 | 2 |

三组 GPU 评分均为 256，NPU 分类均为 3，输出张量与参考值在容差内，设备忙时计数均有增加。111 MiB 是测试对真实采样结果施加的上限。运行 `python3 -m replays.scheduler.prewarm_workspace MNIST_FIXTURE MODEL_PYTHON OUTPUT --baseline OLD_ENGINE` 可复验。[真机回执](../replays/evidence/intel-npu/start-workspace.json)

### GPU 卸载回执与 NPU 启动共享主存

在 930 MiB 的服务主存额度内，RTX 5060 Ti 上的第一个 GPU 模型持有 900 MiB 的常驻额度。第二个 GPU 模型发来请求，触发第一个模型卸载。测试暂停本次服务的源 worker，固定从卸载命令发出到回执返回之间的观察窗口，然后单独启动需要 112 MiB 主存的 Intel AI Boost MNIST 模型。这些数值是服务授额。

| 观察项 | 旧版 `d0cb9a2` | 修复版 |
|---|---:|---:|
| 收到卸载回执前仍计费的主存 | 900 MiB | 900 MiB |
| 回执前 NPU 启动状态 | `skipped_capacity` | `waiting_release` |
| 最终完成分类所需的启动请求数 | 2 | 1 |
| GPU 替换模型和 NPU 都执行完成后的常驻额度 | 864 MiB | 864 MiB |

GPU 替换模型的输出与单独执行时相同，NPU 分类均为 3，输出张量满足参考容差。调度回归另覆盖部分回收：申请 30 MiB、实际只返还 10 MiB 时，启动仍受实际额度约束。当释放回执先于调度检查到达，调度器按回执后的采样再次判断。复验使用 `python3 -m replays.scheduler.prewarm_release MNIST_FIXTURE MODEL_PYTHON OUTPUT --baseline OLD_ENGINE`。[真机回执](../replays/evidence/intel-npu/start-release.json)

### 显式启动从其他模型借用空闲缓存额度

RTX 5060 Ti 上的 Qwen3.5-0.8B 保留 96 MiB 主存前缀池额度，其中 39,813,120 字节已经分配给快照。服务主存上限为 2752 MiB。Intel AI Boost 的 MNIST 模型需要 96 MiB 常驻额度和 16 MiB 启动工作区，首个分类请求还需 1 MiB 会话额度。使用共享服务的 `start_model` 单独启动 NPU，比较三条路径。

| 场景 | 启动行为 | NPU 启动请求数 |
|---|---|---:|
| 旧版 `c1f4bb7`，前台请求已触发 17 MiB 额度回收并取消 | 启动被跳过，回执到达后需再提交 | 2 |
| 当前版本，同样已有 17 MiB 回收在途 | 等待原回执后启动 | 1 |
| 当前版本，直接启动 NPU | 调度器主动借用 16 MiB；首个分类请求再借用 1 MiB | 1 |

三条路径归还的都是未分配额度，归还前后的快照占用均为 39,813,120 字节。NPU 分类为 3，张量通过参考容差校验。Qwen 继续使用原实例，从主存恢复同一 43-token 提示的前 40 个 token，只重算 3 个，评分与原始结果相同。调度回归还覆盖跨多个持有者逐笔借用、部分归还、拒绝归还和某个物理域独立不足。配置清单里的自动预热保持尽力执行；只有显式启动主动借用额度。

复验命令为 `python3 -m replays.scheduler.prewarm_quota QWEN_HOST_PREFIX_CATALOG MNIST_FIXTURE OUTPUT --baseline OLD_ENGINE`。测试固定 CUDA worker 的回执窗口，以便观察在途状态。[真机回执](../replays/evidence/intel-npu/start-quota.json)

### 显式启动等待正在工作的实例归还空闲额度

在 RTX 5060 Ti 上运行分成 14 步的 Qwen3.5-0.8B 评分，同时独立启动使用共享主存的 Intel NPU 分类模型。测试暂停 GPU 工作进程，确认它持有 96 MiB 主存缓存额度，已分配 39,813,120 字节。等待期间没有发出回收命令。恢复进程后按同一 GPU 工作进程的命令日志核对归还与计算的顺序。

| 情形 | NPU 启动请求次数 | 首次归还 16 MiB 后剩余的 GPU 计算步 |
|---|---:|---:|
| 旧版 `2fdda2b`，普通请求 | 2 | 0 |
| 交互策略，普通请求 | 1 | 13 |
| 交互策略，60 秒时限请求 | 1 | 0 |

旧版首次返回 `skipped_capacity`，新版首次进入 `waiting_safe_point`。三组 GPU 评分一致，NPU 分类都是 3，原 43 token 前缀再次评分时均重算 3 token。该用例验证不同计算队列竞争共享主存时的调度顺序。复现命令为 `python3 -m replays.scheduler.prewarm_safe_point QWEN_CATALOG NPU_FIXTURE OUTPUT --baseline OLD_ENGINE`，使用有权限访问 NPU 的测试环境。[逐组回放记录](../replays/evidence/intel-npu/start-safe-point.json)

### 初版调度架构综合审查

审查按四层十项职责追踪接入、选路、准入、派发、归还与故障恢复。修复了直连 SDK 对全局动作类型的依赖、服务与 SDK 的计划检查差异、观测流量下的派发饥饿，以及形状成本和时限预测之间的不一致。无调度器依赖的 SDK 构建已验证。完整报告含各模块状态归属、四模型串行对照与剩余时限缺口。[架构审查](archive/architecture-review.md)

## External model package replay

On an RTX 5060 Ti, the extracted W8 model retained 87.5% of the intermediate channels specified by its recipe. The original catalog and the independently packaged worker returned identical token IDs for six greedy requests and identical top-128 log probabilities and tail probability for a next-token request. The clean engine checkout ran against the installed release. Qwen generation, Kev classification, Whisper transcription and BGE similarity also matched their small-model regression fixtures. The isolation replay terminated the active text worker while a Whisper session remained open and checked its completed transcript and the surviving embedding worker. The report includes individual wall times and separates first installation from warm requests. [Replay measurements](../replays/evidence/4b/external-model-packages.json)

## Cloud selection and optional fallback

On an RTX 5060 Ti the same service selected the cached W8 optimized package for 4B and the optional standard Transformers package for 0.8B. The 4B package was initially served over loopback HTTP alongside a variant requiring an unsupported feature. The direct SDK and shared service ran the selected model. Offline generation and a top-128 next-token probe matched the original local W8 run, including the tail log probability. On one 0.8B chat request, the direct Transformers reference and both MuxRT fallback kernel choices generated the same 12 tokens. A separate offline start with only 6441 MiB reported available was refused admission before execution. [Replay evidence](../replays/evidence/4b/cloud-release-replay.json) · Selection regression

### Optional speculative decoding on the RTX 5060 Ti

The installed Qwen3.5-0.8B package exposes ordinary `ar`, full-precision draft `mtp-bf16` and `mtp-draft-int8` profiles. The target verifier uses BF16 in all three. Each profile completed a real chat request through the resident service with the same token IDs. The speculative profiles verified proposals during startup. [Service smoke result](../replays/evidence/edge-speculation/installed-chat.json)

An independent confirmation ran eight fixed GSM8K prompts at batch 1 for 64 output tokens, with 16 repeats and all prompt shapes warmed. MuxRT's full-vocabulary INT8 draft and BF16 verifier delivered 290.12 tokens/s. SGLang native BF16 MTP delivered 266.52 tokens/s and MuxRT full BF16 MTP delivered 265.46. Both MuxRT profiles matched the official MTP and ordinary MuxRT outputs in all 128 requests. The paired one-sided 95% lower bound on the INT8 draft speed ratio was 1.087. On eight independent mixed prompts MuxRT delivered 275.02 tokens/s versus 210.09, with 20 of 40 traces matching SGLang. The faster draft is an explicit deployment choice. DSpark on dense Qwen3-4B delivered 155.99 tokens/s against the original evaluator's 150.30 and matched its outputs on 70 of 70 requests. Primary results report complete requests, including prefill and transfer of final output IDs. [DSpark data and reproduction](../replays/evidence/dspark-qwen3-4b/README.md) · [Profile contracts and method coverage](speculative-decoding-references.md)

## Streaming response scheduling under shared GPU load

Qwen3.5-0.8B MTP, Whisper Tiny, BGE and a two-class CUDA projection ran with identical fixed grants and timestamped arrivals on one RTX 5060 Ti. With the per-append response target enabled, 12 of 12 audio chunks returned within 120 ms of scheduled availability, compared with 6 of 12 with it omitted. Final responses took 110 and 117 ms across the two enabled trials. Background generation delivered 276.79 versus 279.81 output tokens per active second. All partial results and final token IDs matched isolated ASR. Peer outputs, cancellation and fixed grants passed the replay checks. [Raw traces and summary](../replays/evidence/small-gpu/stream-response/summary.json) and [reproduction](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/README.md#per-chunk-response-targets).

## Load-time stage composition

The resolver checks package-declared stage contracts, representations and placement before admission. The isolated worker confirms the selected providers during load. Whole releases may leave every stage private. Regression coverage includes fallback selection, a change of provider or weights invalidating the measured envelope, and late replies during instance replacement. [Contract](model-packages.md) · [Memory profile replay](../replays/evidence/stage-composition/profile-identity.json) · Retired worker replay

The matched whole-package service panels cover 388 short and long Qwen generation requests, 42 W4A16 requests and 240 Qwen3.5-4B ordinary/BF16-draft/INT8-draft requests. Each generated sequence matched its recorded reference. The pruned INT8 replay also checks returned token distributions. The stage-aware regressions cover streaming Whisper, an interleaved diffusion denoiser and the audio, vision and causal stages of the Omni Thinker. [Whole releases](../replays/evidence/stage-composition/whole-release/summary.json) · [W4 and MTP](../replays/evidence/stage-composition/quantized-and-mtp/summary.json) · [Pruned package](../replays/evidence/stage-composition/pruned-int8/README.md) · [Diffusion and ASR](../replays/evidence/stage-composition/diffusion-audio.json) · [Omni](../replays/evidence/stage-composition/omni/replay.json)

Four-model GPU contention, standalone native NPU latency and simultaneous fixed GPU/NPU placements have separate measurements. The original and warmed native NPU comparisons are reported independently. Performance comparisons apply to the specified inputs, clock boundaries, affinity and hardware. [Four-model contention](../replays/evidence/stage-composition/mixed/README.md) · [Native and cross-device verification](../replays/evidence/stage-composition/npu/README.md)

Later service replays retained token equality across all six original Qwen panels and all three 4B MTP arms. The opt-in longer 0.8B slice and the 8B DFlash tree slice have separate solo measurements. Prompt lookup, EAGLE3 and assisted decoding use their original whole-request clock. Some differences are smaller than one percent, including regressions. [Six unchanged packages](../replays/evidence/stage-composition/whole-release/frame-replay/summary.json) · [0.8B longer slice](../replays/evidence/stage-composition/whole-release/solo-08b-long.json) · [DFlash crossover](../replays/evidence/stage-composition/dflash/8b-tree-slices/summary.json) · [Other decoder families](../replays/evidence/stage-composition/additional-decoders/README.md)

A bounded BGE graph reduced mixed-traffic median embedding latency from 7.31 to 6.01 ms in a four-start crossover, above the historical 5.72 ms. All audio chunks met the 120 ms target. Pinning disjoint host cores to each worker raised embedding latency in a separate replay. Cross-device DDIM transfers completed on real Intel NPU and CUDA hardware with a package-defined checkpoint after the first denoising step. [Embedding and mixed-traffic results](../replays/evidence/stage-composition/embedding/README.md) · [Per-device stage receipts](../replays/evidence/stage-composition/npu/ddim-transfer.json)

A native packed projection package confirmed load-time provider binding through both the Rust SDK and the service, including continuous batching of independent requests. Longer solo verification slices preserved all SmolLM2 and EAGLE3 reference tokens. A longer SmolLM2 graph changed a greedy token and was excluded. The packed BGE graph input lowered mixed embedding latency to 4.89 ms with all 24 audio chunks on time. The native Intel NPU worker improved median latency against both contemporary matched controls. The short-run median varied across starts and remained above the earlier frozen reference in the independent repeat. [Native projection](../replays/evidence/stage-composition/native-projection/README.md) · [Decoder slices](../replays/evidence/stage-composition/additional-decoders/slices/README.md) · [Packed BGE inputs](../replays/evidence/stage-composition/embedding/packed-inputs/summary.json) · [NPU input measurements](../replays/evidence/stage-composition/npu/native-input/README.md)

The 4B instruction checkpoint, full-width BF16 fusion and pruned INT8 release reproduced their complete archived 120-row distributions. On the full-width model, two same-grant packages differed only in weight-cache size. Keeping the tied projection resident reduced warm 12-token chat latency from 2238 ms to 335 ms. The sender and receiver used the public Unix service. A separate replay measured the original five 22-row quality gates. An optional stateless worker call also reduced short native NPU median/P95 latency to 915/1325 µs, while the warmed single-call median was higher than the same-worker two-call control. [4B prefill and generation](../replays/evidence/stage-composition/4b-prefill/README.md) · [Residency and transfer counters](../replays/evidence/stage-composition/4b-prefill/resident-service/README.md) · [NPU comparison](../replays/evidence/stage-composition/npu/stateless-inference/README.md)

The installed stage adapter replay changes the allocation for an unchanged model release from one byte to 64 MiB. The service measured each implementation once and reused each matching measurement on its next start. A separate four-start SmolLM2 comparison used the same installed decoder and verifier graph in the whole-package and explicitly bound paths. All 192 replies matched; the pooled rates were 433.48 and 433.14 tokens/s respectively. [Profile invalidation](../replays/evidence/stage-composition/installed-provider-profile.json) · [Matched verifier](../replays/evidence/stage-composition/additional-decoders/bound-target/matched.json)

The original DSpark and DFlash service panels reproduced 354 responses across five configurations. The 0.8B Qwen confirmation and transfer panels reproduced 504 responses across AR, BF16 and INT8 proposals. On a separate fixed 64-token panel, all four original MTP width and precision configurations reproduced 192 responses and exceeded their respective historical point estimates for whole-request and post-first-token throughput. Agreement with the archived official implementation is reported separately in each table. [DSpark and DFlash](../replays/evidence/stage-composition/additional-decoders/original-service/summary.json) · [0.8B confirmation](../replays/evidence/stage-composition/quantized-and-mtp/08b-service/confirmation/summary.json) · [Transfer set](../replays/evidence/stage-composition/quantized-and-mtp/08b-service/holdout/summary.json) · [0.8B widths and precisions](../replays/evidence/stage-composition/quantized-and-mtp/08b-widths/README.md)

The coincident-arrival comparison held the four device grants fixed. It compared the historical service, the current service with the same packages, and the current service with the selected audio implementation. All 36 audio requests met the 120 ms target. A separate 4B verification run measured foreground dispatch and total generation time. These decision probes use a CUDA package. Reproducing the original 110-second Kev workload still requires its original adapter and decision head, absent from the local model store. [Simultaneous arrivals](../replays/evidence/stage-composition/mixed/coincident/summary.json) · [4B verification under contention](../replays/evidence/stage-composition/mixed/xpress/summary.json) · [Original Kev workload](../replays/evidence/small-gpu/decision-prefill-pressure-110s-1.json)

Serializing cooperative OPEN requests directly from the caller reduced the 65,536-integer service median from 8.68 to 8.13 ms over four starts per controller. The matched GPU replay reproduced all four models' expected outputs under their fixed grants. The warmed and short native NPU comparisons retained separate distributions. A synchronous Level Zero queue regressed on short requests and was excluded. [Worker ingress and mixed traffic](../replays/evidence/stage-composition/worker-pipe/borrowed-input/README.md) · [NPU queue modes](../replays/evidence/stage-composition/npu/queue-mode/README.md) · [Final MTP replay](../replays/evidence/stage-composition/quantized-and-mtp/08b-widths/borrowed-open/summary.json)

Whisper selected the same compatible CUDA stage locally and through remote fallback. Early rejection of eight incompatible Python profiles reduced median resolver time from 191.76 to 8.29 ms. Staged CUDA and Intel NPU workers also preserved routing deadlines and recovered the last confirmed DDIM input boundary in both device directions. A demand-loaded CUDA replacement published its verified grant while executing its first request. In the matched four-model replay the new controller missed one of 12 audio deadlines by 0.23 ms. [Placement](../replays/evidence/stage-composition/placement/README.md) · [Deadline routing](../replays/evidence/stage-composition/npu/parallel-routes/README.md) · [Device recovery](../replays/evidence/stage-composition/npu/worker-recovery/README.md) · [Worker replacement and contention](../replays/evidence/stage-composition/worker-pipe/load-receipt/README.md)

The dispatcher bounds optional work when an ordinary request ages ahead of a pending stream response. It also preserves an active hard deadline against an equal-priority soft target. A Whisper package exercised this contract with up to four greedy steps per turn under the original fixed grant. With coincident four-model arrivals its audio P95 fell from 100.36 to 76.07 ms. Under simultaneous DDIM traffic both packages reproduced all 48 latents per start and the same transcript. Seven paired audio probes matched, including a 30-second input and a one-token output limit. [Scheduling policy](../replays/evidence/stage-composition/mixed/response-slices/README.md) · [Provider comparisons](../replays/evidence/stage-composition/mixed/decoder-providers/README.md) · [Bounded turns](../replays/evidence/stage-composition/mixed/bounded-turns/README.md)

A package-owned Qwen3.5 prefill provider retained the complete prompt and yielded between decoder layer groups under contention. In the final four-model crossover, embedding and decision P95 fell from 32.17 and 32.44 ms to 17.47 and 17.55 ms. The solo confirmation and holdout panels reproduced all 168 sequences. Paced audio latency varied across starts, and the older bounded-audio comparison still has slightly better generation metrics. [Qualification, protocol and raw comparisons](../replays/evidence/stage-composition/mixed/prefill-turns/README.md)

The same fixed-grant Qwen release can bind a prepacked INT4 proposal vocabulary at two draft widths or run the original INT8 profile. Each matched all 48 sequences on its own archived MuxRT panel. With simultaneous four-model arrivals, active generation measured 285.70, 325.69 and 335.17 tok/s for width-two INT8, width-two INT4 and width-three INT4. Changing precision or width changed some sequences on the mixed-topic holdout. [Per-profile and cross-profile checks](../replays/evidence/stage-composition/mixed/draft-vocabulary/README.md)

The resident Whisper package can coalesce resource reporting across a bounded decoder turn while checking time and yield requests between tokens. Paced width-two generation and ASR reduced final audio response from 64.39 / 56.44 to 50.93 / 54.76 ms in its paired comparison. Simultaneous ASR P95 rose by 2.09 ms. Seven service probes reproduced the original token IDs, and the package retained the same fixed grant. [Comparisons, session state checks and raw evidence](../replays/evidence/stage-composition/mixed/audio-forward/README.md)

A pretrained 35.7M-parameter image UNet ran deterministic DDIM sampling through the unchanged scheduler. Whole, bound eager and captured packages reproduced the direct Diffusers pixel hashes for six schedules and seeds, including interleaved sessions. With streaming ASR on the same device, capturing the UNet reduced the duration of the 48-image burst from 3.315–3.325 s to 2.642–2.650 s at the same two fixed grants. The single-step service request remained slower than a direct pipeline call. [Real image diffusion qualification](../replays/evidence/stage-composition/image-diffusion/README.md)

The image package can bind an entire DDIM update and precompute the UNet's time projections at activation. All 1,275 intermediate images matched exactly. Warm single-step requests and sustained image throughput improved over the prior graph on the same release. Demand-loaded first requests took about 0.3 s longer. A CPU/CUDA service test also verifies that occupied replica slots affect yield and routing decisions. [Image qualification](../replays/evidence/stage-composition/image-diffusion/prepared/README.md) · [Scheduler and mixed workloads](../replays/evidence/stage-composition/mixed/session-slots/README.md)

The executor and Rust service client can send ordered input chunks without constructing another JSON tree. A 65,536-integer stream measured 7.264 ms before and 6.484 ms after at the Rust client's median. All four-model output controls and audio deadlines held, while mixed decision and generation P95 increased in the paired crossover. [Input costs and mixed-response attribution](../replays/evidence/stage-composition/worker-pipe/stream-inputs/README.md)

A package-owned Whisper encoder can yield between two CUDA graphs while retaining its hidden state. For 64 staggered foreground decisions per provider, decision P95 fell from 8.71 to 5.61 ms and speech P95 rose from 46.40 to 46.69 ms. Each of 28 observed handoffs finished the decision before resuming the encoder. A selected cloud release supplied its own graph headroom within the existing 936 MiB GPU grant. [Workloads, state equivalence and deployment receipts](../replays/evidence/stage-composition/mixed/encoder-handoff/README.md)

Two busy CPU/CUDA replicas served an urgent request at the selected worker's first cooperative boundary. Raising the active CPU priority moved the handoff to CUDA. A separate four-model crossover preserved outputs, fixed grants and all audio deadlines, with higher observed speech and decision P95. [Replica selection and mixed replay](../replays/evidence/stage-composition/mixed/busy-replicas/README.md)

Cold fixed replicas suppress a yield only when their full grant fits outside existing resident grants. In a CPU/CUDA socket test a 1 MiB shortfall shifted the foreground handoff to CPU; exact-fit capacity placed it on CUDA. Building the grant ledger on demand reduced isolated dispatcher CPU cost. The accompanying four-model replay met every audio deadline and recorded higher tail latencies. [Boundary and latency measurements](../replays/evidence/stage-composition/mixed/fixed-grant-routing/README.md)

The fixed-grant controller reproduced all 388 frozen generation sequences. Eight of its twelve baseline throughput metrics reached their archived highs. The shortfalls were on the 0.8B and 4B long panels. A separate package profile raised the 0.8B solo result to 341.79 decode tok/s and 328.01 whole-request tok/s across two starts. Under a 42 ms device budget both whole-package profiles used 108 decode dispatches and met every audio deadline. [Historical throughput gate](../replays/evidence/stage-composition/whole-release/grant-admission/README.md) · [Verification counts and four-model replay](../replays/evidence/stage-composition/whole-release/long-turns/README.md)

The staged four-model confirmation pooled four starts per controller. All audio deadlines held. Active generation changed from 337.65 to 335.60 tok/s and speech P95 from 54.03 to 58.00 ms. Warm Intel NPU P95 changed from 1,822.63 to 1,819.34 µs while its median increased. [Both launch orders and native NPU evidence](../replays/evidence/stage-composition/mixed/fixed-grant-routing/README.md)

Cancelling a running width-three 0.8B generation shortened median dispatch wait for its replacement from 55.96 to 2.76 ms over 16 observations per binary. Median response fell from 95.53 to 44.83 ms with identical tokens and fixed grants. In a separate four-model test, raising stream priority changed audio P95 from 55.51 to 55.21 ms. [Cancellation timings](../replays/evidence/stage-composition/mixed/cancelled-turns/README.md) · [Stream priority crossover](../replays/evidence/stage-composition/mixed/stream-priority/README.md)

An installed stage adapter kept its entrypoint unchanged while a helper switched its CUDA tensor from 1 byte to 64 MiB. With the helper declared in the memory profile, the next launch measured the new allocation and the following launch reused it. The preceding service reused the 1-byte observation for both launches. All eight requests returned the same value. [Per-launch memory receipts](../replays/evidence/stage-composition/installed-helper-profile.json)

The optional 12-round XPress profile reached 117.71 decode and 113.14 whole-request tok/s on the 4B long panel across two starts. Both exceeded the previous best matched observations and all 128 outputs matched. A contemporary four-round control delivered 117.16 and 112.62 tok/s. Under a 42 ms budget, a co-resident decision saw essentially the same median wait. [Solo and contended 4B XPress results](../replays/evidence/stage-composition/whole-release/xpress-turns/README.md)

An eight-token Whisper turn preserved all 73 complete LibriSpeech outputs across two starts, used four dispatches for the final streaming chunk and reduced four-role speech P95 from 54.88 to 51.22 ms. All audio deadlines held. Simultaneous decision P95 rose from 14.43 to 17.14 ms, while a decision arriving during speech decoding saw a lower P95 in a separate replay. The cross-attention graph consumed more driver memory and showed little change in solo aggregate latency. [Corpus, mixed service and delayed decision trials](../replays/evidence/stage-composition/mixed/decoder-service/README.md)

A single service binary combined the longer 0.8B MTP and 4B XPress profiles with the frozen short and 8B profiles. All 388 sequences matched. Seven of twelve throughput metrics reached the earlier complete-suite highs and three reached the highs including the independent long-profile trials. The strict suite gate remains open. [Complete six-panel results and reproducible historical checks](../replays/evidence/stage-composition/whole-release/combined-profiles/README.md)

The Qwen3-8B FP8 DSpark short and long twelve-round profiles exceeded their prior individual decode and request rates on two starts each. All 212 outputs matched the frozen references. Separate cancellation trials retain the foreground and terminal-receipt timings. [DSpark profile qualification](../replays/evidence/stage-composition/whole-release/dspark-turns/README.md)

## Selected MTP ownership and multimodal text providers

The explicitly selected 0.8B, 4B and 8B releases reproduced all 388 frozen responses over six separate GPU service starts. The 0.8B short profile owns verifier outputs after each round and the long profile owns them before returning a resumable session. The 8B short profile uses a package-owned projection graph. The six panels reached 12/12 original throughput rates and 0/12 matched historical highs. Each recorded request policy and fixed worker grant was checked. [Complete selected suite](../replays/evidence/stage-composition/whole-release/mtp-turn-ownership/selected/suite/README.md)

The former 0.8B short package continued after an explicitly requested stop ID. The selected package returned the exact prefix. Early-stop and full-length throughputs are qualified on separate workloads. The long profile also matched two interleaved 256-token requests. [Stop handling and cancellation](../replays/evidence/stage-composition/whole-release/mtp-turn-ownership/README.md) · [Final profile qualification](../replays/evidence/stage-composition/whole-release/mtp-turn-ownership/selected/README.md)

The optional Omni text attention provider reuses checkpoint projections and the original session cache after multimodal prefill. All 96 crossover responses matched. Image and audio latency improved in that comparison, while the combined input favored the original provider. [Omni stage comparison](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/omni/README.md)

The controller validates the resolved deployment before publishing its Unix endpoint and routes continuations to the session's owner. A failed stage configuration was corrected and restarted at the same endpoint. The latest six real generation panels produced all 388 frozen outputs. Two of twelve rates reached the highest observations including the intermediate crossovers. Fixed-grant replacement, real NPU service, four-model GPU arrivals, DDIM and Omni replays have separate receipts. [Whole-package timings](../replays/evidence/stage-composition/owner-routing/generation/shipped-suite/README.md) · [Stage and device replays](../replays/evidence/stage-composition/owner-routing/accelerators/README.md) · [8B startup timings](../replays/evidence/stage-composition/owner-routing/startup/README.md)

The release with model-specific worker environments and grouped verification reproduced 388 frozen token sequences at batch one across six GPU service starts. Across short and long decode and full-request rates, 12/12 matched or exceeded the pre-existing highs and 2/12 matched or exceeded the highs including this round's exploratory panels. On the concurrent four-model replay, the new staged generator reached 345.87 active tok/s versus 335.79. All six 120 ms speech deadlines held in each arm. Speech P95 rose from 54.92 to 59.06 ms and decision P95 from 10.51 to 15.13 ms. Each role contributed six arrivals per arm. [Timing tables, verified inputs and service receipts](../replays/evidence/stage-composition/owner-routing/generation/grouped-query-verification/README.md)

The external device-class regression ran a compiled three-step denoiser on the Intel NPU under both the built-in queue ID and a site-defined ID. Both retained the same 145 MiB fixed grant, output and stage binding. The release reproduced all 388 frozen generation sequences. Six short and long panels remained below their individual historical throughput highs. Four concurrent GPU workloads matched their isolated controls. [Layer and plugin qualification](../replays/evidence/stage-composition/plugin-boundaries/README.md)

The service and offline SDK retained their resolved adapters and batch requirements when a model edited its load configuration. A 4B XPress release selected its verifier at startup while its ordinary autoregressive profile continued to run independently. Across three starts of the same release, long decode ranged from 124.13 to 124.17 tok/s and short decode ranged from 248.56 to 248.92 tok/s. The six primary language panels reproduced all 388 frozen sequences and reached four of twelve historical throughput highs. The four-model CUDA replay met all six speech deadlines. A physical NPU denoiser and a replacement CUDA worker confirmed device and instance ownership separately. [Per-start traces and cross-layer qualification](../replays/evidence/stage-composition/plugin-boundaries/resolved-workers/README.md)

A package-owned recurrent verifier reproduced 176 frozen 0.8B sequences and reached the previous short and long decode and whole-request highs on the primary run. Across 0.8B, 4B and 8B the full suite matched 388 requests and reached five of twelve archived throughput highs. With four models sharing one GPU, all speech chunks met 120 ms. The pooled maximum rose from 63.91 to 75.39 ms across twelve chunks per arm. The image, Omni and NPU checks each compared outputs with their own reference. [Workload comparisons, activation receipts and raw traces](../replays/evidence/stage-composition/plugin-boundaries/recurrent-verifier/README.md)

The service and offline SDK ran a local denoiser through a site-defined physical NPU queue. A mixed local and indexed deployment retained the host inventory. A release-owned greedy prediction provider ran on both a 4B chain verifier and an 8B tree verifier. All 388 frozen language requests matched token by token, and 3 of 12 throughput measurements reached their archived highs. The four-model CUDA replay met all 24 speech deadlines. [Layer, plugin and performance qualification](../replays/evidence/stage-composition/plugin-boundaries/graph-prediction/README.md)

An embedding release independently bound tokenizer, encoder, row-turn and CUDA graph capture providers. Three capture configurations reproduced the same nine outputs through the service and offline SDK under identical fixed grants. Capturing both transfers saved about 7 μs on isolated short inputs, while the four-model service recorded higher embedding P95 on both starts. The package retains device output by default. [Measurements and replay instructions](../replays/evidence/stage-composition/plugin-boundaries/embedding-graph-io/README.md)

A package with a built-in CUDA stage retained the same model revision across a loader change that increased its test allocation from one byte to 64 MiB. Before the fix, the third and fourth starts reused the one-byte measurement. After the fix, the third measured 67,108,864 bytes and the fourth reused that result. All eight requests returned the reference output. [Profile keys and tensor measurements](../replays/evidence/stage-composition/plugin-boundaries/internal-stage-profile.json)

The minimal Python distribution includes the checkpoint contract used by both plan construction and worker activation. With only the host and CUDA device providers installed, the CLI, offline SDK and shared service loaded an external denoiser. The SDK also verified that changing only package code changes its revision. Standalone package regression · [CUDA outputs and three entry points](../replays/evidence/stage-composition/plugin-boundaries/standalone-package.json)

Plan-ID routing preserved placement checks and reduced pinned request ingress on a 1,024-plan catalog. Six language panels reproduced all 388 frozen outputs and reached two of twelve throughput highs. Independent runs verified four-model GPU contention, image diffusion, Omni and a physical NPU through a site-defined queue. A capture provider incompatible with the fixed CUDA allocator could reject activation while another model retained its PID, output and fixed grant. [Cross-layer results and raw evidence](../replays/evidence/stage-composition/plugin-boundaries/pinned-routing/README.md)

With 256 resident plans and a blocked compute queue, the timed single-replica host poll fell from 12.26 to 6.28 µs across two starts per controller. All 388 frozen generation outputs matched. One of twelve language rates reached its recorded high. Both four-role GPU starts held their grants and matched the controls, with no new best across the five mixed metrics. The NPU also enforced its fixed grant. [Per-start results, host fixture and hardware receipts](../replays/evidence/stage-composition/owner-routing/replica-admission/README.md)

Independent startup configuration for factories and binders passed both positive and rejected-provider tests. Six GPU language panels matched all 388 outputs and reached 0/12 archived rate highs. Standalone CLI, SDK and service inference, overlapping multimodal inference, and a physical NPU diffusion worker have separate receipts. [Activation ownership qualification](../replays/evidence/stage-composition/owner-routing/replica-admission/README.md#factory-and-binder-configuration-ownership)

An activation retains the readiness callbacks it resolved at startup. A Whisper release used its own decoder slot to capture initialization for a four-token prompt. The isolated first token arrived about 6.2% sooner for both tested languages. Across 73 utterances the two full-request runs per release showed no consistent improvement, so the provider remains optional. All 388 frozen language outputs matched. This build reached none of the twelve language or five mixed-workload performance records. A failed sibling startup preserved the healthy GPU worker and its grant. The physical NPU passed its independent grant and output checks. [Per-layer checks, crossover measurements and reproduction](../replays/evidence/stage-composition/plugin-boundaries/decoder-prefix-activation/README.md)

With 512 background requests queued, selecting a running single-request owner for a foreground handoff took 181 ns versus 1,368 ns in the previous dispatcher. A batched turn still protected every row's deadline. Two four-model CUDA starts per build reproduced all outputs and fixed grants. Decision P95 across the twelve requests per build changed from 13.06 to 8.88 ms, while active generation throughput changed from 363.32 to 362.95 tok/s. Two isolated starts also showed that the same 93-token prefill reached its first layer boundary in 5.57–5.92 ms after a 1.6 s idle interval and in 1.75–1.82 ms on immediate reuse. All 388 language outputs matched, with 0/12 throughput highs. [Controller, idle timing, service and device evidence](../replays/evidence/stage-composition/owner-routing/foreground-handoff/README.md)

### Device configuration isolation and an independently selected draft ranker

An 8B release selected a different provider for `propose.rank` under the same 15,360 MiB CUDA grant. Across two fresh starts per configuration, pooled decode throughput rose from 112.221 to 112.445 tok/s on long outputs and from 217.704 to 218.210 tok/s on short outputs. Every paired request produced the same tokens and verification counts. The ordinary autoregressive and speculative profiles both ran through the offline SDK. An incompatible ranking contract failed before the service published its socket.

The six language panels matched 388/388 frozen outputs and reached 5/12 previous throughput highs. The four-model service replay matched its isolated controls and met all six 120 ms audio deadlines. Its four P95 latencies exceeded their best recorded values and its generation throughput fell short of the previous high. Physical NPU inference, denial of an additional fixed grant and a delayed reply from a retired CUDA worker were checked separately. [Runs, deployments and qualification limits](../replays/evidence/stage-composition/plugin-boundaries/markov-rank/README.md)

### Time budgets at cooperative worker boundaries

A single worker turn and a resident-weight renewal can stop forecasting once an eligible waiting request has zero spare time. The batch path still tracks every candidate's margin. With a waiting stream ahead of 512 untimed entries, the host budget check fell from 3,127 to 113 ns. With the stream last, the same check took 3,153 and 3,099 ns. Both arms returned the same allowance. Six language panels matched 388 frozen outputs, with 0/12 preceding throughput highs. Four co-resident models reproduced their controls and met every 120 ms audio target, with 0/5 preceding mixed records on the first updated default start. An independent speech-only experiment matched 73 utterances twice per release and reduced corpus median latency from 21.95 to 20.79 ms. [Complete comparisons and device receipts](../replays/evidence/stage-composition/owner-routing/stream-allowance/README.md)

The shared service and offline SDK consumed the same 42 ms deployment setting and returned the same 23 Whisper tokens on CUDA. All 388 isolated language requests and both four-model replays reproduced their controls. The shipped build reached 0/12 language throughput highs and 0/5 mixed-workload records on its default speech release. The physical NPU passed its inference and fixed-grant denial checks. [Deployment and hardware qualification](../replays/evidence/stage-composition/owner-routing/deployment-slices/README.md)

The private worker pipe now uses the existing byte-search dependency to delimit JSON replies. A cached 1,536-float response took 79.6 / 72.2 µs of scheduled work before and after the change. All 388 language results matched. The updated build reached 0/12 language and 0/5 mixed historical records. [Numeric frames, encoding costs and device checks](../replays/evidence/stage-composition/worker-pipe/numeric-frames/README.md)

### Per-activation worker result encoding

A Python target's optional result encoder is resolved in the plan and confirmed
in the worker's load receipt. A missing callable or an unconfirmed selection
rejects that instance. HTTP and offline SDK inference preserved all 1,024
tested binary64 values. BGE's median service latency improved at eight of nine
input shapes. Under four-model contention its embedding P95 increased from
13.77 to 14.88 ms. The six language panels matched all 388 frozen outputs and
reached one of twelve historical throughput records. The encoder remains a
per-target deployment option. [Test conditions and results](../replays/evidence/stage-composition/worker-pipe/numeric-encoder/README.md)

### Cold fixed requests competing with an active instance

When returning a turn would preserve every blocking instance's fixed grant, the
dispatcher checks sampled headroom before asking for that boundary. A live CUDA
counter kept its three steps in one turn at a controlled 1 MiB shortfall. With
headroom restored, the queued foreground request ran between background turns.
The scheduling hint and final process-wide launch admission have separate
owners. [Controlled replay, multi-model measurements and historical comparison](../replays/evidence/stage-composition/owner-routing/fixed-handoff/README.md)

### Installed stage code and shared releases

A ZIP-installed Whisper decoder stage reproduced 73 complete ASR outputs.
Whisper, BGE, decision and generation workers shared a GPU with identical
outputs and fixed grants across both stage delivery formats. Updating a
ZIP-installed CUDA calibration stage triggered a new measurement, and a second
launch reused it. On a 64-plan catalog sharing one release, the median status
query fell from 1,362 to 174 µs. The six language panels matched all 388
reference outputs and reached two of twelve historical throughput highs.
[Run conditions, speech latency and historical comparisons](../replays/evidence/stage-composition/plugin-boundaries/archive-release-observation/README.md)

### Independent queues and in-flight deadlines

Two Whisper streams shared a GPU while a hard-deadline request ran on CPU.
In both crossover pairs the timed stream took the first available GPU turn.
Its delay after release of the GPU fell from 8.56–9.03 ms to 0.053–0.054 ms.
Both workers retained their 936 MiB GPU grants and reproduced the transcript.
Six language panels reproduced 388 sequences and reached three of twelve
historical rate records. [Controlled ordering, mixed-load latency and host timing](../replays/evidence/stage-composition/owner-routing/in-flight-deadlines/README.md)

### Activation ownership and scheduling across model families

Runner preparation and checkpoint hooks receive private plan data. An installed encoder and an installed stage provider share the same source resolver. A package-supplied Python worker rejected a shadowed encoder before constructing the model. Four GPU replays per speech release exercised opaque and stage-bound execution alongside DDIM, with both model grants held throughout. Six language panels reproduced all 388 sequences. The final twelve rates were 0.020% to 0.186% below their individual historical highs. A shorter-first scheduling experiment accelerated decisions and increased embedding latency under controlled contention, so it remains experimental. [Layer diagram](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/repository-layout.md#how-a-package-reaches-the-device) · [Module, latency and hardware results](../replays/evidence/stage-composition/owner-routing/measured-peer-turns/README.md)

### Activation checks and deadlines on resumed worker turns

A missing declared Python ABI readiness hook rejects a replacement before it can publish its runner. With a shared monotonic clock, the model charged an 80 ms worker delay to a competing deadline on both test starts. Nine BGE input shapes had lower median service latency in both encoder crossovers. The final four-model runs retained every fixed grant, met all twelve speech deadlines and missed all five individual historical performance records. The final six language panels reproduced 388 sequences and reached 0/12 throughput highs. [Layer ownership, measurements and hardware receipts](../replays/evidence/stage-composition/owner-routing/continuation-clock/README.md)

### Device-specific stage files and fixed-plan discovery

The service and SDK ran a profile with an unselected provider module omitted from the device target. Selecting the excluded module failed catalog construction. A CUDA package exposed the 96 MiB calibrated input workspace across a restart while a single 640 MiB grant backed its instance. A delayed reply from a retired CUDA worker left its replacement's 416 MiB reservation intact. The four-model GPU replay met all 24 shipping speech deadlines and reproduced the isolated outputs. Each of the four shipping starts missed all five individual mixed-workload records. The six shipping language panels matched all 388 sequences and reached 0/12 historical throughput highs. [Layer ownership, timings and accelerator receipts](../replays/evidence/stage-composition/owner-routing/worker-model-views/README.md)

### CUDA BF16 grouped projections and attention output

On RTX 5060 Ti the new worker reproduced all 32 routed sequences across
four alternating native starts. Pooled prefill improved 4.58% and decode
changed by 0.04% at the same sampled peak. Against SGLang 1.0.0 with
identical explicit BF16 weights, four comparisons on 64 distinct prompts
met the point targets with no lost answer. Two prefill intervals crossed
the +10% threshold. BF16 vocabulary rounding remains optional. The earlier
explicit vLLM panel with inconsistent first tokens remains rejected.
[Configuration, negative results and raw measurements](../replays/evidence/agent-mix/bf16-matrix/routed/README.md#compact-cuda-grouping-and-bf16-attention-output)

### Paged BF16 attention workspace

The generic dense plugin imported SmolLM2-135M-Instruct with four sessions
without editing the descriptor. Its automatic BF16 cache matched explicit
BF16 inspection. The direct attention output passed CUDA column, padding
and guard comparisons for 64- and 128-channel heads. Four simultaneous
generations fit at 824 MiB on dense and 3078 MiB on MoE, where the previous
worker required 826 and 3082 MiB. The new limits preserved all output IDs.
Sampled process peaks stayed flat. Seven native comparisons include
negative results and two full-window controls.
[Evidence and live limit check](../replays/evidence/agent-mix/bf16-matrix/paged-columns/README.md)

### Batched paged vocabulary projection

Four-session raw vocabulary decode improved 28.53% over the previous
native worker. The encoded control changed by 0.09%. Independent BF16
decode missed +15% against both vLLM and SGLang. Each engine solved one
of 32 tasks. At both workspace limits and one entry over each limit,
batched greedy and seeded sampling matched isolated generations.
[Native controls and external failures](../replays/evidence/agent-mix/bf16-matrix/paged-readout/README.md)

### Four-row CUDA projections and independent KV append

The four-input projection matched separate row-major results at six
widths. Independent attention reproduced FP32 and BF16 page updates
across a page boundary. The worker uses separate graphs for dependent
prompts at eligible widths. At four sessions on SmolLM2-135M-Instruct,
BF16 decode gained 11.75–11.95% over vLLM and 4.24–4.29% over SGLang.
Both missed the +15% gate. All engines solved one of 32 tasks.
[Device measurements, controls and live service orders](../replays/evidence/agent-mix/bf16-matrix/paged-readout/append/README.md)

### Graph worker large-vocabulary greedy reduction

On RTX 5060 Ti, Qwen3-0.6B BF16 capacity 528, Torch export and ONNX
produced byte-identical manifests, weights and workers. The checkpoint
audit covered 311 parameters. Single-stream graph_baseline used vLLM
0.35.0 with --capture-lengths, BF16 KV, no speculative decoding or
prefix reuse, and 16 greedy outputs. Two rounds warmed each length.
Eight distinct seeded random prompts per length remained, repeated
in ABBA order. First-ID timing includes client overhead.

| Input IDs | Previous decode IDs/s | Block decode IDs/s | First-ID speedup vs vLLM | Decode speedup vs vLLM |
|---:|---:|---:|---:|---:|
| 16 | 219.0 | 226.6 | 1.565x | 0.786x |
| 128 | 211.1 | 218.1 | 0.905x | 0.760x |
| 512 | 191.6 | 198.7 | 0.770x | 0.721x |

[Warp](../replays/evidence/graph-checkpoint/qwen3-vllm-warp.json) and
[block](../replays/evidence/graph-checkpoint/qwen3-vllm-block.json)
preserved all IDs within each engine. Seven of 24 sequences differed
between engines in both runs. These synthetic prompts cannot establish
task accuracy. External performance and parity remain open.

CUPTI measured greedy selection at 204 versus 46 microseconds per
decode step for a 512-token prompt. Large vocabularies (32768 or more)
use 32 warps, retaining the lowest index on ties. The standalone
[CUDA regression](../replays/benchmarks/graph_cuda/argmax.cu) uses the
graph worker build flags and covers ties, invalid scores and unused
slots. The timing profiles are qwen3-profile-{warp,block}.json next to
the ABBA reports. Projection calibration produced no accepted change.

### 诊断投影预算与生产显存

[四轮交错回放](../replays/evidence/graph-checkpoint/qwen3-workspace.json)
固定 RTX 5060 Ti、Qwen3-0.6B BF16、同一 CUDA 工作程序、权重和 512 行生产上限。
对照计划允许完整诊断一次投影 512 行，候选由 AxonMill 按 5 MiB 预算推导出
17 行。工作区从 222466816 字节降至 72050176 字节，每会话预留从 213 MiB
降至 69 MiB。两次对照的进程峰值均为 1600 MiB，两次候选均为 1472 MiB。
24 组生产输入在四轮中的生成 ID 与前次基线完全相同。该结论限单会话。

生成测试另用小词表核对 35 个提示
位置和一个解码位置。完整诊断按 17、15、3、1 行执行，逐行 logits 精确匹配，
绑定观测仍只投影两次末行。Torch 和 ONNX 的追加及重放回归各验证 141 个位置。
真实 Qwen3 输入 ID 3 至 21 时，诊断预填充从一次变为两次，20 个位置各
151936 个 logits 全部一致，输出均为 22、23。此例仅验证分块前后，
与外部引擎的差异仍按独立对照记录。

### 图执行器统一分页读取

删除 CUDA 图工作进程的 History、Sequence 及整数反馈各自的页寻址逻辑。
矩阵乘、分组注意力和生成反馈共用只读 TokenRows，绑定时检查提交位置与页宽。
原生张量执行器仍独占页目录、分配、提交和回滚。该变更限 graph-cuda，
独立 dense-cuda 的物理页池使用不同布局，迁移仍待完成。

在同一 RTX 5060 Ti 上，分别使用内置测试计划与 AxonMill 计划运行
`builders.graph.check_prefix`，两套输出分别与改动前逐字节一致。覆盖严格掩码、
有限掩码、无掩码及 35 行跨页输入。`builders.graph.check_generation`
在 Torch 和 ONNX 的追加、重放四个组合中每组验证 141 个位置，最大误差为零。
Qwen3 工作区回放中的 24 个样本生成序列及 19 行提示的诊断摘要与原记录一致。

[两组 CUPTI 记录](../replays/evidence/graph-checkpoint/qwen3-page-views.json)
均按旧、新、新、旧顺序采集，提示 512 行，随后解码 15 步，每次测量四个请求。
固定页宽编译的候选解码注意力约 852 微秒，旧实现 794 至 797 微秒，未采用。
该组最后一次采集检测到重叠区间后重新采集。最终版从已校验的目录传递页宽，
解码注意力 786.6 至 787.4 微秒，同组旧实现 787.0 至 796.5 微秒。
这里只验证迁移开销，不据此判定外部吞吐达标。

本地解包的 CLI 与更新后的导入器、工作程序组合验证 AxonMill 的导入后检查。
在同一 17 行诊断配置下，69 MiB 会话预算通过，68 MiB 被拒绝，未发布部分制品。

### Dense 与通用图共享贪心选词

删除 Dense 的私有 greedy.cuh。两条路径共用[设备端分数排序和跨块扫描](../src/plugins/devices/cuda/native/include/muxrt/greedy.cuh)，
并列分数选最小 ID，正负零等价。Dense 保留 FP32 原子归约和原有 NaN 规则。
通用图遇到非有限分数时拒绝生成。单行且词表至少 32768 项时，用 128 个线程块
生成 512 个局部结果，再合并到原有的整数反馈页。额外 4096 字节由会话工作区
计入预留。多行完整诊断保留每行一个线程块。

Dense 的 readout 和 prefill CUDA 回归在迁移前后均通过。通用图的 CUDA 回归
覆盖跨块并列、尾项、无穷、NaN、正负零以及重复使用临时空间。Torch 和 ONNX 的追加
与完整重放各核对 141 个位置。[SmolLM2 合批](../replays/evidence/graph-checkpoint/smollm2-split-batch.json)
在宽度 1 和 2 下生成一致，宽度 2 在两个阶段均实际合批。此处基础包无配对投影元数据，
使用独立投影。

在 RTX 5060 Ti 上，Qwen3-0.6B BF16 输入 512 行，后续解码 15 步。
[旧版本](../replays/evidence/graph-checkpoint/qwen3-profile-rows.json)每步选词 46.23 微秒，
[新版本](../replays/evidence/graph-checkpoint/qwen3-profile-split.json)两次内核合计 5.44 微秒。
[SDK 交错测试](../replays/evidence/graph-checkpoint/qwen3-split-sdk.json)固定清单、权重和 19 行提示，
逐值对齐 19 × 151936 个 logits。24 对样本中后续 16 个 ID 的中位耗时从 70.60
降至 69.95 毫秒，约减少 0.9%。

[外部 ABBA 对照](../replays/evidence/graph-checkpoint/qwen3-vllm-split.json)
在 16、128、512 行输入下的解码吞吐依次为 vLLM 的 79.9%、76.9%、72.3%。
两边各自的生成序列与上次外部对照完全一致，仍有 7/24 个跨引擎差异。
三档均未达到外部目标。Dense 的手写层内前向仍保留。

### 128 维注意力的分列读取

单行查询下，128 维头分成两组 64 列，每个线程块重新计算完整 QK 分数，
并在计算期间异步读取自己的 V 列。各组保持原有 BF16 舍入和累加顺序。
工作进程按硬件可用共享内存及每线程异步复制上限选择实现，容量不足时保留直接读取。
64 维头维持 128 行启用条件。多行提示的八行分组路径保持不变。

RTX 5060 Ti 上固定 Qwen3-0.6B BF16、模型清单、权重和 512 行生产上限。
[设备追踪](../replays/evidence/graph-checkpoint/qwen3-attention-profiles.json)按可见位置核对每步 28 层的绑定。
[SDK 交错回放](../replays/evidence/graph-checkpoint/qwen3-attention-sdk.json)使用
`python -m replays.benchmarks.graph_layouts "$host" "$base" "$candidate" --panel`，
每档先预热四对，再测量 24 对相同的连续 ID 提示。追踪每次记录 15 步，SDK 计时记录后续 16 步。

| 输入长度 | 每步注意力旧 / 新 (μs) | 后续 16 步旧 / 新 (ms) | 首 ID 旧 / 新 (ms) |
|---:|---:|---:|---:|
| 16 | 151.55 / 102.52 | 69.29 / 68.71 | 4.76 / 4.78 |
| 128 | 320.18 / 148.88 | 72.36 / 69.76 | 8.35 / 8.41 |
| 512 | 795.77 / 436.04 | 80.11 / 74.48 | 21.25 / 21.29 |

首 ID 中位延迟略有上升。单流解码收益随上下文增长，其他 GPU 尚未复验。
[独立 CUDA 回归](../replays/benchmarks/graph_cuda/attention.cu)打乱 K 和 V 的物理页次序，
64 维头的 9 个长度与 128 维头的 16 个长度在两个实现间逐字节一致。
生成回归覆盖两种头宽、1025 行回退、跨页和分组尾行，Torch 与 ONNX 的追加和重算均通过。

[外部 ABBA 回放](../replays/evidence/graph-checkpoint/qwen3-vllm-attention.json)
固定 vLLM 配置，两边各自的 24 条输出均与改动前一致，跨引擎差异仍为 7 条。
三个长度的解码吞吐分别为 vLLM 的 80.7%、79.8%、77.8%，未达到发布条件。

### 按设备并行度选择普通投影

RTX 5060 Ti，Qwen3-0.6B BF16，同一清单与权重。
[原始绑定](../replays/evidence/graph-checkpoint/qwen3-projection-base.json)和
[设备分派](../replays/evidence/graph-checkpoint/qwen3-projection-grid.json)
逐次对齐算子记录与 CUPTI。512 行提示下，1024→1024 和 2048→1024
单行投影分别减少约 9.8% 和 10.2% 的内核时间。1024→2048 预填充改为
64 行复用，其余普通分块投影保持 32 行。预填充设备跨度 20.77→20.47 ms，
每步解码跨度 4.53→4.39 ms。[校准复验](../replays/evidence/graph-checkpoint/qwen3-projection-qualification.json)
未选出超过新默认方案的候选，未发布缓存。

[SDK 配对](../replays/evidence/graph-checkpoint/qwen3-projection-paired.json)固定连续输入 ID，
每档测量 24 对。另用[随机提示 ABBA](../replays/evidence/graph-checkpoint/qwen3-vllm-grid.json)
对照相同配置的 vLLM。两组提示不同，计时分别列出。

| 输入长度 | SDK 后续 16 ID 旧 / 新 (ms) | MuxRT / vLLM 解码 ID/s |
|---:|---:|---:|
| 16 | 68.83 / 66.64 | 239.48 / 287.85 |
| 128 | 69.76 / 67.21 | 236.60 / 287.26 |
| 512 | 74.50 / 72.62 | 221.57 / 274.58 |

跨引擎仍有 7/24 条生成序列不同，各自与此前输出一致。三档解码均未达标。
[CUDA 测试](../replays/benchmarks/graph_cuda/projection.cu)在同一张卡上注入三种
多处理器数量，13 组形状的所有候选逐字节对齐，实际跨设备收益尚待验证。
调优回归覆盖 65 行尾块和三候选缓存、
重启、版本变化和损坏记录。Torch 与 ONNX 追加及重算各验证 141 个位置。

## RMSNorm 与旋转位置编码融合

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#rmsnorm-与旋转位置编码融合)。
RTX 5060 Ti，Qwen3-0.6B BF16，容量 528，贪心生成，无剪枝、无投机。
Torch 导出与 ONNX 生成的融合清单和权重分别逐字节一致。
[原计划](../replays/evidence/graph-checkpoint/qwen3-rms-control.json)与
[融合计划](../replays/evidence/graph-checkpoint/qwen3-rms-fused.json)使用相同 worker。
512 token 预填充少启动 56 次内核，后续 15 步少启动 840 次。
[配对测试](../replays/evidence/graph-checkpoint/qwen3-rms-sdk.json)中，
20 个位置各 151936 个 logits 的摘要相同，三档生成 ID 一致。

| 输入 token | 首 ID 毫秒，原版 / 融合 | 后续 16 ID 毫秒，原版 / 融合 | 首 ID 速度比，MuxRT / vLLM | 解码速度比，MuxRT / vLLM |
|---:|---:|---:|---:|---:|
| 16 | 4.725 / 4.732 | 66.799 / 65.729 | 1.495 | 0.840 |
| 128 | 8.444 / 8.361 | 67.781 / 66.992 | 0.879 | 0.837 |
| 512 | 20.869 / 20.400 | 72.263 / 71.645 | 0.799 | 0.812 |

后两列来自独立的[跨引擎测试](../replays/evidence/graph-checkpoint/qwen3-vllm-rotary.json)，
每次生成 16 个 ID，首 ID 包含预填充和首轮采样，后 15 个用于计算解码速度。
两引擎各自与上一轮输出一致，互相比仍有 7/24 条序列不同。
短输入首 ID 没有观察到收益，融合维持可选。准确率和性能尚未通过发布验收。

## BF16 首次生成分歧

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#首次生成分歧回放)。
对照[融合后的跨引擎报告](../replays/evidence/graph-checkpoint/qwen3-vllm-rotary.json)，
7 条有分歧的样本重放后，两侧各自的 16 个 ID 均与原报告一致。
[候选分数](../replays/evidence/graph-checkpoint/qwen3-first-scores.json)来自
同一输入、同一已生成前缀。1 条在首 ID 分歧，6 条在后续解码分歧。

其中 3 条仅 MuxRT 最高分并列，3 条仅 vLLM 最高分并列。每次并列都选中较小 ID。
第 23 号样本在生成第 2 个 ID 时，两端分别领先 0.0625 和 0.1875，排序相反。
只改并列处理无法解决全部差异。
[独立检查点回放](../replays/evidence/graph-checkpoint/qwen3-score-control.json)
用 Transformers eager BF16 在 CUDA 重算完整前缀，不启用缓存。
7 次首选中 6 次与 vLLM 一致，1 次与 MuxRT 一致。样本按差异筛选，且输入是
随机 ID，不能据此推断任务准确率。后续需定位首次产生数值差异的运算。

## 融合图增量执行逐节点回放

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#融合图增量执行逐节点回放)与
[完整结果](../replays/evidence/graph-checkpoint/qwen3-append-nodes.json)。
针对上一节 7 个首次分歧点，使用相同 BF16 权重和计划，分别抓取两次。
两个临时测试 worker 的激活文件逐字节相同。每条轨迹包含 367 个实际执行节点，
融合内部未物化的 140 个逻辑节点不单独计数。末端词表投影仅比较分歧位置一行。

AxonMill 以 Torch 导出图全前缀重算，偏好 cuBLASLt，禁止低精度归约和 split-K。
用实际输入隔离每个节点，仅 RMSNorm 和因果分组查询注意力出现局部差异。
再从原始输入独立运行三种数学等价的形状对照，不代入原生中间结果。

| Torch 参考图的改动 | 所有可比激活逐元素相同的样本数 |
|---|---:|
| 无 | 1/7 |
| 普通 RMSNorm 每 8 行一组 | 3/7 |
| 因果注意力补零至下一档二次幂，屏蔽新增未来位置并裁回 | 2/7 |
| 同时应用两项 | 7/7 |

该对照只解释指定 Torch 计算形状下的数值变化，无法推出 vLLM 内部使用相同归约。
例如样本 27 的未改动 Torch 导出图与 MuxRT 已逐元素相同，仍与 vLLM 选出不同 ID。
没有修改推理算术、采样规则或发布标准，原跨引擎分歧仍为 7/24。

## BF16 有标签选择题对照

[复现](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#bf16-有标签选择题对照) ·
[冻结标签](../replays/evidence/agent-mix/channel/labels.json.gz) ·
[逐题 ID 和配置](../replays/evidence/graph-checkpoint/qwen3-quality.json) ·
[分学科结果与差异题号](../replays/evidence/graph-checkpoint/qwen3-quality-summary.json)

RTX 5060 Ti，Qwen3-0.6B，BF16，单流，无量化、剪枝或投机。
使用此前冻结的 MMLU-Pro 六学科子集，每科 64 题，预填答案引导语，首 ID 判分。
最长输入 627 个 token，5 题超过 512 行，全部保留。两种顺序下各自答案稳定。

| 执行配置 | 正确 | 准确率 | 无效答案 |
|---|---:|---:|---:|
| MuxRT Torch 导入，无融合 | 86/384 | 22.40% | 0 |
| MuxRT ONNX 导入，门控投影及 RMSNorm 旋转融合 | 86/384 | 22.40% | 0 |
| vLLM 0.35.0 | 87/384 | 22.66% | 0 |

两条 MuxRT 路径 384 个 ID 完全一致。相对 vLLM，361 个 ID 一致，
2 题由对变错，1 题由错变对，20 题选择不同且均错误。
总分少 1 题，严格的准确率不下降检查失败。样本为固定子集，
不代表完整 MMLU-Pro 或长序列生成能力，不能据此认定差异有统计显著性。

## 分组预填充注意力

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#分组预填充注意力)。
RTX 5060 Ti，Qwen3-0.6B BF16，容量 528。在相同清单、权重和宿主上比较
126cc777 与固定头宽及末块优化后的 CUDA worker。
[CUPTI 原版](../replays/evidence/graph-checkpoint/qwen3-grouped-base.json)与
[候选](../replays/evidence/graph-checkpoint/qwen3-grouped-fixed.json)显示，
512 个输入的 28 次预填充注意力合计从 4433.52 微秒降至 3787.22 微秒，
每步解码注意力为 433.67 / 433.34 微秒。曾尝试使用矩阵加载指令读取
解码共享内存，耗时升至约 463 微秒，已撤回。

[129 行原版](../replays/evidence/graph-checkpoint/qwen3-grouped-base129.json)和
[候选](../replays/evidence/graph-checkpoint/qwen3-grouped-fixed129.json)均含 128 行
分组及 1 行尾部。分组耗时 489.37 / 380.75 微秒，尾部 109.83 / 109.23 微秒。
直接 CUDA 测试覆盖 64 和 128 通道的有限值与未来位置 NaN、正负无穷大，
分组与单行结果在未受污染的位置逐字节一致。两种导入来源通过增量与重放测试。

| 输入 token | 配对首 ID 毫秒，原版 / 候选 | 外部首 ID 毫秒，候选 / vLLM | 外部解码 ID/s，候选 / vLLM |
|---:|---:|---:|---:|
| 16 | 4.722 / 4.709 | 4.658 / 7.776 | 242.40 / 288.02 |
| 128 | 8.356 / 8.246 | 8.137 / 8.259 | 238.72 / 287.17 |
| 512 | 20.681 / 19.836 | 19.855 / 17.535 | 222.89 / 276.01 |

[SDK 每档 24 对](../replays/evidence/graph-checkpoint/qwen3-grouped-sdk.json)
与[独立外部比较](../replays/evidence/graph-checkpoint/qwen3-grouped-abba.json)使用不同输入。
外部比较仍有 7/24 条序列不同，三档解码未达标。128 档首 ID 领先幅度小，
不据此判定稳定领先。[384 道题复测](../replays/evidence/graph-checkpoint/qwen3-grouped-quality.json)
与上一轮三组答案逐题相同。MuxRT 86 题，vLLM 87 题，严格准确率检查仍失败。

## 单流 BF16 投影的八输出布局

[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#单流-bf16-投影的八输出布局)。
RTX 5060 Ti，Qwen3-0.6B BF16，单请求，容量 528，基线 4dab2332。
[原版 512 行](../replays/evidence/graph-checkpoint/qwen3-grouped-fixed.json)与
[候选 512 行](../replays/evidence/graph-checkpoint/qwen3-panel8-fixed512.json)
使用相同权重、宿主、逻辑图和生成参数。输出宽度 1024 时，输入宽度
1024、2048、3072 的每次解码投影分别从 8.49、16.05、24.24 微秒降至
6.92、12.64、19.11 微秒。面板在加载时重新排列，磁盘格式与会话内存不变。

首版短提示直接复用长提示分块，16 行首 ID 耗时升至 8.31 毫秒，未采用。
最终的短提示路径复用同一份权重，按 16 个输出、8 行提示执行。
[128 行基线](../replays/evidence/graph-checkpoint/qwen3-panel8-base128.json)
与[候选](../replays/evidence/graph-checkpoint/qwen3-panel8-fixed128.json)
确认了实际执行的内核和生成 ID。直接 CUDA 测试覆盖两种权重打包方法，
5 个输入宽度与 20 个行数，两个候选均与原始行主序逐字节一致，输出边界未越写。

| 输入 token | 配对首 ID 毫秒，原版 / 候选 | 配对后续 16 ID 毫秒，原版 / 候选 | 外部首 ID 毫秒，候选 / vLLM | 外部解码 ID/s，候选 / vLLM |
|---:|---:|---:|---:|---:|
| 16 | 4.635 / 4.682 | 65.994 / 60.824 | 4.679 / 7.024 | 262.83 / 287.10 |
| 128 | 8.116 / 8.103 | 66.677 / 61.528 | 8.085 / 7.351 | 259.16 / 286.08 |
| 512 | 19.811 / 19.041 | 71.615 / 66.268 | 19.163 / 16.587 | 241.22 / 275.75 |

[每档 24 对 SDK 测试](../replays/evidence/graph-checkpoint/qwen3-panel8-paired.json)
中，16 行首 ID 慢约 1.02%，后续 16 个 ID 三档耗时下降 7.47% 到 7.83%。
[跨引擎测试](../replays/evidence/graph-checkpoint/qwen3-panel8-vllm.json)
每次生成 16 个 ID，解码速度按后 15 个计算。仍有 7/24 条序列不同，
三档解码均低于 vLLM。[选择题](../replays/evidence/graph-checkpoint/qwen3-panel8-quality.json)
三组答案分别与上一轮逐题一致，MuxRT 86/384，vLLM 87/384。
[校准和重启](../replays/evidence/graph-checkpoint/qwen3-panel8-calibration.json)
恢复 10 组记录。额外的门控切换未达到 5% 收益，未发布缓存。
上述性能数据来自默认调度。多设备收益和其他模型的端到端收益尚未验证。

### BF16 残差融合候选

[双向 SDK 对照与 CUPTI 摘要](../replays/evidence/graph-checkpoint/residual-rms.json)
使用 RTX 5060 Ti、同一个 worker、同一逻辑图和权重，单会话贪心生成，
仅切换 `residual_rms`。SmolLM2-135M-Instruct 的提示块为 128 行，
Qwen3-0.6B 为 64 行。每档提示 16、128、512 个 ID，从 1024 开始，
分别以两个包的正反顺序各测 24 对。计时前对比 17 个位置的全词表摘要，
另核对每档 17 个生成 ID 和前八项分数摘要。均一致。会话预留分别保持
25 和 78 MiB。复现入口见[图导入说明](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#残差加法与-rmsnorm-的双输出融合)。

在 144 个提示 ID、12 个解码步的独立 ONNX 追踪中，activity 数组按对照、
候选排序。每步少发出 59 和 55 次 CUDA 调用。按每步统计 compute、
rms_rows 与 residual_rms 耗时之和，SmolLM2 从 186.62 降至 160.48 微秒，
Qwen3 从 179.45 增至 198.26 微秒。追踪时间仅用于归因。

按后续 16 个 ID 的中位耗时比，SmolLM2 ONNX 解码提升约 0.5% 到 2.4%。
Torch 图和 Qwen3 ONNX 解码未在每档双向复现收益。三组首 ID 均未在每档
双向取得多数配对胜出且中位耗时下降。保持默认关闭。这组同引擎实验
不能证明相对外部引擎的速度优势或任务准确率。

### 路由打包与离线测量的计划一致性

[同一 worker 的两份计划和 GPU 记录](../replays/evidence/graph-checkpoint/plan-activity.json)
来自 RTX 5060 Ti 的 SmolLM2-135M-Instruct BF16 ONNX 图。对照和候选的提示块
分别为 128、64 行。双向 SDK 面板覆盖 16、128、512 个提示 ID，每档每序
24 对。两阶段均未达到所有长度和顺序重复胜出的条件，不改变默认计划。

另对两包各采集四次 144 个提示 ID 和 12 个解码步的活动记录。预填充分别调用
978 和 1493 次 GPU 内核。AxonMill 将两份记录按物理计划摘要绑定到 SDK 对照。
颠倒记录时因计划不符拒绝，替换为同图旧 worker 记录时因 worker 不符拒绝。
用 SmolLM2 的 Torch 和 ONNX 图及 Qwen3-0.6B ONNX 图分别核对新旧 worker，
六份记录的物理计划、权重和 worker 摘要均与 MuxRT 独立读取结果一致。

路由打包和回放复用已校验的清单，移除从部署目录重复读取和单独剥离批配置的分支。
为验证路由，测试中将 16 和 128 行分给候选，其余分给对照。共享包通过原生检查，
16、128、144 行各生成 13 个 ID，两个独立包和共享包的输出逐项一致。
复现测试见 `python3 -m unittest builders.graph.test_batch replays.benchmarks.test_graph_layouts`。

### 扩散空间算子与归约迁移

[回归摘要](../replays/evidence/denoise-plan/spatial-regression.json)以 f5eafa92 为对照。
DDPM 和 SD1.5 删除各自的分组归一化、最近邻上采样计算循环。
[公共空间算子](../extensions/cuda-common/spatial.cuh)保留 CHW 的跨请求输入、
双源通道视图、时间偏置和 HWC 的多图偏移。插件提供张量和启动参数，
临时内存仍由原执行器管理。分组归一化、LayerNorm 和 softmax 共用
[256 线程归约](../extensions/cuda-common/reduce.cuh)。

- DDPM CIFAR-10 的 Torch Export 和标准 ONNX 生成相同的 185 节点描述。
  AxonMill ff1647b 一次遍历确认 12 个通道视图和 3 个上采样视图，
  计划与迁移前逐字节一致。原图和视图计划通过五个请求、合计 23 步的
  FP32 潜变量对照。服务和 SDK 逐位置输出一致，最终图像与旧版一致。
- SD1.5 在 RTX 5060 Ti 上分别使用 sm_120 和 compute_80 PTX 两种构建。
  每种构建的两个提示、各 20 个 FP16 状态和 512 × 512 RGB 均与同配置旧版
  逐字节一致。拆开方差累加表达式的试验改变了舍入，已保留双遍表达式。
  两种编译方式之间的结果不同。[复现说明](../extensions/sd15-cuda/README.md#exact-latent-regression-across-cuda-implementations)
- Whisper-tiny 复用 LayerNorm 和 softmax。对 16 kHz 单声道录音及其前两秒，
  通过服务分别运行新旧 worker，输出 ID 相同，均未截断。

本次迁移覆盖算子复用和数值回归。SD1.5 仍使用自己的网络连线，
跨引擎吞吐与任务质量另行验收。

### SD15 分块执行计划

[新旧 worker 对照](../replays/evidence/sd15/block-graph.json)以 a5537551 为基线。
UNet 和 VAE 在加载时绑定前向依赖与让出边界。会话不再维护跳连栈、空间尺寸
和手写层号分支。平台的 [BlockGraph](../src/platform/native/include/muxrt/block_graph.hpp)
按最后一次读取释放张量句柄，与原生阶段执行器复用槽位分配逻辑。
插件仍负责块内算子、CUDA 同步和最后一步 DDIM 提交。

- CPU 和 CUDA 的 `python3 -m tests.plugins.native_execution_plan` 均通过。
  CUDA 使用 `MUXRT_TEST_PLAN_CUDA=1`。CPU 另测重复输入、跨块生存期、
  两个请求交错、提前读取、错误游标和取消释放。
- RTX 5060 Ti 上使用发布用 compute_80 PTX，两组提示各 20 步，
  所有 FP16 中间状态及最终 RGB 与对照逐字节相同。
- [服务对照](../extensions/sd15-cuda/README.md#block-scheduling-and-lifetimes)
  固定两步与种子 193，整步与单块分别返回 4 和 57 次。8 毫秒时间片
  本次各返回 31 次。按工作量展开后的阶段序列一致，六次图像摘要相同。
  GPU 常驻额度均为 2964 MiB。替换任一网络的上采样块类型后，检查阶段拒绝。

该结果覆盖固定拓扑和会话让出语义。SD1.5 的 Torch Export、ONNX 图导入和
与 SGLang Diffusion 的对照仍未完成。

### SD15 VAE 双入口导入

[回放数据](../replays/evidence/sd15/vae-graph.json)以 MuxRT 6c22363d 为对照，
使用 AxonMill c4fea85 的 FP16 捕获。此前的整条流水线导入缺口已覆盖 VAE 解码部分。

- [导入回放](../extensions/sd15-cuda/README.md#vae-graph-import)从空模板生成
  21 个块。安装布局下两次 `muxrt import` 生成的描述与插件默认文件逐字节一致。
  禁用 PATH 查找 Python 后，省略外部图仍可导入。错误连线、偏置与输出尺寸被拒绝。
- 同一探针交换两个同形状残差块后，去噪快照相同而 RGB 改变。原生检查还拒绝
  非法通道数、第二次注意力、重复块名和缺失 RGB 输出。
- compute_80 PTX 对照覆盖两条提示各 20 步。全部 FP16 潜变量与最终 RGB 逐字节一致。
  两步服务回放在整步、单块、时间片三种调度下均得到同一 RGB，常驻额度均为 2964 MiB。
- 独立的 Diffusers 对照只检查了一个输入上的注意力适配误差。它与新版和旧版
  MuxRT 的逐字节对照分开统计。尚未验证完整模型的图像质量和 SGLang Diffusion 性能。

### 空间图权重分块核对

[原始记录](../replays/evidence/graph-checkpoint/spatial-import.json)对照 MuxRT
6f642fec 和当前导入器，按安装布局暂存两个版本的入口，使用 AxonMill 480511d
产物、Torch 2.14、ONNX 1.24、safetensors 0.8.0。Linux 子进程峰值 RSS
如下，单位为 MiB，取三次中位数。[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#空间图权重分块核对)。

| 输入 | 旧版 | 分块读取 | 降幅 |
|---|---:|---:|---:|
| DDPM FP32 外部 ONNX | 305.1 | 73.5 | 75.9% |
| DDPM FP32 Torch Export | 949.1 | 812.6 | 14.4% |
| SD1.5 VAE FP16 外部 ONNX | 351.7 | 72.2 | 79.5% |
| SD1.5 VAE FP16 Torch Export | 854.3 | 760.3 | 11.0% |

24 次导入的描述均与各自内置描述逐字节相同。DDPM 的 185 节点 CUDA 回放、
VAE 双格式匹配与错误图拒绝通过。分块测试覆盖尾块符号位变化、NaN 载荷、
截短输入、别名和模拟旧版 safetensors 调用签名。旧版真实环境的峰值未测。
该表只衡量离线主存，未测在线延迟、吞吐或显存。

### 安装版路由与多轮回退

[回放目录](../replays/evidence/graph-checkpoint/installed-routes)使用 RTX 5060 Ti，
同一批宽内固定 BF16 权重、图、宿主和 worker，比较两份物理计划。用 AxonMill
73fb7e5 筛选。单会话与四会话使用各自的两份对照包。按安装布局采集报告，
再用实际构建并解压的图构建器复核选包。非正式发布版本。

- 单会话两组提示从词元 0、257 开始，长度 4、5、8、10、12、16。
  每个长度各 24 对首词与后续 16 词计时，没有长度能重复改善两阶段。
  [初筛结果](../replays/evidence/graph-checkpoint/installed-routes/control.json)选择基础图。
- 四会话相同提示范围，长度 4、5、8、12、16 入围。每条请求生成 17 个词元。
  下表按三组请求的顺序记录基础耗时中位数除以路由耗时中位数及十对中的胜场。
  三组分别有 16、16、20 条请求。全量输出摘要均与逐条执行的基础图一致。

| 策略 | 第一组 | 第二组 | 第三组 | 验证时命中候选的请求数 |
|---|---|---|---|---|
| 逐请求 | 0.644×，0 胜 | 0.909×，0 胜 | 0.912×，0 胜 | 5、14、5 |
| 整批一致，首次 | 1.008×，9 胜 | 1.023×，10 胜 | 1.007×，6 胜 | 0、12、4 |
| 整批一致，复测 | 1.010×，5 胜 | 1.034×，8 胜 | 1.016×，8 胜 | 0、12、4 |

整批路由的第一组验证全部回退，不能据此推断候选图带来收益。复测该组胜场
未过半。[联合决定](../replays/evidence/graph-checkpoint/installed-routes/final.json)
保留基础计划。每轮都要求至少两种分布在验证时命中候选，且所有分布中位数
更快、胜场过半。该测试不涉及 vLLM 或 SGLang。

复现使用[安装版入口](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#安装版计划路由和选择)。
解压 panel 和 batch 报告，单会话使用 panel 文件及 4 MiB 会话预算。
四会话使用 batch 文件及 16 MiB。逐请求用 btrials.json，整批用 utrials.json
和 holdout.json。复测命令在 AxonMill 仓库下执行，路径指向解压后的证据目录。

```sh
python3 -S -m axonmill.compilers.select_decoder "$E/batch0.json" "$E/batch257.json" \
  --route-lengths --shared-worker --unanimous --max-session-mib 16 \
  --qualify "$E/utrials.json" --qualify "$E/holdout.json"
```

图构建器压缩包通过 smoke-graph-builder.sh。15 MiB 预算无法创建需要 16 MiB
的路由目录。只提供未选中的包时选择失败。旧宿主的报告不可用于新版部署。

### 跨计划合批

RTX 5060 Ti，sm_120，BF16，四会话。两图每阶段分别有 484 和 394 个物理
节点。CPU 和 CUDA 的 `python3 -m tests.plugins.native_tensor_batch` 均通过，
CUDA 另设 `MUXRT_TEST_PLAN_CUDA=1`。测试覆盖不同物理序号、不同绑定、
不同阶段后再次汇合、重复游标、外部游标、状态提交、故障隔离和串行对照。

**固定路由的 worker 对照**以 59285e7d 为基线，只有 worker 不同，固定长度
5、10 走候选图，每组 8 个请求，各生成 17 词。两轮每组各预热两对后交替测
10 对。[首轮](../replays/evidence/graph-checkpoint/peer-batch/first.json)和
[复测](../replays/evidence/graph-checkpoint/peer-batch/peer.json)的词元摘要一致。
复测另核对短序列全词表输出及非法词元对其他请求的影响。
下表为整组耗时中位数，单位毫秒。请求比例按基础图与候选图计。

| 比例 | 首轮旧版 → 新版 | 复测旧版 → 新版 | 复测胜场 |
|---|---:|---:|---:|
| 2∶2 | 153.30 → 96.17 | 150.35 → 98.03 | 10/10 |
| 1∶3 | 151.58 → 96.02 | 145.82 → 97.65 | 10/10 |
| 全基础 | 86.21 → 86.79 | 81.95 → 83.63 | 5/10 |

两组混合负载各在解码验证中观察到 4832 次跨计划投影发射。全基础组未观察到
加速，复测中位数增加约 2%。[复现命令](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#两份物理计划之间的合批)。

**重新筛选后的部署对照**使用新 worker 和 AxonMill 9ad7288。
[两组提示](../replays/evidence/graph-checkpoint/peer-batch/)从词元 0、257
开始，候选长度为 4、12、16，会话总预算 16 MiB。按[三组混合请求](../replays/evidence/graph-checkpoint/peer-batch/trials.json)
核对逐条生成摘要，分别观察到 7401、7551、5134 次联合投影发射。
基础单计划耗时除以路由耗时分别为 0.939、0.900、0.902，每组 0/10 胜。
[部署决定](../replays/evidence/graph-checkpoint/peer-batch/decision.json)
保留单计划。上述结果没有比较外部推理引擎。

### 跨计划注意力合批

[复现步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#可选的跨计划注意力合批)使用 RTX 5060 Ti、
sm_120、BF16、四会话和相同 worker。以 AxonMill 9630233 重筛，提示起始 ID
为 0、257，长度 4 和 8 进入候选。旧 worker 拒绝新规则，当前版本拒绝未知及空规则。
默认仍按计划分开发射注意力。

[CUDA 独立测试](../replays/benchmarks/graph_cuda/attention.cu)在头宽 64、128 上分别
测试单查询和八查询。四份不同的非连续 KV 页目录使用不同起点和行数，
合批网格与独立网格的输出逐字节相同。另测未来非有限值隔离、尾部线程数边界
以及暂存路径，两个头宽各覆盖 15、22 个可暂存长度。

[同一二进制开关对照](../replays/evidence/graph-checkpoint/peer-attention/peer-final.json)
和[复测](../replays/evidence/graph-checkpoint/peer-attention/peer-final-repeat.json)
均核对诊断词表、非法请求隔离和生成词元摘要。每组四个长度重复两次，每请求
生成 17 词元，预热两对、交替计时十对。表内为整组耗时中位数，单位毫秒。

| 请求长度 | 首轮关闭 → 开启 | 复测关闭 → 开启 | 复测胜场 |
|---|---:|---:|---:|
| 4、1、8、2 | 96.23 → 93.91 | 93.41 → 90.57 | 7/10 |
| 4、8、4、1 | 96.78 → 88.66 | 94.94 → 92.26 | 8/10 |
| 8、9、4、16 | 100.80 → 96.62 | 98.00 → 95.86 | 7/10 |
| 1、2、3、5 | 87.09 → 85.95 | 85.92 → 82.28 | 7/10 |

前三组各观察到 1020 次跨计划尾部发射，第三组还有 60 次整块发射。
第四组没有候选请求也出现类似耗时变化，不能把所有差值归因于注意力合批。

[部署对照](../replays/evidence/graph-checkpoint/peer-attention/trials.json)比较
单一基础图和开启跨计划注意力的路由。三组基础耗时除以路由耗时为
0.984、0.917、0.960，胜场 4、0、2。生成词元摘要与串行对照一致。
[选择结果](../replays/evidence/graph-checkpoint/peer-attention/decision.json)保留基础图。
本次没有验证外部引擎性能或其他 GPU。

### 自回归 BF16 双基线首处分歧回放

使用 AxonMill 45f6fda 对[部署默认值实测](../replays/evidence/graph-checkpoint/deployed-stream/README.md)做[三方同前缀回放](../replays/evidence/graph-checkpoint/decoder-drift/README.md)。ONNX 和 PT2 答案一致，均为 86/384，vLLM、SGLang 各为 87/384。相对两者分别丢 2 题、1 题，丢分题没有重叠。24 条生成轨迹中 1 条在首 token 分歧，6 条在解码阶段首次分歧。后 6 条在 Transformers 对照内分别使用缓存及完整重算，各精度下首选 token 一致。尚未验证 MuxRT 同一前缀的缓存与重算等价性。此次未改运行时，原准确率和时延门槛仍未通过。

### 自回归原生 KV 路径与完整前缀重算

[实测与复现](../replays/evidence/graph-checkpoint/native-prefix/README.md)覆盖 ONNX 和 Torch 导入。Qwen3-0.6B 的 24 条历史轨迹全部复现，每个入口的 24 个首 token、360 个解码位置上，前八候选 ID、排序及 BF16 分数与新请求重算一致。短输入另测 256 个位置，限制首块止于原提示末尾，结果一致。主程序及执行器重新构建，哈希与原测速版本不同。此次没有复测性能。

常规发布检查新增逐步重算。Qwen3-0.6B、SmolLM2-135M-Instruct 各用 15 个输入生成 18 个 token，两个入口共 68 次解码重算通过 AxonMill 独立复核。仅验证单活动序列可见输出，尚未覆盖抢占和并发状态隔离。原双基线准确率、时延结论不变。

### 自回归会话容量与批宽独立验收

MuxRT 2f077edc 与 AxonMill 2be580a 在 RTX 5060 Ti 上完成[双入口服务验证](../replays/evidence/graph-checkpoint/session-capacity/README.md)。单图增量贪心部署设 4 个驻留会话、每步批宽 2。SmolLM2-135M-Instruct 和 Qwen3-0.6B 的 ONNX、Torch 导入均通过满载等待、取消、补位、并发续写。每组 4 个完整输出与隔离执行一致，结束后服务无会话占用。每组 68 个解码位置中 64 个进入双请求批次。SmolLM2 会话预算 39 MiB 拒绝发布，40 MiB 通过。此处为工作区预留，不代表整卡峰值。未覆盖显存压力抢占，未重测 vLLM 和 SGLang。

### 固定会话容量的批宽测量与选包

[原始记录与复现](../replays/evidence/graph-checkpoint/fixed-widths/README.md)使用 RTX 5060 Ti、SmolLM2-135M-Instruct BF16 和默认交互式调度。固定 4 个会话与 24 MiB 会话预算，比较批宽 1、2、4。每组 8 个混合长度请求，轮换顺序实测 10 次。ONNX 和 Torch 选择批宽 4，两组负载中较低的整批中位加速比分别为 2.603 和 2.731，参照为相同会话容量的 MuxRT 批宽 1。额外要求预填充及解码所有线性层达到指定批宽时，两个入口均选择 2。两种部署均通过满载取消、补位、续写和回收检查。更换调度器或把预算降到 23 MiB 时拒绝选包。此测量不替代双基线验收。

### 自回归首 token 结果回传

[CUDA 实测及复现](../replays/evidence/graph-checkpoint/generation-io/README.md)以 e203cebe 对照 74b71831，使用相同 BF16 制品和单卡。末行投影下，512 token 提示只取首个结果时，同步设备到主机传输从 2048 加 4 字节降到一次 4 字节。保留完整投影时仍检查所有行。两轮交替顺序回放的 ONNX、Torch 输出均与原 24 条轨迹一致。两轮同时覆盖的三个长度未呈现一致的首 token 和解码加速，不能据此认定达到双基线。显存峰值采样均为 1634 MiB。

## 自回归硬件校准

[双入口实测记录](../replays/evidence/graph-checkpoint/dispatch-plan/)覆盖 BF16 单会话。AxonMill 负责筛选硬件候选并比较整图，MuxRT 负责加载时校验并执行计划。局部提速无法抵消首 token 回退，不能据此放宽外部双基线和准确率要求。

## 自回归原生文本流式交付

2026-12-21 在 RTX 5060 Ti 上验证 [generate --stream](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/graph-runtime.md#generate-text-without-python)。
使用 BF16、容量 640、预填充块 512 和 16 步执行设置。SmolLM2-135M-Instruct 与 Qwen3-0.6B 分别检查单 token、英文、中文、跨预填充块提示和 64 token 计数，共 10 组。仅将包内 bin 加入 PATH，逐字节比较流式和一次性标准输出，全部一致。64 token 计数请求在进程结束前已读到首字节。
AxonMill 137abfc 在交付前比较两种输出，失败时不发布。该检查覆盖原生文本交付，外部引擎性能和质量仍按独立基线验收。

## 分阶段权重布局

[双入口 CUDA 回放](../replays/evidence/graph-checkpoint/phase-layouts/)以 AxonMill 6a15768 和 MuxRT 237034dd 比较独立预填充布局与原生计划。两组 512 token 首次返回延迟分别降低约 16% 和 8%，解码接近原生计划。显存峰值增加 76 和 364 MiB，冻结题集仍有基线答对而当前方案答错的题。保留显式选项，默认计划及发布标准不变。

## 原始前向图与独立输出权重

[原始前向捕获实测](../replays/evidence/graph-checkpoint/forward-capture/)使用 AxonMill a57d46c，
直接从 ATen 图生成双入口制品。冻结同一 MuxRT 工作进程后，额外分支拓扑的 32 个生成 ID
均与原始前向一致。两个检查点各 384 题，双入口与原 MuxRT 答案完全相同。
原始 BF16 对照也未答对相对历史基线丢失的 4 题。保留逐题验收和性能门槛。

## 同一自回归部署的 SDK 与共享服务

[独立分支拓扑复验](../replays/evidence/graph-checkpoint/forward-capture/#one-deployment-through-the-rust-sdk-and-shared-service)
采用 AxonMill 6856004、MuxRT bc68ffb4。两种导入的 SDK 续写与服务独立请求均匹配原始前向的 72 个 ID。
3 个并存会话取消 1 个并复用空位后，剩余会话与替补并发续写均匹配各自对照，最终会话占用归零。
固定部署可同时指定直连轮数、会话容量及合批宽度。此项验证功能和隔离，双引擎发布验收仍独立执行。

## 自回归 SDPA 前向导出

[SDPA 双入口复验](../replays/evidence/graph-checkpoint/sdpa-capture/)覆盖两个 BF16 检查点。
AxonMill 负责识别因果注意力并导出，MuxRT 复用现有执行路径。两种格式的 768 个答案逐项相同，
也与先前 eager 导出一致。原始 CUDA SDPA 对照与原生执行仍有差异。
本次未重测性能，保留[上次双引擎验收未通过的结论](../replays/evidence/graph-checkpoint/forward-suite/)。

## 自回归预填充分块与共享权重验证

2026-12-22，AxonMill 81dd1a1 与 MuxRT a5d33621 在 RTX 5060 Ti 上对两个检查点各实测
8 个计划。[两种导入的原始计时及策略复验](../replays/evidence/graph-checkpoint/blocked-prefill/)
均选择原有 512 行组合方案。256 行方案分别节省 2 和 4 MiB 会话预留，首 token 延迟未通过，
没有替换原方案。候选增加会延长离线选型。此项未重测 vLLM、SGLang 和任务准确率。

使用同一批候选单独复验 MuxRT d19a30cb 的构建器。每轮检查中同一份权重从读取 22 次降到 1 次，
两个检查点的全部制品标识与归档相同。计时前后仍分别读取并验证权重。

## 流式续写输入的生命周期

2026-12-22，MuxRT 2cf0f01d 在增量图接受续传后仅保存本段提示 ID 和绝对位置。
单独用 C++ 请求处理函数检查 32,768 个提示 ID，分 1,024 段输入后增量请求对象只含
最后 32 个 ID。另一组从完整提示开始，连续 128 次单 token 续写后保留 0 个提示 ID。
完整回放两组均保留 32,768 个提示 ID。该检查不代表 GPU 长上下文推理或进程整体内存用量。

[两个实际检查点的 CUDA 对照](../replays/evidence/graph-checkpoint/prompt-segments/)
覆盖 Torch Export 和 ONNX。两组各 32 个生成 ID 在分段提示、逐 token 续写和完整请求间一致。
解码耗时随执行顺序波动，未确认稳定加速。外部基线结论不变。

## 逻辑图与部署目录分离（2026-12-22）

按[逻辑图交换步骤](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/graph-runtime.md#exchange-a-logical-graph-before-choosing-a-device)验证容量 640 的 SmolLM2-135M-Instruct 与 Qwen3-0.6B。导入和计划生成时隐藏 GPU，部署时使用 7f0805ce 预览宿主、原执行器及更新的构建脚本。每个模型的 ONNX 与 PT2 产出相同计划和部署清单，未触发全量重算。以 graph_baseline.panel(checkpoint, 42) 前三条输入执行原生 stream，长度 16、128、512 各生成 16 个 token，双入口逐个 ID 一致。未复测外部引擎。该入口面向数据交换，原有文本包与实测选优流程继续保留。

## 独立目标能力报告（2026-12-22）

MuxRT 6e64267f 与 AxonMill 5509744。使用本机 RTX 5060 Ti、7f0805ce 运行包和执行器，更新构建脚本与优化器后验证。SmolLM2-135M-Instruct ONNX 的固定计划、Qwen3-0.6B Torch Export 的实测计划均从目标报告和逻辑图完成原生文本部署，冷启动与流式生成检查通过。后者使用单图、160 MiB 会话预算和预览 strategy.json，两轮测量选择 combined_graph_reserved_bounded_prefill。不是双引擎发布复测。AxonMill 108 项相关测试通过，MuxRT 26 项通过、2 项跳过。复用本地预览宿主重打构建包后通过 --decoder-only 解包检查，未运行远程发布工作流。
