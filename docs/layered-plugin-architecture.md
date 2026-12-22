# MuxRT 分层插件化重构设计

状态：阶段 1 至 5 已完成，5b 部分完成，阶段 6、7 未开始。三层目录与边界测试已生效，现行结构以 [仓库布局](repository-layout.md) 为准；本文保留设计理由与阶段记录。参考 Apache Maka `6f6a7f2` 的 `src/platform/plugin-core`（契约、组合计划、激活）。

## 一、目标

把 MuxRT 收成三层，层与层之间只通过声明式契约连接：

| 层 | 内容 | 语言 |
| --- | --- | --- |
| 平台层 Platform | 契约内核、整机调度、内存账本、实例执行、接入（SDK / 服务） | Rust |
| 装配层 Products | 默认部署组合、CLI、示例 | 配置 |

验收标准：新增一种模型类型或一种插件，只增加插件包和组合配置，不修改平台层代码。

## 二、现状的结构问题（已核实）

2. 插件机制有 5 套互不统一：`task_runner` / `speculative_decoding`（`RUNNER_ADAPTER_ROLES` 写死）、`stage_entrypoints` + `stage_composition`、`plugin_warmups`、`result_encoder`、设备插件。每加一种都要在 `configure_plugins` 加分支。
3. 契约太弱。`StageContract` 只有 `name / version / attributes`，兼容判断是字符串逐项相等；一个 slot 只能绑一个 provider；没有接口形状。
4. 没有 `Activation` 类型。`epoch` 只出现在显存池 `AllocationGeneration`，旧回执不误释放新实例靠租约与通道隔离，不是类型保证。
5. 目录有迁移遗留：根目录 `plugins` 符号链接与 `src/compat/plugin-paths` 的 7 个符号链接（阶段 4 已删除；其中 `drafts/devices/memory/operators` 无任何引用，`http` 只与标准库同名，`runtime/plugins` 与 `src` 重复）。

## 三、目标设计

### 3.1 三个对象，类型上分开

| 对象 | 含义 | 持久化 |
| --- | --- | --- |
| `Input` | 用户期望的组合：用哪个逻辑模型、放哪个设备、各插件如何绑定 | 是 |
| `Plan` | 解析后的绑定：版本、阶段到提供者、预算、profiling 身份 | 派生，不持久化为覆盖 |
| `Activation` | 一次实际启动，带不透明 `epoch`，持有 worker 通道与资源租约 | 否 |

所有回执、租约、会话进度都携带 `epoch`；旧 `epoch` 的回执在类型层被拒绝。

### 3.2 契约

在现有 `StageContract { name, version, attributes }` 基础上扩展，不推倒：

- `Export { contract, availability: Required | Optional }`
- `Import { contract, cardinality: One | Optional | Many{min,max} }`
- `attributes` 保留（`dtype`、`kv`、`semantics` 对 KV 布局和精度约束很直接）。
- 第二阶段再加接口形状（方法与输入输出 Schema）和子类型兼容；首版保持 `attributes` 相等判断。

### 3.3 收敛后的插件机制

| 现有机制 | 收敛为 |
| --- | --- |
| `task_runner` | 模型包的 Export：`task.runner@1` |
| `speculative_decoding` | 模型包 Import `decode.verify`，解码插件 Export 对应契约 |
| `stage_entrypoints` + `stage_composition` | 同一套 Import / Export |
| `plugin_warmups` | provider 的 `warmup` 字段（已存在于 `Provider`），不再单独注册表 |
| `result_encoder` | Export：`result.encoder@1` |
| 设备插件 | Export：`device.provider@1`，由平台探测后绑定 |

旧字段保留一个只读的翻译层（旧声明 → 新 `Input`），保证已有模型包和 49 个实验目录不用改。

### 3.4 加载期与运行期分离

- 加载期：解析、校验、绑定、预算、原子发布（先在 `Loading` 校验全部 import / export，通过才进入 `Active`，失败整批退回）。可以严格、较慢。
- 运行期：worker 内直接调用已绑定的实现，不经过 Host，不逐调用写日志。逐 token、逐算子路径不增加 IPC 或插件查找。
- 退役按依赖传递闭包：某 provider 被替换或失败，依赖它的激活一并进入 `Retiring`，调用、资源、子实例确认后才移除。

### 3.5 目标目录

> Historical example retired. See revision 795d1c3a for the original procedure.

**两条边界，两种机制，互不替代：**

| 边界 | 机制 | 原因 |
| --- | --- | --- |
| 平台 ↔ worker | 进程边界，保持现有 ABI 1 帧协议 | 崩溃隔离、显存独占额度、独立崩溃域是现有承诺，不能放弃 |

不让 Rust 平台进程直接 `dlopen` 插件：插件崩溃会拖垮调度器，GPU 上下文也会混进同一进程。


**原型实测（`~/Desktop/infra/ref/tvm-proto`，tvm-ffi 0.1.16 / 源码 `05e3a7c`，本机 RTX 5060 Ti 同机，仅 CPU 张量）：**

| 调用方 → 被调方 | 结果 | 每次调用 |
| --- | --- | ---: |
| Rust → C++ | 输出正确 | 0.012 µs |
| 插件抛异常 | 异常带类型和消息传到调用方，宿主存活 | — |
| 插件段错误 | **宿主进程被杀，退出码 139** | — |


**结论与约束：**
2. 段错误会杀死宿主。这证实了不能在平台进程里加载插件；同进程互通只发生在 worker 内，worker 崩溃由平台按现有机制恢复。
3. 异常能安全跨语言，插件应用异常报告可恢复错误，不要靠崩溃。
4. Rust 绑定要求 Rust 1.95、edition 2024，而 MuxRT 现用 1.88.0。**插件**可以用独立工具链构建成 `.so`（原型即如此，用 1.95.0 并存安装），**平台工作区不升级**。

## 四、不做什么

- 不改 `dispatch`（调度器）和 worker 热路径。
- 不引入逐调用的 Host 准入、两阶段日志、JSON Schema 校验；这些属于 Maka 的 Agent 场景，不适合逐 token 路径。
- 不在平台进程内加载插件，不升级平台工作区的 Rust 版本。

## 五、分阶段计划

每步独立提交，独立验收。

| 阶段 | 内容 | 验收 |
| --- | --- | --- |
| 1 | （**已完成**）新建 `plugin-core` crate，落地 `Activation { pid, birth }`；`birth` 复用 `launch_leases` 已有的 `/proc/<pid>/stat` 启动时间，两处解析合并为一份。**不改 worker 帧协议，不改热路径** | 现有 Rust 测试全绿；新增测试：同一 pid、不同 birth 的两个 `Activation` 不相等；`launch_leases` 行为不变 |
| 2 | `plugin-core` 增加 `Contract / Import / Export / Input / Plan`，`stage_composition` 的解析并入（**已完成**，`6dfc218`） | 原有 6 个 `stage_composition` 测试不改而通过；新增 4 个单元测试 |
| 7（可选） | 接口形状与子类型兼容、`Many` 基数的实际使用（多个草稿或算子提供者） | 新增契约演进测试 |

## 六、风险

- 向后兼容：翻译层必须覆盖 `docs/model-packages.md` 的 ABI 1 声明。
- 性能回归：每阶段重跑 8B 解码和四模型同卡基线，不得低于现有记录。
- 原设计的阶段 1 是给 worker 协议加 `epoch` 并拒绝过期回执，核查后撤销：每个 worker 独立管道，超时后通道被销毁（`worker.rs` `terminate`），租约以 `pid` + 进程启动时间识别身份（`launch_leases.rs`），"崩溃 worker 的迟到回复不能推进替代者"已在 `docs/acceptance.md` 验收过，不存在可复现的失败场景。`dispatch` 的 `AllocationGeneration` 是显存池后备代际，与激活身份无关，不复用也不改名。
- tvm-ffi 的 C ABI 在 `0.X.Y` 阶段不稳定、Rust 绑定为实验性，需固定版本并随发布分发 `libtvm_ffi.so`。
- GPU 张量经 DLPack 的互通、大张量和多线程下的开销未测，阶段 5 要先补测。

## 七、已定事项

2. 旧声明保留翻译层：`plugin-core::legacy` 把四个 ABI 1 字段只读翻译为类型化导出，ABI 1 包无需改动。是否移除留待有新 ABI 时再定。
3. 阶段 1 是第一个动手项，已完成。

## 八、阶段 5 实测与未验证项


| 项目 | 结果 |
|---|---|
| 零拷贝 | 空核函数，张量从 4 B 到 537 MB，单次调用恒为 0.23 到 0.37 µs。没有随大小增长的拷贝 |
| 大张量总开销 | 同一 `scale` 运算，插件比 `numpy.multiply` 慢 2.7 到 3.3 倍（16M 元素：22.3 ms 对 6.8 ms）。原因是我写的朴素标量循环，不是调用开销；真实算子应由 SIMD 或 GPU 核函数承担 |
| 段错误 | 终止 worker 进程，退出码为 `-SIGSEGV`，宿主进程不受影响。这验证了"只在 worker 内加载"的决定 |

### GPU 路径（torch 2.15.0+cu132，RTX 5060 Ti，nvcc 12.8 编译的 `gpu_scale.so`）

| 项目 | 结果 |
|---|---|
| 零拷贝 | 插件调用前后 `torch.cuda.memory_allocated()` 不变，结果与 `x * 3.0` 逐元素相等 |
| 流顺序 | 在 `torch.cuda.Stream` 上先 `x.mul_(2)`、再调插件、再 `y + 1`，结果为 11.0，没有主机同步。插件通过 `TVMFFIEnvGetStream` 取到框架当前的流 |
| 入队开销 | 约 1.7 到 3.1 µs，与 `torch.mul` 的 2.8 到 6.2 µs 同量级 |
| 大张量总耗时 | 64M 元素：插件 1390 µs，`torch.mul` 1398 µs，受显存带宽限制 |
| 多线程 | 1、2、4 线程分别为 340、352、329 k 次/秒，**没有 CPU 小张量路径那样的下降** |
| 错误 | 传入 CPU 张量得到 `ValueError: gpu_scale needs CUDA tensors`，进程继续运行 |
| 运行时共存 | 插件静态链接 CUDA 12.8 的 `cudart`，torch 自带 13.2 运行时，两者在同一进程内共存且结果正确 |

多线程那一项修正前面的判断：下降只出现在 CPU 小张量的空调用路径上，GPU 路径没有。根因仍未查出，因此"每个 worker 单线程调用插件"的约束保留。

**未验证：**

- **契约读取。** `__tvm_ffi__metadata_*` 没有接入，`source: tvm_ffi` 的契约目前仍由 `stage_composition` 声明提供
- **多 GPU 与跨设备**：只在单卡上测
- **真实算子**：夹具是 `y = x * k`，没有迁移 `swiglu` 或分页注意力（阶段 6）
- **阶段 7**：`Many` 只有类型，没有声明使用它；接口形状与子类型兼容未开始
