# MuxRT 分层插件化重构设计

状态：阶段 1 至 5 已完成，5b 部分完成，阶段 6、7 未开始。三层目录与边界测试已生效，现行结构以 [仓库布局](repository-layout.md) 为准；本文保留设计理由与阶段记录。参考 Apache Maka `6f6a7f2` 的 `src/platform/plugin-core`（契约、组合计划、激活）。

## 一、目标

把 MuxRT 收成三层，层与层之间只通过声明式契约连接：

| 层 | 内容 | 语言 |
| --- | --- | --- |
| 平台层 Platform | 契约内核、整机调度、内存账本、实例执行、接入（SDK / 服务） | Rust |
| 插件层 Plugins | 按能力分目录的插件单元（decoding、operators、devices、memory、tasks、transport、http），每个单元在清单 `model_types` 中声明服务的模型类型（llm、asr、embedding、diffusion、omni 或 `*`） | Python 为主，可有原生 |
| 装配层 Products | 默认部署组合、CLI、示例 | 配置 |

验收标准：新增一种模型类型或一种插件，只增加插件包和组合配置，不修改平台层代码。

## 二、现状的结构问题（已核实）

1. 平台层不认识插件。`deployment/bridge.rs` 启动 `python3 src/products/muxrt/tools/bind_target.py`，目标声明的解析和校验在 Python（`runtime/planning/*`，约 1100 行），Rust 只取回 JSON。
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

```
src/                  三层核心代码，同时是 Python `plugins.*` 的导入根
  platform/
    crates/           contracts/ plugin-core/ host-state/ dispatch/ device-api/ host/
    python/           runtime/ plugin_sdk/
    native/include/   中立的 C++ SDK 头文件
  plugins/            按服务范围分组，组名只供阅读，归属由 model_types 决定
    devices/          cuda/ host/ intel_npu/ ...
    llm/              decoding/ operators/
    common/           memory/ tasks/ transport/
    protocols/        native/ openai/ anthropic/
  products/muxrt/     composition.json Cargo.toml src/ tools/ examples/ tests/
tests/              自动化测试：boundaries/ plugins/ runtime/ scheduler/、共享驱动 harness/、fixtures/（含 linear）
replays/            需要真机、模型或已构建二进制的回放与基准，evidence/ 存已归档结果
docs/               文档，过期的计划在 docs/archive/
```

**模型类型是声明维度，不是目录维度。** 每个插件单元的 `muxrt-plugin.json` 必须声明 `model_types`：要么是产品词表中的类型列表（如 `llm.decoding` 为 `["llm"]`，`protocols.openai` 为 `["llm","embedding","asr"]`），要么是单独的 `"*"`，表示与模型类型无关（设备、内存、任务、传输、`protocols.native`）。词表属于装配层，写在 `src/products/muxrt/composition.json` 的 `model_types` 中；平台层只校验字段格式（`plugin-core::manifest`），从不解释类型含义。装配工具用 `src/products/muxrt/tools/composition.py` 的 `for_model_type(t)` 取出服务类型 `t` 的单元集合。边界测试要求每个词表类型都至少组合出一个设备单元和一个 `plugins.protocols.*` 协议单元，未知类型或格式错误的声明都会失败。新增模型类型时只改词表和相关清单，不改平台代码。

**不按模型类型移动目录。** 原设计曾写 `src/plugins/models/{llm,asr,embedding,diffusion,decision}/`，核查后撤销：`docs/requirements.md` 规定具体模型实现、模型专用算子和检查点适配器放在独立仓库，引擎仓库只拥有包 ABI、设备与运行时；引擎仓库中也没有按模型类型归属的代码（仅 `llm/decoding/dspark.py` 出现模型名，属于解码能力）。插件按服务范围分为 `devices`、`llm`、`common`、`protocols` 四组，便于阅读；模型类型维度仍由上面的 `model_types` 声明承担。

### 3.6 多语言插件互通（Rust / C++ / Python）

**两条边界，两种机制，互不替代：**

| 边界 | 机制 | 原因 |
| --- | --- | --- |
| 平台 ↔ worker | 进程边界，保持现有 ABI 1 帧协议 | 崩溃隔离、显存独占额度、独立崩溃域是现有承诺，不能放弃 |
| worker 内 插件 ↔ 插件 | 同进程，采用 `apache/tvm-ffi` 的稳定 C ABI | Rust、C++、Python 插件互相调用，张量用 DLPack 零拷贝 |

不让 Rust 平台进程直接 `dlopen` 插件：插件崩溃会拖垮调度器，GPU 上下文也会混进同一进程。

**导出约定。** 插件编译成共享库，用 `__tvm_ffi_<name>` 导出函数，用 `__tvm_ffi__metadata_<name>` 导出契约。C++ 用 `TVM_FFI_DLL_EXPORT_TYPED_FUNC`，Rust 用 `tvm_ffi_dll_export_typed_func!`，Python 侧用 `tvm_ffi.load_module(绝对路径)` 加载。契约（`Export`/`Import`）由加载期读取，运行期只做函数调用。

**原型实测（`~/Desktop/infra/ref/tvm-proto`，tvm-ffi 0.1.16 / 源码 `05e3a7c`，本机 RTX 5060 Ti 同机，仅 CPU 张量）：**

| 调用方 → 被调方 | 结果 | 每次调用 |
| --- | --- | ---: |
| Python → C++ | 输出写入 numpy 缓冲，正确 | 0.22 µs |
| Python → Rust（cdylib） | 输出写入 numpy 缓冲，正确 | 0.25 µs |
| Rust → C++ | 输出正确 | 0.012 µs |
| 插件抛异常 | 异常带类型和消息传到调用方，宿主存活 | — |
| 插件段错误 | **宿主进程被杀，退出码 139** | — |

测量的是小张量（1 个元素）的纯调用开销，不含计算；Python 空函数调用基线 0.03 µs。未测 GPU 张量、大张量与多线程。

**结论与约束：**
1. 三语言互通可行，调用开销低于 worker 内一次 Python 函数调用的量级，不构成热路径负担。
2. 段错误会杀死宿主。这证实了不能在平台进程里加载插件；同进程互通只发生在 worker 内，worker 崩溃由平台按现有机制恢复。
3. 异常能安全跨语言，插件应用异常报告可恢复错误，不要靠崩溃。
4. Rust 绑定要求 Rust 1.95、edition 2024，而 MuxRT 现用 1.88.0。**插件**可以用独立工具链构建成 `.so`（原型即如此，用 1.95.0 并存安装），**平台工作区不升级**。
5. 依赖风险：tvm-ffi 处于 `0.X.Y` 阶段，X 变动即 C ABI 破坏；Rust 绑定标注 Experimental。必须固定版本，并把 `libtvm_ffi.so` 随发布一起分发。Python 包 `apache-tvm-ffi` 最新 0.1.16，与克隆的源码 0.1.17 相差一个版本。

## 四、不做什么

- 不改 `dispatch`（调度器）和 worker 热路径。
- 不引入逐调用的 Host 准入、两阶段日志、JSON Schema 校验；这些属于 Maka 的 Agent 场景，不适合逐 token 路径。
- 阶段 1 到 4 插件实现仍是 Python，只迁移声明、校验、绑定；原生插件从阶段 5 起接入。
- 不在平台进程内加载插件，不升级平台工作区的 Rust 版本。

## 五、分阶段计划

每步独立提交，独立验收。

| 阶段 | 内容 | 验收 |
| --- | --- | --- |
| 1 | （**已完成**）新建 `plugin-core` crate，落地 `Activation { pid, birth }`；`birth` 复用 `launch_leases` 已有的 `/proc/<pid>/stat` 启动时间，两处解析合并为一份。**不改 worker 帧协议，不改热路径** | 现有 Rust 测试全绿；新增测试：同一 pid、不同 birth 的两个 `Activation` 不相等；`launch_leases` 行为不变 |
| 2 | `plugin-core` 增加 `Contract / Import / Export / Input / Plan`，`stage_composition` 的解析并入（**已完成**，`6dfc218`） | 原有 6 个 `stage_composition` 测试不改而通过；新增 4 个单元测试 |
| 3 | **部分完成。** 已做：（a）放置校验，Python 与 Rust 用同一份 24 个用例对拍（`326a9ea`）；（b）资源预算与限值，两边共用 14 个预算用例和 62 个包络用例对拍。对拍发现并修复两处分歧：Python 接受超过 u64 的预算，Rust 拒绝（改 Python，`9c4efee`）；Rust 原生路径少了 8 项限值校验（`decode_batch` 为 0、`lazy_session_domains` 重复或未知、`input_max_items` 的未知任务与非法指针、`batch` 与 `step_batch` 的未知任务或宽度为 0），原生包可以带着这些非法声明通过，已补到 Rust（`5020c49`）。**不做**：`bind_target.py` 子进程、`worker_launch`、`device_binding`、`release` 保留，因为它们与 Python worker 和第三方 Python 设备绑定器的回调交织，既没有 `torch` 环境可端到端验证，也没有可靠的对拍依据 | 两边对 76 个用例的接受/拒绝一致 |
| 4 | 去掉 `src/compat` 与根 `plugins` 符号链接（**已完成**）；模型类型以清单 `model_types` 声明而非目录重排，见 3.5（**已完成**） | 全部可运行测试通过，Python 与 Rust 基线不变 |
| 5 | `stage_entrypoints` 增加 `source: tvm_ffi`，worker 内用 `tvm_ffi.load_module` 加载发布目录里的 `.so`（**已完成**，`31dc2e3`）。C++ 与 Rust 各一个算子，由 Python 路径调用。未做：从 `__tvm_ffi__metadata_*` 读契约 | 6 个测试通过：C++ 与 Rust 共享内存计算正确；路径逃逸被拒；异常变成 Python 错误；段错误只终止 worker 进程 |
| 5b | 统一插件机制（**部分完成**）。已做：（a）加载期发布：`plugin-core::load::{Pending, Active}`，把"LOAD 回执中的结果编码器与阶段绑定、每个启动探针 ready"收成一次校验，任一不过整批拒绝；`worker/activation.rs` 改为经它发布，报错文案不变（`33d8b39`）；（b）`configure_plugins` 由 7 个顺序固定的机制函数组成的注册表替代，36 个用例（含 19 个拒绝）的输出与重构前逐项相同，新增机制只需加入 `MECHANISMS`（`050281e`）；（c）`Activation` 成为启动租约的类型化属主，租约文件格式不变并有测试钉住（`db2338f`）；（d）`Cardinality::Many{min,max}` 类型与校验落地，未接入规划（`bf37cb6`）。（e）`plugin-core::legacy` 把 `task_runner`、`speculative_decoding`、`result_encoder`、`stage_entrypoints` 四个旧字段只读翻译为带契约名（`task.runner`、`decode.verify`、`result.encoder`、`stage.entrypoint`）的类型化导出；`profile/identity.rs` 的模块收集与 `binding.rs` 的冲突字段检查改读这张表，行为不变；Python 侧的角色表与它用同一份 JSON 对拍（`163be75`、`4943234`）。（f）整 worker 角色（`task_runner`、`speculative_decoding`、`result_encoder`）经 `legacy::input` 表达为节点 `worker` 上的槽位与导出，由 `Input::plan` 统一裁决；角色表新增 `needs_probe`，`speculative_decoding` 没有已登记的启动探针即被规划拒绝（Rust/Python 用 `role_probe_cases.json` 对拍，破坏任一侧会失败）；（g）`plugin-core::retire::Registry` 实现 `Active→Retiring→Retired` 与依赖传递闭包退役，依赖由 `Input::dependencies` 从 `requires_slots` 推出并按依赖序排列；（h）`tests/plugins/native_worker_recovery.py` 验证原生插件段错误只结束该 worker，服务返回 `worker_failure`，经重启退避后用新 worker 继续服务，插件抛异常则是普通错误回复且 worker 存活。**未做**：`stage_entrypoints` 的导入匹配仍由 stage composition 承担，未并入同一个 `Input`；设备插件没有并入；Python 侧 `worker_launch`、`activation.py` 仍按字段名分支，没有改读表；`retire::Registry` **没有接入运行时**（`Instance` 仍按进程整体终止，现有失败路径不需要它），目前只有类型与测试，接入要等有 provider 依赖 provider 的真实退役场景；`Many` 没有声明用到它 | Rust 250 通过；`native_worker_recovery`（3 个）、`role_probe_parity`、`native_swiglu`（10 个）、`result_encoder`、`speculative_package`、`task_runner`、`stage_entrypoints`、`tvm_ffi_stage`（9 个，无跳过）通过 |
| 6 | 逐步把 `swiglu`、分页注意力等算子迁成原生插件 | 每个算子各自的吞吐不低于现有 Python/Triton 实现 |
| 7（可选） | 接口形状与子类型兼容、`Many` 基数的实际使用（多个草稿或算子提供者） | 新增契约演进测试 |

## 六、风险

- 向后兼容：翻译层必须覆盖 `docs/model-packages.md` 的 ABI 1 声明。
- 性能回归：每阶段重跑 8B 解码和四模型同卡基线，不得低于现有记录。
- 测试迁移：涉及声明字段的 Python 测试量大（如 `speculative_decoding` 在测试中约 995 处引用），多为机械替换。
- 原设计的阶段 1 是给 worker 协议加 `epoch` 并拒绝过期回执，核查后撤销：每个 worker 独立管道，超时后通道被销毁（`worker.rs` `terminate`），租约以 `pid` + 进程启动时间识别身份（`launch_leases.rs`），"崩溃 worker 的迟到回复不能推进替代者"已在 `docs/acceptance.md` 验收过，不存在可复现的失败场景。`dispatch` 的 `AllocationGeneration` 是显存池后备代际，与激活身份无关，不复用也不改名。
- tvm-ffi 的 C ABI 在 `0.X.Y` 阶段不稳定、Rust 绑定为实验性，需固定版本并随发布分发 `libtvm_ffi.so`。
- GPU 张量经 DLPack 的互通、大张量和多线程下的开销未测，阶段 5 要先补测。

## 七、已定事项

1. 阶段 1 到 4 的插件实现以 Python 为主，阶段 5 起接入多语言原生插件。已按此执行。
2. 旧声明保留翻译层：`plugin-core::legacy` 把四个 ABI 1 字段只读翻译为类型化导出，ABI 1 包无需改动。是否移除留待有新 ABI 时再定。
3. 阶段 1 是第一个动手项，已完成。
4. 本文没有写入需求基线 `docs/requirements.md`。三层边界的现行规则在 [仓库布局](repository-layout.md#three-layers)，由 `tests/boundaries/layers.py` 和 `src/products/muxrt/tests/plugin_manifests.rs` 强制。

## 八、阶段 5 实测与未验证项

环境：本机 CPU 张量，Python 3.12，`apache-tvm-ffi` 0.1.16，g++ 12.3.0，Rust 1.95.0。

| 项目 | 结果 |
|---|---|
| 零拷贝 | 空核函数，张量从 4 B 到 537 MB，单次调用恒为 0.23 到 0.37 µs。没有随大小增长的拷贝 |
| 大张量总开销 | 同一 `scale` 运算，插件比 `numpy.multiply` 慢 2.7 到 3.3 倍（16M 元素：22.3 ms 对 6.8 ms）。原因是我写的朴素标量循环，不是调用开销；真实算子应由 SIMD 或 GPU 核函数承担 |
| 多线程 | 同一进程内，线程数增加时 tvm-ffi 调用吞吐反而下降：1 线程 3.6 M 次/秒，2 线程 1.9，4 线程 1.0，8 线程 0.65。对照：纯 Python 空函数恒为约 42 M 次/秒，numpy 小数组调用恒为约 2.5 M 次/秒。**多进程线性扩展**：1 进程 3.30，4 进程 13.48 M 次/秒。查看绑定源码，Cython 层在 `TVMFFIFunctionCall` 调用处没有 `with nogil`，但我**没有查出吞吐下降的根因**。结论：每个 worker 进程内保持单线程调用插件，并行靠多 worker 进程，这与现有"每实例一个进程"的架构一致；在 worker 内引入线程池之前必须先查清 |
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

- ~~平台层恢复~~：已由阶段 5b（h）的 `tests/plugins/native_worker_recovery.py` 覆盖，服务在段错误后返回 `worker_failure` 并用新 worker 继续服务
- **契约读取。** `__tvm_ffi__metadata_*` 没有接入，`source: tvm_ffi` 的契约目前仍由 `stage_composition` 声明提供
- **多 GPU 与跨设备**：只在单卡上测
- **真实算子**：夹具是 `y = x * k`，没有迁移 `swiglu` 或分页注意力（阶段 6）
- **阶段 7**：`Many` 只有类型，没有声明使用它；接口形状与子类型兼容未开始
