# MuxRT 分层插件化重构设计

状态：草案，待确认。参考 Apache Maka `6f6a7f2` 的 `platform/plugin-core`（契约、组合计划、激活）。

## 一、目标

把 MuxRT 收成三层，层与层之间只通过声明式契约连接：

| 层 | 内容 | 语言 |
| --- | --- | --- |
| 平台层 Platform | 契约内核、整机调度、内存账本、实例执行、接入（SDK / 服务） | Rust |
| 插件层 Plugins | 按模型类型和能力提供的实现：llm、asr、embedding、diffusion、decision；decoding、kv/attention、operators、devices、http | Python 为主，可有原生 |
| 装配层 Products | 默认部署组合、CLI、示例 | 配置 |

验收标准：新增一种模型类型或一种插件，只增加插件包和组合配置，不修改平台层代码。

## 二、现状的结构问题（已核实）

1. 平台层不认识插件。`deployment/bridge.rs` 启动 `python3 tools/bind_target.py`，目标声明的解析和校验在 Python（`runtime/planning/*`，约 1100 行），Rust 只取回 JSON。
2. 插件机制有 5 套互不统一：`task_runner` / `speculative_decoding`（`RUNNER_ADAPTER_ROLES` 写死）、`stage_entrypoints` + `stage_composition`、`plugin_warmups`、`result_encoder`、设备插件。每加一种都要在 `configure_plugins` 加分支。
3. 契约太弱。`StageContract` 只有 `name / version / attributes`，兼容判断是字符串逐项相等；一个 slot 只能绑一个 provider；没有接口形状。
4. 没有 `Activation` 类型。`epoch` 只出现在显存池 `AllocationGeneration`，旧回执不误释放新实例靠租约与通道隔离，不是类型保证。
5. 目录有迁移遗留：根目录 `plugins` 符号链接到 `src/compat/plugin-paths`，再指回 `src/plugins`、`src/runtime`。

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
src/crates/
  contracts/        协议类型（已有）
  plugin-core/      新增：Contract / Input / Plan / Activation / Runtime
  host-state/       已有
  dispatch/         调度器（不动）
  muxrt/            执行与接入
plugins/            真实目录，去掉 compat 符号链接
  models/{llm,asr,embedding,diffusion,decision}/
  decoding/  kv/  operators/  devices/  http/
```

## 四、不做什么

- 不改 `dispatch`（调度器）和 worker 热路径。
- 不引入逐调用的 Host 准入、两阶段日志、JSON Schema 校验；这些属于 Maka 的 Agent 场景，不适合逐 token 路径。
- 首版插件实现仍是 Python，只迁移声明、校验、绑定。

## 五、分阶段计划

每步独立提交，独立验收。

| 阶段 | 内容 | 验收 |
| --- | --- | --- |
| 1 | 新增 `Activation` 与 `epoch`，worker 回执、租约携带它；不改声明格式 | 现有 Rust 测试全绿；新增旧 `epoch` 回执被拒的测试；四模型同卡回放吞吐和输出无回退 |
| 2 | 新建 `plugin-core`：`Input / Plan / Export / Import / Cardinality`，`stage_composition` 并入；旧字段走翻译层 | 旧模型包原样运行；同一计划由新旧两条路径解析结果逐项相同 |
| 3 | 把 `runtime/planning/*` 的校验迁入 Rust，移除 `bind_target.py` 子进程 | 目录规划结果与 Python 版逐项一致；冷启动耗时不增加 |
| 4 | 插件目录按模型类型重排，去掉 `src/compat` | 全部测试通过；388 条生成序列逐 token 一致 |
| 5（可选） | 接口形状与子类型兼容、`Many` 基数的实际使用（多个草稿或算子提供者） | 新增契约演进测试 |

## 六、风险

- 向后兼容：翻译层必须覆盖 `docs/model-packages.md` 的 ABI 1 声明。
- 性能回归：每阶段重跑 8B 解码和四模型同卡基线，不得低于现有记录。
- 测试迁移：涉及声明字段的 Python 测试量大（如 `speculative_decoding` 在测试中约 995 处引用），多为机械替换。
- 阶段 1 的 `epoch` 若与 `AllocationGeneration` 语义重叠，需要先厘清命名。

## 七、待确认

1. 插件实现是否继续以 Python 为主（本设计假设是）。
2. 旧声明是否保留翻译层（本设计假设保留，阶段 4 后评估移除）。
3. 阶段 1 是否作为第一个动手项。
4. 本文确认后，是否同步写入需求基线 `docs/requirements.md`。
