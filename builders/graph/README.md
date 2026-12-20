# Torch 和 ONNX 原生图导入

这是独立构建工具。Torch 前端读取 `torch.export.save` 保存的 `.pt2`。ONNX 前端直接读取 `.onnx`。两者都从输出反向找出必要节点，删除未使用的权重和分支，按首次使用顺序排列常量，生成相同格式的算子图及[执行计划 v1](../../docs/execution-plan.md)。CUDA 工作进程只读取原生制品。导入时只使用可信的模型文件和工作进程。

## 从源码运行

从仓库根目录执行。构建使用 C++17、nlohmann/json、CUDA 13、Rust 和 Cargo。若头文件位于自定义目录，请先设置 `CPATH`。本机测试使用 Python 3.12、Torch 2.14.0、ONNX 1.24.0、NumPy 2.3.5。单独导入 ONNX 不需要 Torch。仅运行 Torch 导入时不需要 ONNX。

```sh
cargo build --locked --release -p muxrt --bin muxrt --example stream_input
tmp=$(mktemp -d)
MUXRT_GRAPH_ARCH=sm_120 extensions/graph-cuda/build.sh "$tmp/worker"
python -m builders.graph.check target/release/muxrt "$tmp/worker"
```

以上测试会生成两个临时模型、两种格式和独立的 ONNX 样例，真实调用共享服务与 Rust SDK。使用其他 GPU 时按设备选择编译目标。以下是已有图的独立导入命令，输出目录须尚未创建。

```sh
python -m builders.graph model.pt2 "$tmp/torch" --worker "$tmp/worker"
python -m builders.graph model.onnx "$tmp/onnx" --worker "$tmp/worker"
target/release/muxrt resolve "$tmp/onnx/deploy.json"
target/release/muxrt run "$tmp/onnx/deploy.json" < requests.jsonl
```

对于输入形状为 2 × 3 的图，每行请求形如

```json
{"id":"a","model":"graph","task":"forward","input":{"values":[1,2,3,4,5,6]}}
```

输入和输出按行展开。结果位于 `ok.shape` 和 `ok.values`。部署目录中的 `mapping.json` 记录源节点名称、图与权重的 SHA-256，供构建端追溯。模型包中的 `muxrt_model.json` 携带 `worker_options.graph`、节点依赖和资源预算，`weights.bin` 保存连续 BF16 权重。运行时按算子形状重新检查依赖、权重边界和执行计划，使用 TensorRegistry、TensorModel、会话内存和 CUDA 固定池。缓存只含静态形状和执行选择。

## 当前支持范围

- 单个二维 BF16 输入与输出，导出容量每维 1 至 16384，实际规模受内存及传输限制。默认 `full` 每请求一次完整前向。
- 原生实现覆盖矩阵乘、二维转置、同形加法和逐元素乘法、ReLU、最后一维 Softmax。因果掩码由原图显式相加。矩阵乘使用 FP32 累加，节点输出舍入到 BF16。
- ONNX 支持默认域 opset 13 至 23 中上述子集，验证样例使用 opset 17。Torch 前端接受对应 ATen 调用，详见 [frontends.py](frontends.py)。不支持的操作或布局拒绝构建。当前没有自动替换任意自定义内核的能力。
- 图执行使用参考 CUDA 算子和保守的静态显存额度。支持下述有界前缀分析。尚未覆盖通用动态形状、连续合批或大模型性能验收。上面的 CLI 是独立构建工具，未接入发布包的 `muxrt import`。

## 有界前缀与自动状态推导

```sh
python -m builders.graph model.pt2 "$tmp/append" --worker "$tmp/worker" --mode prefix
python -m builders.graph model.onnx "$tmp/reference" --worker "$tmp/worker" --mode replay
python -m builders.graph.check_prefix target/release/muxrt "$tmp/worker"
```

两种来源都支持这两个模式。显式选择后，输入第一维表示序列容量 T，第二维为固定特征宽度 D。一次提供 L × D 个元素，1 ≤ L ≤ T。一个请求内逐步执行前缀 1 到 L，每步可以让出。最后返回完整的 L 行。这里验证已有序列的增量求值，尚未接入自回归采样循环或流式输入。

- [编译端分析](prefix.py)依据算子签名传播行、转置键、分数、偏置、概率等轴语义。仅在能证明追加输入不会改变旧行时生成 `append`。注意力要求加性掩码上三角严格为 BF16 负无穷，其余元素有限。数值假设是普通投影与点积不会溢出。有限负数不足以证明因果性。
- `prefix` 遇到有限偏置或无掩码的跨行 Softmax 时，整个阶段退回 `replay`，每步重算当前长度的全部行。原因写入 `worker_options.graph.prefix.fallback`。显式 `replay` 为相同的前缀语义强制重算。无法确定轴含义的输入拒绝生成前缀制品，仍可独立尝试 `full`。
- [CUDA 装载器](../../extensions/graph-cuda/prefix.cuh)检查轴、算子、真实掩码字节和状态声明。需要保留的转置键、历史值和完整输出占用会话额度，普通查询和分数临时张量只分配一行。提交新状态前复制已生效的行或列。恢复策略为重放，尚无任意位置截断的保证。
- 开启 `MUXRT_MEASURE_WORKER_STEPS=1` 并请求 `trace` 后，`resources.operators` 记录各节点的计算范围、输出逻辑字节数和复制历史字节数。逻辑字节数不含分配器对齐。打开采样会增加开销。
