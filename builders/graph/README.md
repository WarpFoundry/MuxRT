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

- 单个静态二维 BF16 输入与输出，每维 1 至 16384，实际规模受内存及传输限制。一个请求一次完整前向。
- 原生实现覆盖矩阵乘、二维转置、同形加法和逐元素乘法、ReLU、最后一维 Softmax。因果掩码由原图显式相加。矩阵乘使用 FP32 累加，节点输出舍入到 BF16。
- ONNX 支持默认域 opset 13 至 23 中上述子集，验证样例使用 opset 17。Torch 前端接受对应 ATen 调用，详见 [frontends.py](frontends.py)。不支持的操作或布局拒绝构建。当前没有自动替换任意自定义内核的能力。
- 图执行使用参考 CUDA 算子和保守的静态显存额度。当前没有自动跨步增量化、动态序列长度、连续合批或通用大模型性能结论。上面的 CLI 是独立构建工具，未接入发布包的 `muxrt import`。
