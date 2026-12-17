# BF16 最后一层的注意力计算

在 RTX 5060 Ti 上，固定宿主 `fad8f240` 和 7100 MiB 双实例部署，对照 CUDA 工作进程 `6b712d84` 与 `f082f932`。两版使用相同的原始 BF16 权重、BF16 KV、完整归约、贪心输出和四槽位。仅替换工作进程并更新摘要。新工作进程在本次 CUDA 13.0、sm_120 构建中从 9556096 增至 9999864 字节。未增加设备工作区。

## 路径和验证范围

CUDA 后端复用末行投影的资格判定。完整归约、行缓存布局的预填充达到 256 行时，同一工作进程第一次遇到该总行数和请求数，仍计算所有查询，比较完整与精简投影的末行 FP32 残差。仅在逐位相等后，后续相同形状才会在最后一层执行末行注意力。所有输入的 KV 仍然写入。每次按实际请求长度重算末行位置，不缓存请求的页地址。精简路径沿用预填充的归约顺序，结果写到原位置。失败时保留完整路径。首次比较无法证明未来任意输入等价。

- 原生 CUDA 测试检查资格首次探测、失败回退、形状隔离、打乱页序、非对齐起点、末行逐位相等、未选行及边界保护。覆盖 64 维 MHA 和 128 维分组查询注意力。
- 两种模型各用七组无共享前缀合成输入。多请求时在首尾请求间移动 0 至 6 个 token，保持总长度。单独的 8 token 续写验证解码。两版返回的对应 token、提交数量和 KV 长度均通过检查。
- [批内共享前缀测试](../prefix-groups/README.md)另行对照两版，检查缩短查询后的末行偏移及 5 ms 时间片中断后独立恢复。对应输出也逐 token 一致。

## 结果

每列标注请求数和每条请求的初始长度。每次启动依次测两个模型。服务计时关闭 CUPTI，保留宿主轨迹。第一轮预热，此后每个形状取八次单 token 请求从发送到收齐回复的客户端耗时中位数，单位 ms。20 ms 间隔采样的进程组显存峰值四轮均为 6398 MiB，采样可能遗漏瞬时峰值。

|模型|版本|1×255|1×256|1×512|1×960|2×480|3×120|4×120|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|Qwen3-0.6B|旧|7.419|7.145|12.695|22.989|21.704|9.686|11.984|
|Qwen3-0.6B|新|7.356|7.435|12.731|23.038|21.928|9.698|12.139|
|Qwen3-0.6B|新|7.34|7.172|12.572|23.09|21.804|9.616|12.055|
|Qwen3-0.6B|旧|7.111|7.218|12.834|22.905|21.792|9.476|12.149|
|SmolLM2-1.7B-Instruct|旧|20.211|19.849|37.884|69.237|68.267|28.424|35.342|
|SmolLM2-1.7B-Instruct|新|20.198|19.82|37.957|69.184|68.335|28.335|35.286|
|SmolLM2-1.7B-Instruct|新|20.39|20.012|38.027|69.375|68.533|28.385|35.457|
|SmolLM2-1.7B-Instruct|旧|20.417|19.939|38.116|69.647|68.594|28.467|35.627|

另起进程用 CUPTI 采集每种形状五轮的注意力内核。两模型各有 24 次命中新内核，均出现在 256 行及以上形状的首次运行之后。255 行全程使用完整路径。下表仅统计最后一层注意力，取预热后四次 GPU 内核时间中位数，单位 μs。旧版 128 维路径的三路、四路最后一层包含两次启动，按两次之和统计。这里不含投影、KV 写入、排队或传输。

|模型|版本|1×255|1×256|1×512|1×960|2×480|3×120|4×120|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|Qwen3-0.6B|旧|16.608|16.352|41.871|117.952|69.215|21.248|26.816|
|Qwen3-0.6B|新|16.624|14.656|23.856|39.536|27.152|10.8|11.488|
|SmolLM2-1.7B-Instruct|旧|19.599|19.776|51.328|146.063|98.896|20.896|24.128|
|SmolLM2-1.7B-Instruct|新|19.712|13.056|24.015|43.584|23.552|7.904|8.48|

末行内核在两种模型的六个合格形状中均减少了 GPU 时间。单路 960 token 节省约 78 和 102 μs，占旧版客户端耗时不到 0.4%。服务延迟有升有降，未证明端到端提速。未对照外部引擎或复核带标签的历史题集。

## 复现

在仓库根目录准备与[上一轮](../prefix-groups/README.md)相同的环境，替换 OLD 和 NEW。SDK 目录需提供 CUDA 13 CUPTI 头文件和库。末三条命令可独立检查归档和核验工具。

```sh
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
unset MUXRT_MEASURE_WORKER_STEPS
T=replays/benchmarks/native_stock
d=replays/evidence/agent-mix/shared-placement/terminal-attention
work=$(mktemp -d)
c++ -std=c++17 -shared -fPIC -I"$SDK/include" "$T/kernel_trace.cpp" -L"$SDK/lib" -l:libcupti.so.13 -o "$work/trace.so"
LD_LIBRARY_PATH="$SDK/lib:$LD_LIBRARY_PATH" python "$T/terminal_attention.py" "$work/paired.gz" --run "$HOST" "$CATALOG" "$OLD" "$NEW" "$work/trace.so"
python "$T/prefix_groups.py" "$work/mixed.gz" --run "$HOST" "$CATALOG" "$OLD" "$NEW"
python -m tests.plugins.native_paged_attention
python "$T/terminal_attention.py" "$d/paired.json.gz"
python "$T/prefix_groups.py" "$d/mixed.json.gz"
python "$T/test_terminal_attention.py"
```
