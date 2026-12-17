# 长提示的 BF16 投影分块

RTX 5060 Ti，CUDA 13.0，宿主 `fad8f240`，旧工作进程 `f082f932`，新工作进程 `8b1365e0`。使用与[末行注意力](../terminal-attention/README.md)相同的 7100 MiB 双实例部署、原始 BF16 权重和 KV、完整归约、贪心生成。每次重启使用独立缓存，仅更换工作进程并更新摘要。两个模型均用合成的无共享前缀输入。没有模型专用阈值。

## 执行路径

在已有 SM 12.0 直接投影选核器内，513 至 1024 行中每 64 行的前 32 个长度可以尝试已有的 32 行、128 通道、三阶段 CUTLASS 实现。要求输出通道数是 128 的倍数且现有空间能同时容纳参考和候选结果。同一投影、同一长度首次完成后，第二次才允许与 cuBLAS 逐位比较。验证成功后可以按 GPU 计时选择。每 8 个相邻长度共用计时，数值资格按精确长度管理，进程重启后清除。对照长度保持 cuBLAS。

扩展后的投影测试在 9 种矩阵形状、3 组种子、256 个新增长度上逐位比对 6912 次，并检查保护行。另测中止的首次使用、同轮多层、越界、跨长度重用和工作区不足。sm_120 工作进程从 9999864 增至 10003712 字节。

## 服务回放

每组按旧、新、新、旧重启。每轮旋转九种长度的提交次序，每个长度测 13 次单 token 回复，另核对一次 8 token 续写。表中为客户端单 token 请求耗时之和的变化百分比，按相邻新旧版本配对，负值表示耗时下降。第一对先旧后新，第二对先新后旧。候选长度为 513、641、769、833、961、992。对照长度为 545、960、993。每个进程先分别为两个模型发送一次 64 token 请求，未触发长提示选核。

|模型|顺序|长度组|首次|第二次|第三次|第 4 至 13 次|全部 13 次|
|---|---|---|---:|---:|---:|---:|---:|
|Qwen3-0.6B|旧新|候选|1.06|2.63|-0.58|-1.7|-1.06|
|Qwen3-0.6B|旧新|对照|1.47|0.51|-1.21|1.34|1.09|
|Qwen3-0.6B|新旧|候选|-0.94|1.88|-0.97|-1.94|-1.49|
|Qwen3-0.6B|新旧|对照|-1.03|-2.56|-1.99|0.27|-0.23|
|SmolLM2-1.7B-Instruct|旧新|候选|0.18|4.92|0.64|-0.57|0.0|
|SmolLM2-1.7B-Instruct|旧新|对照|0.36|0.4|0.55|0.79|0.71|
|SmolLM2-1.7B-Instruct|新旧|候选|-0.15|4.13|-0.02|-1.06|-0.51|
|SmolLM2-1.7B-Instruct|新旧|对照|0.55|-0.06|-0.04|0.4|0.34|

第二次遇到相同长度时，候选组的总耗时增加 1.88% 至 4.92%。后十次合计下降 0.57% 至 1.94%。算上全部 13 次，SmolLM2 第一对基本持平。对照组也有波动，最大一次后十次合计增加 1.34%。短期内仅重复两次的提示可能变慢。结果没有证明所有长度都能加速。

`cold.json.gz` 保留另一组不等待两模型预热的原始对照。首个 513 token 请求包含进程启动。Qwen3 另有一次 960 或 993 token 对照请求的客户端延迟达到 697 至 709 ms，执行器计时约 22 至 25 ms，不能归因于分块。预热组正式单 token 请求最大 77.68 ms。两组各四轮的 20 ms 采样显存峰值均为 6396 MiB。对应的输出 token、KV 长度及工作量均通过检查。该实验未对照外部引擎，也未衡量任务准确率。

## 重启诊断

`trace.json.gz` 另用 CUPTI 记录投影、逐位比较、候选启动和计时表。每个模型交替运行 960、961、962、992 行各五次，随后保留缓存并重启。961 与 962 同属一个计时区间。首次和重启分别观察到两模型共 24 次逐位比较，第 3 到 5 次共 1462 和 1818 次候选启动。每次启动后，各长度首次均未试跑候选，960 行全程无候选。两个实例均恢复了计时表，重启前后 token 一致。诊断运行不参与服务计时。

## 复现

使用原生对照环境，设置上述版本的 HOST、OLD、NEW 和固定池部署 CATALOG。SDK 指向 CUDA 13 cuBLAS、CUPTI 头文件及库所在目录。最后四条只核验归档。

```sh
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1 MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
export LD_LIBRARY_PATH="$SDK/lib:$LD_LIBRARY_PATH"
unset MUXRT_MEASURE_WORKER_STEPS
T=replays/benchmarks/native_stock
d=replays/evidence/agent-mix/shared-placement/long-bf16
work=$(mktemp -d)
nvcc -arch=sm_120 -std=c++17 -O3 --default-stream per-thread -Isrc/plugins/devices/cuda/native/include -I"$SDK/include" -I"$MUXRT_CUTLASS_ROOT/include" -I"$CUDA_HOME/include/cccl" "$T/bf16_short.cu" -o "$work/check" -ldl
"$work/check"
c++ -std=c++17 -shared -fPIC -I"$SDK/include" "$T/kernel_trace.cpp" -L"$SDK/lib" -l:libcupti.so.13 -o "$work/trace.so"
python "$T/long_bf16.py" "$work/cold.gz" --run "$HOST" "$CATALOG" "$OLD" "$NEW"
python "$T/long_bf16.py" "$work/warm.gz" --warm --run "$HOST" "$CATALOG" "$OLD" "$NEW"
python "$T/long_bf16_trace.py" "$work/trace.gz" --run "$HOST" "$CATALOG" "$NEW" "$work/trace.so"
python "$T/long_bf16.py" "$d/cold.json.gz"
python "$T/long_bf16.py" "$d/warm.json.gz"
python "$T/long_bf16_trace.py" "$d/trace.json.gz"
python "$T/test_long_bf16.py"
```
