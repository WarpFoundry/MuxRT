# 原生生成循环的主机分配与双实例回放

`c4b518ae` 按需扩容主机页号数组，实际 KV 页仍按所需数量申请。`48297127` 在同一批次连续前向时复用缓冲区，原地构造进度消息。两项改动合并测量，未修改模型、算子或调度策略。

## 隔离主机开销

对照 `1dd22c26`。用 g++ 12.3、C++17、-O3 分别编译普通版和计数版。模拟前向只返回确定性 token。每个会话先处理 512 token 输入，再计量 1024 步解码。每次派发一步时流式返回，四步和八步时只在结束时给出完整输出。下表的次数和字节为普通标量 operator new 的累计值。计时版固定 CPU 2，按旧新新旧运行六轮，每版取 12 次的中位数，单位 μs。计时不含预填充、线协议序列化和 GPU。单独导出所有解码回执，两版 SHA-256 一致。

|批宽|步数上限|分配次数 旧→新|累计字节 旧→新|耗时 旧→新|变化|
|---|---|---|---|---|---|
|1|1|73791→32782|3451720→2207680|1753.37→985.64|-43.79%|
|1|4|19530→8209|898408→548080|409.53→241.73|-40.97%|
|1|8|12362→4625|565608→323312|237.34→136.07|-42.67%|
|4|1|278780→112696|14077216→8830720|6738.03→3748.9|-44.36%|
|4|4|64040→25924|3863968→2192320|1544.1→914.04|-40.8%|
|4|8|35752→13508|2532768→1293248|843.81→507.6|-39.84%|

## BF16 服务

RTX 5060 Ti，宿主 `fad8f240`，旧工作进程 `6bf53e34`，新工作进程 `48297127`。6677 MiB 预算，自动解码时间片 24 ms。每行单独启动，8 秒后停止到达并排空。前台为另一模型，每 80 ms 发一个 3 token 流式请求，期限 50 ms。后台每次四个 65 token 请求，按下表两种模型顺序分别间隔 240 和 560 ms。

下表关闭执行器计时。前三组延迟为前台 P95/P99，时间单位均为 ms。后台完成数和输出量只统计窗口内完成的请求。每轮 20 ms 采样的显存峰值均为 6268 MiB。

|后台|版本|派发|首 token|相邻 token|超时|后台完成|输出 token|排空|
|---|---|---|---|---|---|---|---|---|
|Qwen3-0.6B|旧|2.151/2.295|12.296/12.448|9.087/9.197|0|88|5720|2803.8|
|Qwen3-0.6B|新|2.064/2.141|12.259/13.322|9.088/9.881|0|88|5720|2802.73|
|Qwen3-0.6B|新|2.070/2.329|12.088/12.683|9.092/9.298|0|84|5460|2902.12|
|Qwen3-0.6B|旧|2.093/2.225|12.272/13.534|9.172/9.362|0|84|5460|2836.24|
|SmolLM2-1.7B-Instruct|旧|4.431/4.811|8.981/10.159|3.860/4.636|0|44|2860|2404.81|
|SmolLM2-1.7B-Instruct|新|4.767/5.015|9.043/9.347|3.827/4.051|0|44|2860|2406.05|
|SmolLM2-1.7B-Instruct|新|4.484/4.773|9.243/9.936|3.853/4.484|0|44|2860|2418.9|
|SmolLM2-1.7B-Instruct|旧|4.761/4.970|9.287/9.443|3.845/4.501|0|44|2860|2415.28|

另起服务启用[分段计时](../generation-timing/README.md)，校验两个版本及两种计时模式的逐 token 输出。按后台轮次合并统计，扣除前向、KV 提交和采样后，工作进程内其余时间均值在 Qwen3 上从 15.40 降至 10.73 μs，在 SmolLM2 上从 11.77 降至 7.66 μs。该差值包含其他控制逻辑，无法全部归因于分配。前向仍占宿主轮次的 98.4% 以上。两版窗口完成量相同，尾延迟变化方向不一致，不能据此认定服务加速或达到外部引擎目标。

独立的 live 回放验证两种顺序下的 KV 换出恢复、取消后复用、卸载与重启。页表和生成测试使用 ASan 与 UBSan 检查，非 PIE 构建通过。本机默认 PIE 构建偶发 ASan DEADLYSIGNAL，空 main 也能复现。

## 复现

在仓库根目录准备原生头文件依赖。真机回放另需 HOST、OLD、NEW 和按上表顺序排列的固定池 CATALOG。最后四条命令可独立核验归档。

```sh
T=replays/benchmarks/native_stock
d=replays/evidence/agent-mix/shared-placement/generation-allocations
work=$(mktemp -d)
mkdir "$work/old"
git archive 1dd22c26 src/platform/native/include src/plugins/llm/execution/native/include | tar -x -C "$work/old"
python "$T/generation_allocations.py" "$work/cpu.json" --previous "$work/old" --cpu 2
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
unset MUXRT_MEASURE_WORKER_STEPS
python "$T/pressure_decode.py" "$work/live.gz" --run "$HOST" "$NEW" "$CATALOG"
python "$T/pressure_decode.py" "$work/catalog.json" --write-catalog "$CATALOG"
python "$T/decode_load.py" "$work/service.gz" --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$work/catalog.json"
MUXRT_MEASURE_WORKER_STEPS=1 python "$T/decode_load.py" "$work/timing.gz" --trace --previous-worker "$OLD" --auto-slice-ms 24 --run "$HOST" "$NEW" "$work/catalog.json"
python "$T/generation_allocations.py" "$d/cpu.json"
python "$T/pressure_decode.py" "$d/live.json.gz"
python "$T/decode_load.py" "$d/service.json.gz" --compare-trace "$d/timing.json.gz"
python "$T/generation_timing.py" "$d/timing.json.gz" --control "$d/service.json.gz"
```
