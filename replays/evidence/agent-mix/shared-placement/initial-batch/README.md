# 首次合批的原生工作进程通信开销

在 RTX 5060 Ti 上用同一份 `a54887a0` CUDA 工作进程分别运行 `f90ab734` 和 `a54887a0` 宿主。前者依次打开四个会话再发出一次 `tick_batch`，后者发送一次 `open_tick_batch`。单独启动带日志的服务核实两条命令序列，计时时关闭日志。两端均使用固定池、相同 BF16 权重、四路独立输入和单 token 输出，不使用剪枝或投机解码。

每个模型按旧、新、新、旧的顺序启动四次服务。每次先预热三个输入长度，再往返轮换长度测量 40 轮。计时从写入四个请求开始，到读完全部响应行结束，包含流传输，不含客户端 JSON 编解码。每个长度和宿主各有 80 个批次。每批均检查实际批宽和四个输出 ID。所有计时请求的输出与对应原始请求结果一致。这是重复输入的调度测试，不能据此评估任务准确率。

[第一次测量](results.json.gz)允许系统调度客户端。[第二次测量](client-pinned.json.gz)将客户端单独固定在 CPU 2。两次均为服务启用 `MUXRT_CPU_PLACEMENT=pair`。表中为四路请求完成时间中位数，新值相对旧值的变化。负值表示缩短。

|模型|每行输入 token|第一次旧 / 新 μs|变化|第二次旧 / 新 μs|变化|
|---|---:|---:|---:|---:|---:|
|Qwen3-0.6B|16|4072 / 4284|+5.20%|4346 / 4218|−2.93%|
|Qwen3-0.6B|64|7079 / 7066|−0.18%|7087 / 7084|−0.04%|
|Qwen3-0.6B|128|12470 / 12483|+0.11%|12611 / 12496|−0.91%|
|SmolLM2-1.7B-Instruct|16|9993 / 9821|−1.72%|10091 / 9799|−2.90%|
|SmolLM2-1.7B-Instruct|64|19961 / 19719|−1.21%|19932 / 19738|−0.97%|
|SmolLM2-1.7B-Instruct|128|37557 / 37215|−0.91%|37545 / 37299|−0.65%|

宿主记录的首次执行步骤中位数在 12 组中缩短 30–290 μs，包含 GPU 工作和命令往返。客户端收益受调度波动影响，Qwen3 最短输入两次方向不同。结果支持通信次数下降，未证明所有负载都有稳定的端到端收益。未在此测试中测量后续解码吞吐或显存峰值。

## 复测

使用包含上述两个模型的已解析固定池目录。每个模型需允许长度 16–128 的四路首次合批。设置 `OLD`、`NEW` 为两个版本的宿主路径，`WORKER` 为同一份新编译的 CUDA 工作进程。第二次测量的 CPU 编号须在本机允许范围内。

```sh
export MUXRT_COOPERATIVE_YIELD=1 MUXRT_POLICY=interactive
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
T=replays/benchmarks/native_stock
python "$T/initial_batch.py" /tmp/a.json.gz --run "$OLD" "$NEW" "$WORKER" "$CATALOG"
BENCH_CLIENT_CPU=2 python "$T/initial_batch.py" /tmp/b.json.gz --run "$OLD" "$NEW" "$WORKER" "$CATALOG"
for f in replays/evidence/agent-mix/shared-placement/initial-batch/*.json.gz; do
    python "$T/initial_batch.py" "$f"
done
```
