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

## 带截止时间的首次合批

[截止时间回放](deadline.json.gz)使用同一份 `fad8f240` 原生 CUDA 工作进程，对比 `b40f8a7f` 与 `fad8f240` 两个宿主。RTX 5060 Ti，两个 BF16 固定池计划分别运行，权重、算子、工作区与采样设置保持一致。每个请求均设置 5000 ms 端到端时限，用于触发时间窗口协议。每个模型另启日志服务，确认旧宿主发送四个 `open` 和一个 `tick_batch`，新宿主在匹配同一时钟域后只发送一个 `open_tick_batch`。单批命令数从 5 降到 1。

目录的静态单步成本为零。冷启动直接提交四路带时限请求时，因没有可用于估算等待请求的单路成本，调度器会拆批。正式比较先用一个无时限四路批次加载，再按 16、64、128 token 各运行一次无时限单路请求。两端预热步骤相同，未设置人工成本。计时服务再预热三个带时限的四路批次，按上文的交替顺序测量。日志检查与计时分开，每种长度和宿主各有 80 个计时批次。960 批的 3840 个输出 token 与同模型、同长度对照逐项一致。

| 模型 | 输入 token/路 | 分开发送中位 μs | 合并发送中位 μs | 客户端耗时变化 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 | 16 | 4695.5 | 4401.3 | −6.27% |
| Qwen3 | 64 | 7533.3 | 7240.5 | −3.89% |
| Qwen3 | 128 | 12818.2 | 12628.8 | −1.48% |
| SmolLM2 | 16 | 10097.2 | 9948.8 | −1.47% |
| SmolLM2 | 64 | 20103.6 | 19937.8 | −0.82% |
| SmolLM2 | 128 | 37654.7 | 37410.5 | −0.65% |

本项只衡量已准入的热批次，无法证明冷启动改善、紧时限下的完成率或稳态解码的硬时限。先前显存压力回放的 27.779 ms 记录缺少工作进程内部的分段计时，仍无法确定超时来源。另用[原生协议测试](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/native_batch_protocol.py)让最后一次打开耗时 40 ms，验证 20 ms 竞争窗口到期后整批收到零预算，普通时间片则不扣除打开耗时。

复测沿用上文环境。两个宿主均从对应提交以默认特性编译，使用同一份新工作进程。

```sh
python "$T/initial_batch.py" /tmp/deadline.json.gz --deadline-ms 5000 --run "$OLD" "$NEW" "$WORKER" "$CATALOG"
python "$T/initial_batch.py" replays/evidence/agent-mix/shared-placement/initial-batch/deadline.json.gz --deadline-ms 5000
```
