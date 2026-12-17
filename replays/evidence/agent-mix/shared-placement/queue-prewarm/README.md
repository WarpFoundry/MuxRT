# 同卡自动预热对串行交互请求的影响

## 测量方法

RTX 5060 Ti，驱动 595.112.07。沿用[长提示回放](../long-bf16/README.md)的 7100 MiB 双常驻部署。固定原始 BF16 权重、KV、完整归约与 CUDA 执行器 `8b1365e0`。只更换 Rust 宿主。旧版为 `fad8f240`，候选均在本地请求准备期间让共用队列的自动预热等待。请求回执后的等待窗口分别为 4 ms（`2ede2dd4`）和 8 ms（`bfc473e4`）。两次实验各自重跑旧版。

每种条件下交换 Qwen3-0.6B 和 SmolLM2-1.7B-Instruct 的前后台角色。各方向按旧、新、新、旧启动服务，每次使用独立缓存。fresh 表示两个模型都从本地文件准备，installed 表示提前用 prepare 安装后台模型。文件按引用加载，系统页缓存没有清空。两个计划均列入预热，前台排在首位。

客户端启动后立即串行发送 65 条请求，每条 641 个输入 token，生成 1 个 token。停止发送后从日志独立等待两次加载完成，随后检查后台预热为 ready，再向后台发送一条请求。脚本逐位置核对四轮输出、工作量、加载顺序和采样显存。客户端耗时从写入前到读完响应，首请求包含进程启动后的等待。加载区间由宿主日志时间减去加载耗时估算，不含启动工作进程的全部开销。后续最大值为每轮第 2 至 65 条请求的最大客户端耗时。

## 4 ms 发生的回退

保留 [fresh4](fresh4.json.gz) 和 [installed4](installed4.json.gz)。fresh 的 SmolLM2 第二轮候选中，按请求结束时刻及下一条服务耗时估算，两条请求间隔约 4.17 ms。后台加载与前台等待重叠 338.87 ms，当次客户端耗时 439.63 ms，旧版两轮最大值为 52.00 和 51.38 ms。将窗口扩大到 8 ms 重测。该值为本机经验选择，客户端停顿超过窗口仍可能撞上不可抢占的加载。

## 8 ms 回放

每格按执行顺序给出两次实测值，单位为毫秒。后台加载结束时间相对前台首请求完成，负数表示后台先就绪。

| 条件 | 前台 | 宿主 | 首请求 | 后续最大值 | 后台加载结束 |
|---|---|---|---:|---:|---:|
| [fresh8](fresh8.json.gz) | Qwen3 | 旧 | 1187.05 / 1061.55 | 696.71 / 684.72 | 808.48 / 936.70 |
| [fresh8](fresh8.json.gz) | Qwen3 | 新 | 1109.48 / 1060.34 | 19.89 / 16.61 | 1718.41 / 1703.90 |
| [fresh8](fresh8.json.gz) | SmolLM2 | 旧 | 2114.68 / 2127.06 | 51.47 / 51.56 | -1174.67 / -1176.65 |
| [fresh8](fresh8.json.gz) | SmolLM2 | 新 | 1976.17 / 2042.81 | 51.63 / 51.95 | 3573.74 / 3570.11 |
| [installed8](installed8.json.gz) | Qwen3 | 旧 | 1400.87 / 1427.58 | 16.74 / 17.02 | -644.04 / -614.64 |
| [installed8](installed8.json.gz) | Qwen3 | 新 | 1064.74 / 1059.20 | 20.78 / 16.99 | 1724.57 / 1708.20 |
| [installed8](installed8.json.gz) | SmolLM2 | 旧 | 2097.11 / 2075.80 | 51.28 / 52.92 | -1629.15 / -1617.31 |
| [installed8](installed8.json.gz) | SmolLM2 | 新 | 2031.62 / 1961.17 | 53.20 / 51.66 | 3574.11 / 3575.16 |

fresh 的 Qwen3 旧版两轮最长派发等待为 680.92 和 668.81 ms，与后台加载重叠 638.12 和 624.09 ms。新版分别等待 0.04 和 0.02 ms。installed 的 Qwen3 首请求变快，但有一轮后续最大值升至 20.78 ms。SmolLM2 的后续最大值也有小幅上升。每种方向每个宿主只有两轮，无法据此证明所有尾延迟改善。

代价是后台可用时间推迟。前台为 SmolLM2 且后台已安装时，原本提前约 1.6 秒完成的后台加载变成首请求结束后约 3.6 秒才完成。持续到达可能继续推迟自动预热。后台就绪后首条请求在两种宿主下均为 SmolLM2 145–148 ms、Qwen3 111–114 ms。本实验未测在等待窗口内主动切换模型的客户端时延。16 轮均自动完成后台加载，20 ms 采样显存峰值均为 6396 MiB，组内输出一致。这是冷启动调度回放，不能代替持续竞争、任务精度或对外吞吐验收。

## 复核

在仓库根目录使用基准工具的 Python 环境。归档保留每条请求的单个输出 token、客户端耗时、宿主等待与完成时间、文件准备完成时间、加载区间、显存摘要和二进制摘要。

```sh
T=replays/benchmarks/native_stock
D=replays/evidence/agent-mix/shared-placement/queue-prewarm
python "$T/test_queue_prewarm.py"
for report in "$D"/*.json.gz; do python "$T/queue_prewarm.py" "$report"; done
```

真机重跑时，分别将两个版本的 release 可执行文件路径赋给 OLD 和 NEW，将已解析的双计划清单及同一 CUDA 工作进程路径赋给 CATALOG 和 WORKER。清单需要两个同队列计划、可访问的本地文件和一个 CUDA 预算。真实采样需要 NVML。

```sh
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1 MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
python "$T/queue_prewarm.py" fresh.json.gz --run "$OLD" "$NEW" "$CATALOG" "$WORKER"
python "$T/queue_prewarm.py" installed.json.gz --peer-installed --run "$OLD" "$NEW" "$CATALOG" "$WORKER"
```
