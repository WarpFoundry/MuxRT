# 同卡四模型的空闲实例回收

RTX 5060 Ti，驱动 595.112.07。对照 2fd92c91，候选 38bf92f0。
两个版本各自用以下命令构建。在独立目录中按 deploy.json 放置 packages.txt 对应的原生制品。
回放只解析一次部署，四次启动共用同一个临时目录中的执行计划。运行结果见 [abba.json](abba.json)。

```sh
cargo build --offline --release -p muxrt --bin muxrt --features native-chat
MUXRT_LOCAL_STORAGE=reference MUXRT_CPU_PLACEMENT=pair \
  python3 replays/benchmarks/native_stock/idle_retirement.py \
  /path/to/old/muxrt /path/to/new/muxrt /path/to/deploy.json
```

每次启动依次执行以下四个请求，然后再次执行请求 0。两个生成请求各生成 8 个 token。
DDPM 使用固定噪声运行 8 步，Whisper 输入 1 秒静音。逐次比较返回值摘要，检查就绪集合和两域预留量。
表中单位为 MiB，账本数组按主存、显存排列。

| 请求 | 模型 | 原主存 | 回放主存 | 显存 |
|---|---|---:|---:|---:|
| 0 | SmolLM2-135M-Instruct | 384 | 512 | 1131 |
| 1 | ddpm-cifar10-32 | 256 | 256 | 1296 |
| 2 | whisper-tiny | 256 | 768 | 784 |
| 3 | Qwen3-4B | 384 | 1024 | 9033 |

为稳定触发双域争用，仅在回放计划中调高主存预留，并把主存和显存预算分别限制为 1536 和 10244 MiB。
保留实际显存授权和设备探测。加载请求 3 时缺少 1024 MiB 主存和 2000 MiB 显存。
单独卸载 0 贡献最大，但再卸载 1 会少 256 MiB 主存，再卸载 2 会少 85 MiB 显存。
卸载 1 和 2 即可保留 0。两版最终均预留 1536 MiB 主存及 10164 MiB 显存。

| 顺序 | 请求 3 完成后就绪 | 再次请求 0 的耗时（毫秒） |
|---|---|---:|
| 对照 | 3 | 257.50 |
| 候选 | 0、3 | 14.45 |
| 候选 | 0、3 | 15.42 |
| 对照 | 3 | 260.34 |

时间从发送请求到读取完整回复，包含冷加载，不含监控查询。四次回放对应输出摘要相同。
此处验证回收决策与复用，样本量不足以估计尾延迟。逻辑预留不代表物理峰值，
固定输入一致也不能证明任务准确率或相对外部引擎的吞吐达标。
