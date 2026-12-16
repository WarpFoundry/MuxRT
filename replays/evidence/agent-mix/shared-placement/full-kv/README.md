# 满并发下的跨实例 KV 恢复

主机 `cb6eea30`，CUDA 执行器 `8a2a9d3e`。单张 RTX 5060 Ti，调度预算 6677 MiB。两个 BF16 模型各有四个槽位，均允许按会话换出 64 MiB，分别额外预留 64 MiB 锁页主存。两种策略共用同一宿主、工作进程程序及模型制品，均未剪枝或使用投机解码。

[第一轮](round1.json.gz)和[第三轮](round3.json.gz)先测默认策略，[第二轮](round2.json.gz)先测驻留优先策略。每轮每种策略都单独启动两次固定池服务取得参考输出，再用两个新服务交换模型先后次序。模型文件已就绪，实例不预热。每组先提交四路 129 token 输入，每路生成 96 token。四路都收到第 12 个 token 时，再向另一模型同时提交四路，每路生成 64 token。两组同优先级，无截止时间。

## 结果

三轮中位数，单位为毫秒。总时间从宿主首次接收到最后一个执行步骤完成，包含两次模型加载。后到组耗时取四个请求中最大的完整耗时。后到组间隔取同一请求相邻两个产出 token 的步骤完成时间差，每次回放汇总四路的 252 个间隔，按最近秩取 P99，再跨轮取中位数。这个指标不含客户端传输耗时。

|先到模型|策略|缓存等待行数|总时间|后到组耗时|后到组间隔 P99|
|---|---|---:|---:|---:|---:|
|Qwen3-0.6B|interactive|43|2895.834|2225.983|44.754|
|Qwen3-0.6B|interactive-resident|21|2601.322|1921.860|56.602|
|SmolLM2-1.7B-Instruct|interactive|43|3071.074|1893.039|50.658|
|SmolLM2-1.7B-Instruct|interactive-resident|21|2782.944|1576.322|79.042|

12 组争用回放的 7680 个输出 token 与对应固定池参考逐项一致。每个出现缓存等待的批次都有四行，其中一行等待，另外三行各推进一个 token。两个实例均未卸载。等待行数按步骤回执统计，不能直接换算成物理传输次数。

驻留优先在调度排名相同时优先运行另一实例的可用会话，减少了跨实例切换。两种出场顺序的总时间分别下降 10.2% 和 9.4%。同一实例连续占用的时间也会增加，另一实例输出的尾部间隔随之增大。对流式交互保留默认策略。三轮数据只覆盖该显存预算下的内部调度对比，不能证明单模型预填充或解码快于其他引擎。

## 复测

在仓库根目录执行。使用与[会话分区测试](../session-kv/README.md)相同的四槽固定计划目录。脚本为各子进程指定策略，第二轮额外传入 `--resident-first`。

```sh
export MUXRT_COOPERATIVE_YIELD=1 MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
python replays/benchmarks/native_stock/full_kv.py /tmp/full-kv.json.gz --run "$HOST" "$WORKER" "$CATALOG"
python replays/benchmarks/native_stock/full_kv.py replays/evidence/agent-mix/shared-placement/full-kv/*.json.gz
```
