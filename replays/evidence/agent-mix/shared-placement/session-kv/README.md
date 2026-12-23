# 两个弹性实例共享显存时的会话隔离

主机 `a48eb34a`，执行器 `8a2a9d3e`，RTX 5060 Ti，单卡预算 6677 MiB。每个模型为换出额外预留 64 MiB 锁页主存。[第一轮](round1.json.gz)、[第二轮](round2.json.gz)、[第三轮](round3.json.gz)的主机、执行器、模型制品哈希一致。第二轮先测会话分区，其余先测整实例。每个方向和模式各启动一个新服务。两组使用同一 BF16 检查点、129 token 输入、相同采样设置和工作区，均未剪枝或启用投机解码。

后台生成 192 token，在收到第 12、72、132 个 token 时提交另一模型的高优先级请求，每次生成 4 token。两个模型交换角色。三轮中所有后台输出和前台输出均与各自固定池独立生成的完整序列或前四个 token 一致。该校验仅覆盖回放输入。

下表是请求从接收到完成的中位毫秒数。首次请求含模型加载，每格 3 次。后续请求合并第二、第三次，每格 6 次。

|前台模型|首次整实例|首次分区|后续整实例|后续分区|后续延迟下降|
|---|---:|---:|---:|---:|---:|
|Qwen3-0.6B|472.627|475.338|25.694|20.107|21.75%|
|SmolLM2-1.7B-Instruct|797.431|801.041|46.599|40.875|12.28%|

两个模式都能保留实例。整实例模式每组后台等待恢复 3 次，前台等待 2 次。分区模式首次从后台空闲槽位释放 64 MiB，后台 KV 映射从 448 降到 384 MiB 或从 768 降到 704 MiB，直到结束都没有恢复请求。六组累计等待从 30 次降到 0 次。后台总耗时中位数下降不到 1%，首次前台耗时中位数上升不到 1%。样本有限，不能据此认定冷启动或整体吞吐改善。

这组压力只需要一个活跃后台槽位。四槽均活跃时，另用 [worker 测试](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/extensions/dense-cuda/tests/kv_swap.py)验证一行等待期间其余三行各推进 9 token，以及取消后重用槽位。该测试使用直接批调用，不代表宿主的满并发调度延迟。默认固定池和原有整实例模式仍可用。

## 复现

在仓库根目录使用包含这两个四槽固定计划的已解析目录。服务使用本机制品引用，预先准备模型文件，关闭实例预热。复测第二轮时追加 `--session-first`。

```sh
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
python replays/benchmarks/native_stock/session_kv.py /tmp/session.json.gz --run "$HOST" "$WORKER" "$CATALOG"
for f in replays/evidence/agent-mix/shared-placement/session-kv/*.json.gz; do
    python replays/benchmarks/native_stock/session_kv.py "$f"
done
```
