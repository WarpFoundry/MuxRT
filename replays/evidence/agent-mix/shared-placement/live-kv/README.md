# 双模型 BF16 实际 KV 换出和恢复

主机 `a48eb34a`，执行器 `a1856552`。RTX 5060 Ti，单卡预算 6677 MiB。
[第一轮](replay.json.gz)、[第二轮](replay-2.json.gz)、[第三轮](replay-3.json.gz)使用同一主机、同一执行器与两个原始检查点。
每轮包含两次独立固定池生成、两次允许卸载空闲固定实例的争用和两次固定实例永久驻留的争用。
两个模型互换角色。每次用新服务，不预热前台实例。

后台以 129 个输入 token 生成 192 个 token，收到第 12 个流式 token 时提交更高优先级的前台请求，使用相同输入生成 4 个 token。前台截止时间为 10 秒。每轮后台的所有输出和前台的全部输出分别与对应模型独立运行的序列和前四个 token 一致。

## 可回收的固定实例

后台部署在 384 MiB 的 CPU 常驻预算基础上额外预留 64 MiB 锁页内存。模型权重和工作区留在 GPU。CUDA 插件从 KV 连续虚拟地址的起始处逐段复制到 CPU 并撤销物理映射，每段 16 MiB，包含已有上下文。前台完成并卸载后，后台恢复到原地址，继续原有会话。校验要求宿主确认 64 MiB 物理回收、执行器等待、前台占用期间的调度顺序、归还额度、恢复后的池用量和最终零欠额。

| 后台模型 | 三轮换出 ms | 授额恢复及下一步 ms | 前台首次派发 ms | 前台完整请求 ms |
|---|---|---|---|---|
| Qwen3-0.6B | 2.703 / 2.760 / 2.646 | 5.331 / 5.227 / 5.076 | 3.889 / 3.887 / 3.870 | 801.599 / 807.539 / 803.183 |
| SmolLM2-1.7B-Instruct | 2.844 / 2.693 / 2.991 | 7.903 / 7.884 / 8.076 | 5.409 / 6.801 / 7.104 | 474.902 / 470.176 / 476.670 |

[早期普通主存缓冲区实验](pageable.json.gz)只测了一轮，换出分别为 27.976 和 27.609 ms。最终实现把主存锁页分配提前至加载阶段，并调整了恢复失败时的清理。时间数据来自宿主回执，包括通信开销。完整请求还包括冷启动，未达到热实例争用实验的 24 ms 时限。此处的回收量来自映射操作和服务账本，未单独采集驱动显存曲线。未测跨引擎吞吐增益。

## 不允许卸载的固定实例

早期主机将后台换出后无法收回新常驻实例的额度，首次探测在 35 秒超时。修复后的调度器检查 `restore_before_step`，在永久授额会阻断活跃会话恢复时先让该会话完成。两种方向均验证后台未换出、后台完成后卸载、前台再派发。此策略以等待时间换取可完成性。

## 复测

与[同卡固定池实验](../sustained/fixed/loans/README.md)使用相同的双模型解析目录 CATALOG、校准结果和 CUDA 构建环境。这里使用单卡目标 sm_120。WORKER 为新构建的 qk-norm/worker，两种架构使用同一二进制。需设置 CUDA_HOME，并确保编译器能找到 nlohmann/json 和原实验的 CUTLASS、FlashInfer、cuBLAS 头文件。

```sh
T=replays/benchmarks/native_stock
D=replays/evidence/agent-mix/shared-placement/live-kv
for f in "$D"/*.json.gz; do python "$T/live_kv.py" "$f"; done
out=$(mktemp -d)
cargo build --offline --release -p muxrt
sed 's/set -- -gencode arch=compute_80,code=compute_80/set --/;s/code=compute_120f/code=sm_120/' extensions/dense-cuda/build.sh > "$out/build.sh"
bash "$out/build.sh" "$out/plugins"
WORKER="$out/plugins/qk-norm/worker"
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
python "$T/live_kv.py" "$out/run.json.gz" --run target/release/muxrt "$WORKER" "$CATALOG"
python extensions/dense-cuda/tests/kv_swap.py "$CATALOG" "$WORKER"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/platform/native/include \
  -Isrc/plugins/devices/cuda/native/include -I"$CUDA_HOME/include" \
  src/plugins/devices/cuda/native/tests/swappable_arena.cpp -L"$CUDA_HOME/lib64" \
  -lcudart_static -ldl -lrt -lpthread -o "$out/check-arena"
"$out/check-arena"
```

四路回放在第 6 和第 20 个 token 后分别换出 64 MiB，按 5、27、32 MiB 分次恢复。两个模型的四条输出各 32 个 token 均与固定池对照一致。单独的 CUDA 图测试在三次重映射后逐字节比对了每轮 48 MiB 的数据。当前回收单位为实例内连续段，未实现按会话独立换出。
