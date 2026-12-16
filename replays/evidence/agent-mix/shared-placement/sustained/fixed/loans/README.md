# 单卡多实例额度回收与持续调度

RTX 5060 Ti。旧主机 `3493280c`，新主机 `39b609a7`。两组测试分别检查额度决策和持续调度。完整主机哈希见归档。

## 可借用显存池

[四次服务回放](pools.json)用外部 Python 测试包在 CUDA 上分配张量和计算结果。先运行占用 512 MiB 预留额度的实例并让它闲置。后台实例持有 768 MiB 预留额度和 1 MiB 会话，在输入边界等待。其池额度为 128 MiB，已分配 32 MiB。前台冷启动要求 642 MiB。限制的是调度器的显存预算，设备仍有充足空闲显存。

| 预算 MiB | 卸载闲置实例后仍缺 MiB | 旧版借用 MiB | 新版借用 MiB | 新版续跑时归还 MiB |
|---:|---:|---:|---:|---:|
| 1411 | 0 | 96 | 0 | 0 |
| 1363 | 48 | 96 | 48 | 48 |

两版均卸载闲置实例。后台实例始终驻留，未换出，已分配字节保持不变。前台返回 16，后台追加输入后返回 42，最终额度恢复至 128 MiB。减少的是借用额度，不能折算为物理显存节省。低预算下前台完成后仍需卸载其驻留实例以便后台恢复额度。

## C++ 原生可调池

[原生回放](native.json)用 `0ec18064` 的 C++ 测试包和 CUDA 可调池重跑上述四种组合。测试程序生成单卡目录并提交请求，服务进程直接启动同一个 C++ 可执行文件。内置 CUDA 探针提供实际可用显存。两个主机的借用和归还量与上表一致。原生后台实例保留 32 MiB 的数据，恢复后在同一个池内再申请 96 MiB，写入并读回标记。四次的 `peak_bytes` 都为 134217728 字节，后台完成后池内回到 33554432 字节。峰值只统计该池内的活跃申请。

这项测试覆盖可调实例的授额与数据保留。测试用的配置预算制造额度竞争，未耗尽物理显存。原生 Dense 固定内存计划保持原样。

## 原生 BF16 持续争用

[第一组](20261225.json.gz)和[第二组](20261226.json.gz)分别按旧、新、新、旧的顺序启动。
使用同一个 `fefad741` 执行器，SHA-256 为 `b94f0d8d50176c68231af659be2ea4510ca8df4958b94ce2ce028b25b1275bf9`。
沿用[固定间隔负载](../README.md)，后台四路 Qwen3-0.6B 各生成 320 个 token，前台每组四路 SmolLM2-1.7B-Instruct 各生成一个 token。延迟从计划到达时刻计至该组最后一条响应。吞吐计入等待。下表每项均按旧版和新版排列。

| 间隔 ms | 前台 P95 ms | 到达期间后台 token | 后台全程 token/s | 后台最大输出间隔 ms |
|---:|---|---|---|---|
| 40 | 18.045 / 18.176 | 6764 / 6784 | 747.48 / 747.42 | 21.86 / 20.91 |
| 30 | 18.008 / 18.539 | 4076 / 4052 | 749.29 / 747.47 | 23.78 / 23.27 |
| 24 | 18.484 / 18.420 | 2400 / 2396 | 745.91 / 747.65 | 21.56 / 21.95 |
| 20 | 18.723 / 18.354 | 1262 / 1289 | 747.66 / 746.98 | 39.13 / 35.55 |

两版各间隔均有 256/256 组在 24 ms 内完成。同一输入的输出 token 序列完全一致。八个进程组的采样峰值均为 6396 MiB，预算为 7100 MiB，20 ms 采样可能漏掉短峰值。两个原生计划使用固定内存，未触发借用。该负载仅验证持续调度回归，未证明吞吐提高。

## 复核及重跑

在仓库根目录复核归档。

```sh
D=replays/evidence/agent-mix/shared-placement/sustained/fixed/loans
T=replays/benchmarks/native_stock
python -m replays.scheduler.cuda_pool_retirement "$D/pools.json"
python -m replays.scheduler.cuda_pool_retirement "$D/native.json"
python "$T/handoff_summary.py" "$D"/2026*.json.gz
```

实机运行需 CUDA 版 PyTorch 测试环境。BASE 和 CANDIDATE 指向上述两个 release 主机，CATALOG 使用[前缀复测](../prefix/README.md)中的双模型目录，两个 worker 均替换为上文版本并更新散列。QWEN 和 SMOL 指向原始模型目录。测试包仅用于回放，原生双模型服务独立运行。

```sh
out=$(mktemp -d)
python -m replays.scheduler.cuda_pool_retirement "$out/pools.json" --hosts "$BASE" "$CANDIDATE"
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
for seed in 20261225 20261226
do
  python "$T/sustained_openings.py" "$BASE" "$CANDIDATE" "$CATALOG" "$QWEN" "$SMOL" "$out/$seed.json" --fixed --seed "$seed"
  gzip "$out/$seed.json"
done
python "$T/handoff_summary.py" "$out"/2026*.json.gz
```


单独复测原生可调池时，设置 `CUDA_HOME` 并确保编译器能找到 nlohmann/json。测试要求单张可见 NVIDIA 卡。Python 只负责回放和校验。服务端使用原生主机和原生工作进程。协议测试包括错误域、非法额度、部分归还、固定计划拒绝以及恢复前的越界分配。

```sh
out=$(mktemp -d)
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/platform/native/include \
    -Isrc/plugins/devices/cuda/native/include -I"$CUDA_HOME/include" \
    tests/fixtures/native_pool/worker.cpp -L"$CUDA_HOME/lib64" \
    -lcudart_static -ldl -lrt -lpthread -o "$out/worker"
python -m tests.plugins.native_pool_protocol "$out/worker"
python -m tests.plugins.native_batch_protocol
python -m replays.scheduler.cuda_pool_retirement "$out/native.json" \
    --hosts "$BASE" "$CANDIDATE" --native-worker "$out/worker"
```
