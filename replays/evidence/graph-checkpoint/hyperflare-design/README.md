# Hyperflare 调度参考实验

2026-12-22，本机 CPU，独立进程。使用 NVIDIA/hyperflare-inference 的 b55f58a3。未运行 Helios、模型前向或 GPU 性能测试。项目构建和产品运行无需此仓库。

从 MuxRT 仓库根目录执行以下命令。REF 应指向上游固定提交的干净工作树。测试使用系统 Python 和 pytest，禁用第三方插件及测试缓存。

```bash
REF="$HOME/Desktop/infra/ref/hyperflare-inference"
D=replays/evidence/graph-checkpoint/hyperflare-design
(cd "$REF" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/python3 -Bm pytest -c /dev/null -p no:cacheprovider -q tests/test_scheduling_{sim,timing,continuation,utility,oracle}.py)
/usr/bin/python3 -IB "$D/packing.py" "$REF" | cmp - "$D/packing.json"
```

上游五个模块共 613 项通过。下面的独立实验调用上游 Python 模拟器的 candidates，对单个打包预填充图进行穷举对照。每个请求的待处理长度独立遍历 32 至 256，步长 32。四个请求等权，单请求上限 256，整批至少两个请求。每个请求在本步都可完成提示词，得分为提示词长度加 64。所有候选使用同一虚拟耗时。穷举时不固定首请求，不约束实际到达顺序。

| 总行数上限 | 可组批输入 | 未达到最大分数 | 未选择输入列表第一项 |
|---:|---:|---:|---:|
| 256 | 3440 | 120 | 1248 |
| 512 | 4096 | 264 | 581 |
| 768 | 4096 | 0 | 67 |

三种预算下，返回的批次全部可行，无合法组合时均未返回批次。第一项只表示输入下标，不等于真实队列最老的请求。结果不能证明饥饿、实际吞吐差距或 Rust 生产路径存在错误。详细输入和反例保存在 [packing.json](packing.json)。下游验证需要加入实时队首、资源、时间和完整输出约束。
