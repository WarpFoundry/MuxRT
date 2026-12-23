# 分组线性注意力跨规模复核

RTX 5060 Ti，CUDA 13，使用 6f6e1038 加 361eba4c 的原生工作者变更构建默认多架构 decoder-only 包。使用本机 [Qwen3.5-4B 输入](input.sha256)，BF16 权重与 KV、FP32 递归状态。调用 chat 直接生成中文。此处只验证功能与回归，未在该模型上同 Hyperflare 比较。

16 个查询头和 16 个键头分别供相邻的 32 个值头使用。每行原始投影含 8192 个元素，卷积之后的扫描输入含 12288 个元素。[两槽部署](layout.json)每层每槽的卷积历史为 49152 字节，未完成的 16 行窗口单独保留 393216 字节和 8192 字节控制量。等头数时省略扩展。

- [CUDA 测试](tile.log)检查 2、3、4 倍分组与显式重复逐位相同。AxonMill 本地 cc9d36f 通过 21 项 hybrid 测试。执行 hybrid_bundle，校验 [PT2 和 ONNX](graphs.json) 生成的计划和所有参数字节，再交付单份制品。对制品运行 check-graphs.sh 的无效配置部分，6 个修改均被拒绝。
- 使用原始模型目录导入两个槽位、上下文 1024，以 [30 条输入](../hyperflare-baseline/samples.json) 为来源执行 extensions/hybrid-cuda 下的 check-fragments.sh 和 check-windows.sh。[双槽反向复用](fragments.json) 16 次与单独运行一致，[窗口切分](windows.json) 175 次与完整窗口的 ID 和分数均一致。
- 分别对原始模型和 AxonMill 复核后的制品运行 decoder_panel/trace.sh，比较 30 条各 16 步的贪心输出。两个文件[摘要](traces.sha256)相同，保留一份[生成记录](trace.json)。这是同一引擎两种加载方式的比较，未证明与外部引擎等价。
- 使用 decoder_panel/quality.sh --scores 和同一带答案的 MMLU-Pro 子集，正序和逆序分别生成首个 token。Qwen3.5-0.8B 的[384 个选择及分数](small.json)均与[改动前](../hyperflare-bf16/multiarch-service/bundle/paired/pt2/quality.json)的本地结果一致，答对 108 题。
- Qwen3.5-4B [答对 185/384](quality.json)，无无效选项，两种顺序逐题 ID 和分数一致。不同模型的得分不能说明引擎精度优劣。
