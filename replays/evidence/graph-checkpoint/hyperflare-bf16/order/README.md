# 导入顺序与运行顺序

2026-12-22，RTX 5060 Ti，MuxRT 2ad8fed5，AxonMill 99ed4ea。沿用[历史复核](../history/)的 BF16 模型、分词器及贪心配置。此次只验证功能。执行 `bash recheck.sh` 检查采样顺序、启动轨迹和历史漏题。

## 独立投影

从原始检查点重新导出。每个递归和注意力块中，Torch Export 将最后一个独立投影移到首个之前，ONNX 将首个移到最后。两种格式各重排 24 组，保留消费者的输入槽。AxonMill 离线编译器按依赖关系恢复计划，拒绝未知边、前向引用、环、重复生产者及不可达节点。[两份图摘要](graph-hashes)均不同于历史复核，编译后的配置、权重和分词器与原制品逐字节相同。

使用 6e373a04 开发宿主和本轮 fused 实验工作者对两份重排图制品运行 trace.sh 和 quality.sh。[两入口摘要](replay.sha256)一致。480 个生成位置及分数与上一轮安装包 PT2 首轮相同，384 题正逆序与未重排图相同。这是已支持算子的等价调度，未覆盖新的算子语义或任意拓扑。

## 全图乘加收缩

在干净源码下用 sm_120 和 cuBLAS 构建 hybrid-cuda。scalar、strict 为默认递归，fused、nodes 使用 --trial-prefill。scalar 和 fused 设置 NVCC_APPEND_FLAGS=--fmad=true，另两版为 --fmad=false。对每版运行 quality.sh 后，将上一轮 history/paired/pt2 作为参考，以 history/history.sha256 的 36 份记录为历史输入，运行 AxonMill graph_trial --screen-only --interaction scalar strict fused nodes。

[四版结果](plans.json)依次答对 105、103、108、105 题，漏必保题 5、6、3、4 道。关闭乘加收缩未通过筛选，未启用。复核脚本用覆盖两种对照选择的历史记录和源图复算。

## 对照运行图

同一独立 Hyperflare 进程用[启动探针](../restart/launch.cpp)采集。按 peer-chunks.sh 协议对全量输入原序、逆序、按长度稳定升序及其逆序各运行一次，分别记录原序组和长度组。按[启动时间](../restart/)提取短卷积记录。图 2 和 8 分别对应 16×48 和 8×48 网格。每次预填充均有 18 条短卷积记录，关联 ID 唯一，进程正常退出并刷出记录。

1536 个请求对应 1556 次预填充。4679、4691、4832、4900 这 4 条输入观察到两种图顺序，恰好这 4 条的对数概率变化。相同输入且图顺序相同时，未观察到分数变化。所有选择相同。此次没有复现 4896 的两种顺序。图 ID 不确定实际分割位置，结果只能说明相关性。未改正式面板、验收顺序或一致性要求。
