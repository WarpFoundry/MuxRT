# 固定离线回放定义与原生计算顺序

RTX 5060 Ti，2026-12-23，MuxRT c2f47300，AxonMill 本地 d5b459f。复用[对齐窗口验收](../aligned-service/)的源图选择、Qwen3.5-0.8B BF16 检查点和题集。未改正式工作者和发布要求，未重测服务性能。执行 bash recheck.sh 复核。

## 回放

在变更离线参考之前重新导出，与 [installed-trial](../installed-trial/graphs.sha256) 的三个导出文件摘要完全相同。AxonMill 已把递归参考改为独立的 64 行 FP32 三角求解，归一化前转换精度。使用 graph_trial --verify-source --preserve-local --screen-only，指定上轮 PT2 服务目录、ONNX 重复对照、56 份历史和 aligned 记录。三个环境运行同一 PT2。没有替换冻结选择。

- [Torch 2.14.0 cu130](modern.json) 与[移除 Transformers 后的同环境](standalone.json)均复现 384 个选择。除安装版本字段外报告一致。原始模型导出仍使用 Transformers。MuxRT 没有引入离线依赖。
- [Torch 2.8.0 cu128](legacy.json) 有 25 个选择不同。仍被拒绝。两个环境的其他差异包括 cuDNN 和 CUDA 版本，不能单独归因。
- 无 Transformers 的离线环境重新生成独立拓扑，题集、参考、两条入口的权重、配置和分词器摘要全部符合冻结清单。

## 原生候选

在独立源码副本应用同名 diff.gz，以 sm_120 和 cuBLAS 编译。使用 6e373a04 开发宿主副本替换 gated-blocks 工作者，运行 quality.sh --scores，按上轮相同图输入做正逆序对比。以正式安装包 PT2 为本地基准，AxonMill 筛查使用同轮重复对照与历史，按表中顺序运行 --interaction。见[逐项复核](joint.json)。

|计算路径|答对|漏历史与源图必保题|丢旧版正确题|
|---|---:|---:|---:|
|aligned 已安装版本|108|3|0|
|ordered 在有序扫描点积前缩放查询和键|103|6|6|
|mapped 调整整图 SiLU 求值和旋转频率计算顺序|104|6|4|
|math 同时启用两项|103|7|5|

math 与源图匹配数从 361 增至 366。使用本次构建的 SDK 示例执行 verify-topology.sh。[冻结拓扑](math-fixture.json) 88 个位置全部匹配，[额外输入](math-extra.json)的固定前缀重算差异从 4 降为 2，连续匹配从 342 增至 346。两组分别通过 66 和 264 次切分。尽管源图一致性改善，三个候选都丢失原本答对的题，均未采用。
