# 独立长度测试

2026-12-23，RTX 5060 Ti，Qwen3.5-0.8B 原始 BF16 权重，使用 [0.2.0 本地包](../local-0.2.0/) 的宿主。三份工作者分别为安装包原版、regular、trial。后两份从 30eafc75 的干净源码构建，修改仅限临时目录，在 gated_norm 内将 g 乘 sigmoid(g) 换为 g 除以 1+expf(-g)，保持 FP32 求值。用 sm_120、cuBLAS 和 hybrid-cuda/build.sh 构建，trial 另加 --trial-prefill，同时影响递归分块、旋转位置编码和注意力计划。各自安装到独立前缀。未替换发布包。

## 无标签输入

按 recheck.sh 中的生成器构造 384 个请求，16 的整倍数和少一行的长度各 192 条。按原版、regular、trial、trial、regular、原版顺序启动六个工作进程。每次先重复前三条预热，再通过 stream --reuse 逐条生成单个 ID，开启 trace 和 MUXRT_MEASURE_WORKER_STEPS，按提交顺序记录各请求预填充设备纳秒数及生成 ID。运行 bash recheck.sh 可重建输入、核对摘要并复算统计。

三种工作者各自重复时 ID 稳定。trial 相比原版有 8 个 ID 改变。非整块 207–255 行设备中位数从 21.45–21.56 ms 降到 20.36–20.37 ms，463–511 行从 28.81–28.91 ms 升到 29.42–29.44 ms。此项只看设备时间，不替代服务验收。合成输入不用于计算准确率。

## 有标签复核

使用 quality.sh --scores 在两份临时安装上执行正逆序请求。AxonMill 0f008ac 的 graph_trial --screen-only --coverage-tile 16 使用 local-0.2.0 的 PT2 对照、ONNX 重复对照、全部 60 份历史及原始导出图预测。见 [screen.json](screen.json)。regular 答对 104 题，trial 答对 106 题，分别丢失 5、3 道必保题。两者均未通过，保留原安装包。没有用题目答案决定长度分界。
