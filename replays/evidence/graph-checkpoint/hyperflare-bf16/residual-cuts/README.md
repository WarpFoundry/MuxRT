# BF16 归约与残差回放

2026-12-22，RTX 5060 Ti，MuxRT 94d38a03，AxonMill 本地 f2f9359。沿用[历史复核](../history/)的题集、模型和 36 份对照记录，开发宿主为 6e373a04。执行 `bash check.sh` 从逐题记录复算差异、必保题数与各版漏题。仅测准确性，四版均未通过。

## 源图

对重新导出的 Torch Export 运行 AxonMill reduction_audit，依次传入 decoder.pt2、questions.json 和 ../graphs/reloaded.json。只改变参考端是否允许 BF16 矩阵乘用较低精度归约。允许时 384 个选择与原记录完全一致。禁用时 24 个选择改变，丢掉 7610、2399，新增 7677、11046，两边均答对 103 题，均有 37 道最高分并列。[逐题结果](audit.json)按题集原序排列。开关只代表许可，不能推断每次实际执行的算法。原基线保持不变。

## 观察到的中间状态

在干净源码用 sm_120、cuBLAS 和 MUXRT_CAPTURE_OPERANDS 构建。对[冻结拓扑](../../frozen-decoder/)使用默认路径，固定源图前缀，单步输入 128、133、259、512 行，另截取一个 513 行请求的前 512 行作控制。对历史漏题按 11275、7324、7677 顺序列出实验路径的单步记录。使用 AxonMill hybrid_replay 的 --program 绑定原图并核对权重，分别禁用、允许较低精度归约。合成图仅测禁用。

[回放](cuts.json)三组依次是合成图、真实图禁用、真实图允许。cuts 数组依次为各块输入残差和混合器后残差交回导出图执行到末尾的选择，null 表示末块裁剪后没有完整行。合成图 133、259 行分别在第 3 块混合器和第 1 块前馈段前后改变选择。真实图三个请求在多处边界改变选择，不能据此将误差归咎于单个节点。原始张量未入库。

## 原生执行计划

从同一干净源码独立构建。standard 应用 [branches.diff](branches.diff)，对多分支投影的非整块多行输入一次提交矩阵乘。branches 另加 --trial-prefill。permitted 只加 --trial-prefill 并在 bf16_gemm.cuh 中将 CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION 临时替换成 CUBLAS_DEFAULT_MATH。combined 在 permitted 上应用同一补丁。[二进制摘要](workers.sha256)中 base、real 为两种插桩路径。

分别执行 quality.sh 正逆序测试，再以 history/paired/pt2 为对照目录，按 history/history.sha256 顺序追加历史记录运行 AxonMill graph_trial --screen-only。[筛选](plans.json)要求保留 109 题。standard 答对 103 道漏 6 道，其余三版答对 108 道漏 3 道。permitted 与原实验版选择完全相同，combined 与 branches 选择完全相同。未变更产品路径，未启动新一轮服务计时。
