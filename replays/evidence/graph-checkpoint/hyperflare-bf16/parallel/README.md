# 混合图并行与纯文本开发包

2026-12-22，RTX 5060 Ti，Qwen3.5-0.8B。[独立对照](../greedy/)与 MuxRT 均使用 BF16 权重与 KV、FP32 递归状态，单请求贪心，无剪枝、投机或前缀复用。[核对权重](package/weights.json)共 1,504,791,232 字节。

57be2ca9 在设备支持并发且满足投影条件时，允许递归计算与独立投影重叠。[开发工作者](branch/report.json)和 [5b8f5e48 文本开发包](package/report.json)分别运行 [run-paired.sh](../../../../benchmarks/decoder_panel/run-paired.sh)。两次的工作者指纹不同，分开统计。[归档摘要](archives.sha256)对应解压后使用的[程序及图指纹](package/sha256.txt)。[独立导出](exports.txt)和 AxonMill 7931509 [双图验证打包](bundle.json)的 PT2 序列化摘要不同，最终权重、配置和分词器逐字节一致。

下表仅列开发包。PT2、ONNX 各两轮，每档预热 2 条、实测 8 条，单位为毫秒，列出四轮中位数范围。

|输入|MuxRT 首 ID|Hyperflare 首 ID|MuxRT 后 15 步|Hyperflare 后 15 步|
|---:|---:|---:|---:|---:|
|16|5.41–5.84|9.73–10.03|61.01–61.06|62.36–62.57|
|128|7.34–7.40|15.67–15.93|61.16–61.26|62.55–62.64|
|512|19.15–19.61|16.79–17.20|61.90–61.98|62.65–62.77|

512 首 ID 同轮慢 2.24–2.41 ms，设备预填充 18.37–18.41 ms。双方各 105/384，保留源模型 103 道正确答案，漏对照 7127、7324、4774。两次验收均退出 1。并行前后的服务结果范围有重叠。

两种显存记录均单独重跑，双方生成 ID 均与计时首轮相同。[分配峰值](allocations.json)按 MEMORY2 活跃设备分配与 VMM 物理句柄分别统计。[进程采样峰值](residency.json)在对照启动后对每个入口各运行 30 条请求，期间用 nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits -lms 10 按缓存目录及对照程序路径分别筛选唯一 PID。工作者 1678 MiB，对照 1658 MiB。采样可能遗漏短峰值，不含对照启动。[双模型生命周期](lifecycle.json)在关闭对照服务后另测。
