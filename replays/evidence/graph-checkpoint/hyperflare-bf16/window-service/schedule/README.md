# 对齐预填充图顺序与服务分数

2026-12-23，RTX 5060 Ti，沿用 [restart](../../restart/) 的独立 Hyperflare 0.7.8 贪心服务、同权重和单并发设置。每组新开进程，仅对服务注入该目录 launch.cpp，独占回环端口，停止并确认 flushed。用 peer-chunks.sh 去除长度过滤和外层重复，分别以五条超过 512 的请求循环 20 轮和完整 384 题正序拼接逆序为输入。运行 bash summarize.sh 服务日志 请求结果.json。按时间和关联 ID 聚合每图 48 次归一化网格，用每请求的计数器增量分段。此探针只适用于这个部署。

长请求单独运行均先 512 后 256。整套题中 4832、4896 各有一次顺序反转，恰好这两题分数改变，选择都未变。容量不能直接推算真实切分点，此结果只说明相关性。未用诊断运行替换历史服务数据。

MuxRT 9018ed11 干净源码以 SM120 和 --trial-prefill 重建工作者，配合 6e373a04 宿主直接导入同一份检查点，1024 上下文。执行 bash replays/benchmarks/decoder_panel/check-panel-windows.sh 宿主 部署目录 questions.json。检查实际缓存进度及三种上限下首 token 和分数，见 panel.json。此处只比较引擎自身，不评价时延或跨引擎准确率。
