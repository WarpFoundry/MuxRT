# BF16 固定并发构建验证

2026-12-21，RTX 5060 Ti，MuxRT 5ae19fe3。两组均使用 AxonMill 的 decoder-v1，公共参数如下。

```sh
--capacity 128 --prefill-rows 16 --max-sessions 4 --max-session-mib 1024 --measure-widths 2 4
```

- smol 使用 SmolLM2-135M-Instruct 预导出的 ONNX 和 Torch 图，容量 128 在导出时指定。构建时使用 --graph 和 --peer-graph，使用 0dd2cba 提交前的工具，尚未增加 Python 调用参数检查。
- qwen 使用 Qwen3-0.6B，AxonMill 0dd2cba 从 --checkpoint 导出，增加 --audit-weights 和 --text。两份部署用原生 generate 生成相同的 12 个 token。

对 ONNX 主包做宽度计时。两组均选择 4。用选中策略分别对两个导入结果执行 MuxRT --select 和 run。
replay.json 按 width-report.json 中 trials 的顺序保存每次实际输出摘要，均与对应 output_sha256 相同。
两组可在各自目录离线复算。

```sh
axonmill select-decoder-width-v1 width-report.json --max-session-mib 1024 | diff width-policy.json -
```

短请求整批耗时相对同容量宽度 1 的结果不能替代外部基准或任务准确率。
