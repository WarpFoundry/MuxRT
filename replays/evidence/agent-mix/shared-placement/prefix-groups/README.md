# 同一批中部分请求共享前缀

CUDA 后端 `6b712d84` 在已有三路或四路 BF16 首批执行路径中选择一组请求。只比较首次进入执行器、完全由 token 决定输入的请求。每个候选来源与其后请求逐 token 比较，保留各自的最后一个查询，选择省去查询数最多的一组，至少省去 32 个查询才启用。单轮只使用一个来源和一个前缀长度。没有跨批次缓存。

执行器保留请求顺序及各自的 KV 页。页号和位置由各会话提供，CUDA 仅在本次前向使用压缩后的查询偏移。每层将公共部分写入相应会话的私有页。需要中断时，从选中的来源恢复各自的完整残差。向调度器提交的工作量仍按原请求计算。

## 同卡对照

RTX 5060 Ti，CUDA 13.0，宿主 `fad8f240`，旧工作进程 `48297127`。两份原始 BF16 权重和 BF16 KV，四槽位，完整归约，贪心生成。固定 7100 MiB 双实例部署，仅替换工作进程。每次重启依次测两个模型。每批四个合成提示，长度依次为 122、117、120、124，共 483 个输入 token。共享部分长度为 96。每轮轮换四种输入顺序，每种预热一次后取八次的中位数。每次计时从客户端写入批次到收齐四条单 token 回复，包含传输和轨迹记录。

|模型|版本|无共享 ms|全部共享 ms|后三条共享 ms|第二和第四条共享 ms|
|---|---|---:|---:|---:|---:|
|Qwen3-0.6B|旧|12.498|7.188|12.314|12.356|
|Qwen3-0.6B|新|11.965|6.802|8.472|10.243|
|Qwen3-0.6B|新|12.537|7.413|8.976|10.531|
|Qwen3-0.6B|旧|12.361|7.14|12.37|12.473|
|SmolLM2-1.7B-Instruct|旧|37.141|19.013|37.168|37.08|
|SmolLM2-1.7B-Instruct|新|36.795|18.684|24.196|30.369|
|SmolLM2-1.7B-Instruct|新|37.157|18.909|24.167|30.668|
|SmolLM2-1.7B-Instruct|旧|37.2|18.784|37.134|37.08|

按相邻新旧版本配对，后三条共享时查询数从 483 减至 291，延迟下降 27.4% 至 34.9%。第二和第四条共享时查询数减至 387，延迟下降 15.6% 至 18.1%。无共享和全部共享时查询数不变，对照延迟有升有降。六次启动的进程组显存峰值均为 6396 MiB，20 ms 采样可能遗漏瞬时峰值。

四次常规运行另对各输入形式核验 16 token 生成。最后两次重启设置 5 ms 时间片，分别用旧版和新版测试两种部分共享情况，检查四路同时中断、每路单独继续到首 token、提交的原始长度和后续 KV 长度。所有对应输出逐 token 一致。时间片用于触发中断，未验证硬时限。这些合成输入仅用于内部性能和回归测试，不能证明解码加速、任务准确率或外部引擎达标。

## 复现

在原生对照环境中使用相同固定池部署，模型顺序为 Qwen3-0.6B、SmolLM2-1.7B-Instruct，支持四路首次合批及 128 token 输入上限。HOST、CATALOG、OLD、NEW 分别为宿主、部署、旧版和新版 CUDA 工作进程的路径。最后一条可单独核验归档。

```sh
export MUXRT_POLICY=interactive MUXRT_COOPERATIVE_YIELD=1
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
unset MUXRT_MEASURE_WORKER_STEPS
T=replays/benchmarks/native_stock
d=replays/evidence/agent-mix/shared-placement/prefix-groups
python -m tests.plugins.native_paged_attention
python "$T/prefix_groups.py" "$(mktemp -d)/paired.gz" --run "$HOST" "$CATALOG" "$OLD" "$NEW"
python "$T/prefix_groups.py" "$d/paired.json.gz"
```
