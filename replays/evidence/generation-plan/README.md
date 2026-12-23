# BF16 分页生成计划的外部对照

在 RTX 5060 Ti、驱动 595.112.07 上比较 MuxRT、vLLM 0.35.0 和 SGLang 1.0.0。使用同一份 Qwen3-0.6B 与 tokenizer，权重 SHA-256 为 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。配置为单卡、未剪枝、无量化或投机解码、BF16 权重和 KV、关闭 BF16 低精度归约、贪心采样。上下文 1024，四个会话，KV 页长 16。MuxRT 未开启前缀复用，两个对照引擎关闭前缀缓存。

测量复用 [client_burst.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/client_burst.py) 的相同 JSON 行客户端。在初始化和一次预热后，每批并发四个请求，八批共 32 道确定答案题。交替运行单输出和 64 token 流式请求。先运行两个外部引擎，再运行两次 MuxRT，最后按相反顺序运行两个外部引擎。两组对照共用同一对 MuxRT 测量。表内斜线依次列出对照先跑和 MuxRT 先跑的结果。

| 预算 MiB | 引擎与布局 | 首 token 阶段输入 tok/s | 流式解码 tok/s | 端到端输出 tok/s | 峰值 MiB |
|---|---|---:|---:|---:|---:|
| 6144 | MuxRT resident，row-cache-28 | 27505 / 28438 | 1129.5 / 1134.4 | 1114 / 1119 | 2542 / 2542 |
| 6144 | vLLM | 13772 / 14396 | 1050.0 / 1046.0 | 1023 / 1009 | 2022 / 2022 |
| 6144 | SGLang | 16126 / 14334 | 1080.0 / 1079.7 | 1048 / 1041 | 2884 / 2864 |
| 2060 | MuxRT single-copy | 20738 / 20466 | 1133.4 / 1131.2 | 1108 / 1105 | 1742 / 1742 |
| 2060 | vLLM | 14754 / 15529 | 1050.8 / 1048.0 | 1020 / 1015 | 2022 / 2022 |

首 token 阶段以单输出请求中每批最晚完成时间计算，包含首 token 采样、服务与通信开销。流式解码窗口从本批所有请求都收到首 token 起算，剔除提前到达的后续 token。所有流式请求均逐 token 返回，因此本次结果不受预算内连续解码影响。峰值为进程组每 20 ms 采样的 GPU 占用，可能漏掉短时分配。预算约束 MuxRT 的计划选择，外部引擎按采样峰值核验。2060 MiB 是首轮后选取的紧预算探测点，SGLang 的首轮峰值超过该预算，未在该档测试。

全部运行都答对相同的 17/32 题。三方在首个 EOS 前生成的 token 完全一致。为测量固定长度，客户端忽略 EOS，包含 EOS 后的完整序列在各组中有 10 至 16 行不同。两档 MuxRT 的 32 行完整序列一致。该面板只覆盖短提示的复制、计数、排序与加法。

**未通过完整性能门槛。** 两档的输入与解码吞吐均领先。解码相对 vLLM 提升 7.58% 至 8.45%，相对 SGLang 提升 4.59% 至 5.07%，未达 15%。宽预算时比 vLLM 多用 520 MiB，紧预算时少用 280 MiB。降低显存占用的代价集中在首 token 阶段。

## 核验已记录数据

在仓库根目录运行。需要原检查点、同一 GPU 和驱动、Python 3.12 及 tokenizers。每份压缩记录包含检查点与设备指纹、运行配置、请求时钟、token ID 和显存采样摘要。原生记录还包含工作进程摘要、计划与 KV 布局。

```bash
rp=replays/benchmarks/native_stock
ev=replays/evidence/generation-plan
model=$HOME/models/Qwen3-0.6B
opts=(--isolate-first --check-order --require-generation-plan --sequence-profile extensions/dense-cuda/qk-norm/plugin.json)
python "$rp/check_client_burst.py" "$ev/target" "$model" bf16 "${opts[@]}" --budget-mib 6144
python "$rp/check_client_burst.py" "$ev/target" "$model" bf16 "${opts[@]}" --budget-mib 6144 --sglang
python "$rp/check_client_burst.py" "$ev/tight" "$model" bf16 "${opts[@]}" --budget-mib 2060
```

以上核验吞吐均有提升且无答对题目丢失。当时的 `--engine-target` 要求输入至少提高 10%、解码至少提高 15%、显存峰值不高于对照，三次均退出 1。当前吞吐门槛为持平，显存和质量要求仍有效。

## 重新测量

宿主源码 `f5682cbd`，插件源码 `e3c0c92c`，二者之间只有回放与文档变化。在干净源码树编译，使用 CUDA 13、cuBLAS 13。设置 `MUXRT_CUBLAS_ROOT` 和库搜索路径。各引擎用独立的测试环境，按上文顺序串行运行，避免同时占用 GPU。

```bash
cargo build --locked --release -p muxrt --features native-chat --bin muxrt
export MUXRT_MODEL_PLUGINS=$(mktemp -d)
mkdir "$MUXRT_MODEL_PLUGINS/qk-norm"
cp extensions/dense-cuda/qk-norm/plugin.json "$MUXRT_MODEL_PLUGINS/qk-norm/"
nvcc -std=c++17 --default-stream per-thread -O3 -arch=sm_120 --cudart static \
  -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
  -Isrc/plugins/devices/cuda/native/include extensions/dense-cuda/worker.cu \
  -DMUXRT_DENSE_CUBLAS -I"$MUXRT_CUBLAS_ROOT/include" -ldl -o "$MUXRT_MODEL_PLUGINS/qk-norm/worker"
python "$rp/client_burst.py" "$model" bf16-muxrt.json --binary target/release/muxrt \
  --isolate-first --sequence-profile extensions/dense-cuda/qk-norm/plugin.json --width 4 --budget-mib 6144
```

vLLM 删除 `--binary target/release/muxrt`，SGLang 将其替换成 `--sglang`。输出文件分别使用 `bf16-vllm.json`、`bf16-sglang.json`，反序时将所有文件名前缀换成 `bf16-reverse-`。紧预算组在另一目录将预算改为 2060，运行 vLLM、MuxRT、MuxRT、vLLM。
