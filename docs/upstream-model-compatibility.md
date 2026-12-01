# Reusing upstream weights and operators

This review follows the Qwen3.5 text path at the upstream versions corresponding to the local comparison images. It distinguishes a callable operator from the execution context required by an entire model.

| Source | Model and state dependencies | Integration point |
| --- | --- | --- |
| vLLM 0.17.1 | The architecture registry resolves the class. The loader initializes the model with vLLM configuration. Qwen3.5 maps checkpoint tensors into fused QKV, gate/up and recurrent projections. Its layer construction uses vLLM parallel layers. The forward context includes attention metadata and slot mappings. | Read supported checkpoints in an external model package. Wrap selected tensor operators against a pinned extension. See the [Qwen3.5 implementation](https://github.com/vllm-project/vllm/blob/95c0f928cdeeaa21c4906e73cee6a156e1b3b995/vllm/model_executor/models/qwen3_5.py#L364), [forward context](https://github.com/vllm-project/vllm/blob/95c0f928cdeeaa21c4906e73cee6a156e1b3b995/vllm/forward_context.py#L191) and [RMSNorm binding](https://github.com/vllm-project/vllm/blob/95c0f928cdeeaa21c4906e73cee6a156e1b3b995/vllm/_custom_ops.py#L330). |
| SGLang 0.5.10 | The Qwen3.5 model selects recurrent or full-attention layers. The forward batch carries request-pool indices, output cache locations and an attention backend. RadixAttention dispatches to that backend. | Call standalone sgl-kernel operations from a model worker. A stateful attention adapter also needs compatible page or recurrent-state views and batch metadata. See [Qwen3.5](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/models/qwen3_5.py#L877), [ForwardBatch](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/model_executor/forward_batch_info.py#L284) and [backend dispatch](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/layers/radix_attention.py#L127). |
| llama.cpp b12723 | The Qwen3.5 builder constructs a GGML graph and takes separate recurrent and attention views from its hybrid memory input. Full token processing through libllama uses its model context and memory. | Use GGUF metadata and tensors in an external loader. Implement the model forward in its MuxRT package and use selected GGML graph operations via a native binding. See [Qwen3.5 graph](https://github.com/ggml-org/llama.cpp/blob/abca6920035ed77c1d80eaf23d066e9d3a7c5b23/src/models/qwen35.cpp#L145), [GGUF reader](https://github.com/ggml-org/llama.cpp/blob/abca6920035ed77c1d80eaf23d066e9d3a7c5b23/ggml/include/gguf.h#L84) and [GGML backend](https://github.com/ggml-org/llama.cpp/blob/abca6920035ed77c1d80eaf23d066e9d3a7c5b23/ggml/include/ggml-backend.h#L109). |

## Operator probe

Three temporary model packages or package environments exposed a single RMSNorm task through the usual catalog and `muxrt run` path. Each run used the respective local comparison image with networking disabled. The input contained 256 values, with element i equal to ((i mod 13) - 6) / 4. The scale was one and epsilon was 1e-6. The reference used Python double precision.

| Binding reached from the MuxRT worker | Device and input precision | Maximum absolute error |
| --- | --- | ---: |
| vLLM `_custom_ops.rms_norm` | RTX 5060 Ti, FP16 | 0.0003046873 |
| SGLang `torch.ops.sgl_kernel.rmsnorm.default` | RTX 5060 Ti, FP16 | 0.0003046873 |
| GGML `ggml_rms_norm` and `ggml_backend_graph_compute` | CPU, FP32 | 0.00000001751 |

The GPU probes used elastic comparison plans. Full-model loading, generation parity, throughput and fixed-memory admission require separate tests. The CPU probe exercised only GGML arithmetic.

## Proposed package behavior

An external catalog adapter can recognize a raw directory by architecture, quantization metadata and supported tensor shapes. The package owns the forward pass, checkpoint mapping and choice of kernel for each supported target. Pin the kernel dependency and validate packed layouts, dtype, device capability and any workspace requirements before accepting a plan. Treat paged attention and recurrent state as separate contracts. Keep session lifetime, batching, memory admission and cancellation under MuxRT control.

For a first model-level trial, select one known checkpoint, reuse its existing MuxRT forward and change one operator. Compare next-token probabilities, generated tokens and peak memory at configured batch and context limits. Expand the supported combinations after that check.
