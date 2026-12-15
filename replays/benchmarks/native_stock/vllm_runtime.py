"""Capture the resolved engine settings used by the benchmark process."""


def runtime_settings(llm, params):
    from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
    cfg = llm.llm_engine.vllm_config
    m, c, parallel = cfg.model_config, cfg.cache_config, cfg.parallel_config
    return dict(dtype=str(m.dtype), head_dtype=str(m.head_dtype or m.dtype),
                kv_dtype=str(kv_cache_dtype_str_to_dtype(c.cache_dtype, m)),
                kv_bytes=c.kv_cache_memory_bytes, block_size=c.block_size,
                blocks=c.num_gpu_blocks, prefix=c.enable_prefix_caching,
                speculative=cfg.speculative_config is not None,
                quantization=m.quantization, max_len=m.max_model_len,
                sequences=cfg.scheduler_config.max_num_seqs,
                tp=parallel.tensor_parallel_size, pp=parallel.pipeline_parallel_size,
                dp=parallel.data_parallel_size, temperature=params.temperature,
                ignore_eos=params.ignore_eos, max_tokens=params.max_tokens)
