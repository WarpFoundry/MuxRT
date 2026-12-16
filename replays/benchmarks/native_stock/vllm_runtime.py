"""Capture the resolved engine settings used by the benchmark process."""


def bf16_kv_bytes(config, slots):
    """Budget one 1024-position BF16 key and value cache per slot."""
    dim = config.get("head_dim", config["hidden_size"] // config["num_attention_heads"])
    return slots * 1024 * 4 * config["num_hidden_layers"] * config["num_key_value_heads"] * dim


def reduction_argument(parser):
    parser.add_argument("--vllm-bf16-reduction",choices=("observe","full"),
                        help="read worker matmul policy or also disable reduced BF16 reductions")


def check_reduction(parser,args):
    if args.vllm_bf16_reduction and (args.engine!="vllm" or not args.vllm_block_size
                                     or args.vllm_dtype=="float16"):
        parser.error("reduction audit requires vLLM BF16 and an explicit KV page size")


def engine_options(block_size, reduction):
    options = {"block_size":int(block_size)} if block_size is not None else {}
    if reduction:
        options["worker_cls"] = "reduction_worker."+{"observe":"Observe","full":"Full"}[reduction]
    return options


def runtime_settings(llm, params, reduction=None):
    from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
    cfg = llm.llm_engine.vllm_config
    m, c, parallel = cfg.model_config, cfg.cache_config, cfg.parallel_config
    extra = {}
    if reduction:
        profile, = llm.collective_rpc("reduction_profile")
        if reduction=="full" and profile["bf16_reduced"] is not False:
            raise RuntimeError("worker did not disable reduced BF16 reductions")
        extra["reduction"] = profile
    return dict(**extra,dtype=str(m.dtype), head_dtype=str(m.head_dtype or m.dtype),
                kv_dtype=str(kv_cache_dtype_str_to_dtype(c.cache_dtype, m)),
                kv_bytes=c.kv_cache_memory_bytes, block_size=c.block_size,
                blocks=c.num_gpu_blocks, prefix=c.enable_prefix_caching,
                speculative=cfg.speculative_config is not None,
                quantization=m.quantization, max_len=m.max_model_len,
                sequences=cfg.scheduler_config.max_num_seqs,
                tp=parallel.tensor_parallel_size, pp=parallel.pipeline_parallel_size,
                dp=parallel.data_parallel_size, temperature=params.temperature,
                ignore_eos=params.ignore_eos, max_tokens=params.max_tokens)
