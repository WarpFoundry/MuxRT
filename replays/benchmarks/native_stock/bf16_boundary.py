"""Untimed, single-request probe of the compiled BF16 reference."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path

from staggered_panel import quality_rows, schedule_digest


def capture(model, folder):
    import vllm
    ids = quality_rows(model, quality_seed=408024)[1][7]["tokens"]
    os.environ["MUXRT_CACHE_FILE"] = str(folder/"attention")
    os.environ["MUXRT_PRODUCT_DIR"] = str(folder)
    if (folder/"attention").exists():
        raise ValueError("use an empty directory")
    engine = vllm.LLM(model=str(model), dtype="bfloat16", max_model_len=1024, max_num_seqs=4,
                      kv_cache_memory_bytes=448*2**20, block_size=16, enable_prefix_caching=False,
                      skip_tokenizer_init=True, worker_cls="reduction_worker.Boundaries")
    sample = vllm.SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False)

    def issue():
        reply, = engine.generate([{"prompt_token_ids": ids}], sample, use_tqdm=False)
        return list(reply.outputs[0].token_ids)

    before = issue()
    engine.collective_rpc("start_capture")
    after = issue()
    policy, = engine.collective_rpc("reduction_profile")
    if before != after or policy["bf16_reduced"] or not (folder/"11-y").exists():
        raise ValueError("invalid or incomplete trace")
    (folder/"receipt.json").write_text(json.dumps(dict(version=vllm.__version__, ids=schedule_digest(ids),
                                                      before=before, after=after, policy=policy))+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    capture(**vars(parser.parse_args()))
