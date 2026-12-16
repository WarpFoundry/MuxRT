"""Control MLP down tactics at fixed dispatch geometry over full answers."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from four_sites import choices
from four_split import PANELS
from staggered_panel import four_panel, identity, schedule_digest
from vllm_runtime import runtime_settings


def run(model):
    import vllm
    llm = vllm.LLM(model=str(model), dtype="bfloat16", max_model_len=1024, max_num_seqs=4,
                   max_num_batched_tokens=2048, enable_chunked_prefill=True,
                   block_size=16, kv_cache_memory_bytes=603979776, enable_prefix_caching=False,
                   skip_tokenizer_init=True, worker_cls="reduction_worker.Dispatch")
    params = vllm.SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, detokenize=False)
    result = dict(identity(model), version=vllm.__version__, panels={},
                  runtime=runtime_settings(llm, params, "observe"),
                  autotune=llm.llm_engine.vllm_config.kernel_config.enable_flashinfer_autotune,
                  cap=llm.llm_engine.vllm_config.scheduler_config.max_num_batched_tokens)
    llm.collective_rpc("take_dispatches")
    for seed in PANELS:
        panel = four_panel(model, seed)
        trials = []
        for group in panel:
            prompts = [dict(prompt_token_ids=ids) for ids, _ in group]
            replies = llm.generate(prompts, params, use_tqdm=False)
            steps, = llm.collective_rpc("take_dispatches")
            if steps != [[len(ids) for ids, _ in group]] + [[1]*4]*63:
                raise ValueError(("unexpected dispatch", steps[:3], len(steps)))
            trials.append(dict(steps=steps, tokens=[list(r.outputs[0].token_ids) for r in replies]))
        result["panels"][seed] = dict(schedule=schedule_digest(panel), trials=trials)
    return result


def replay(model, source, output):
    output.mkdir(parents=True)
    control = source/"cache-control"
    restricted = source/"cache-restricted"
    original, alt = choices(control), choices(restricted)
    if original.keys() != alt.keys():
        raise ValueError("different cache keys")
    for arm in ("control", "down"):
        dest = output/arm
        shutil.copytree(control, dest)
        if arm == "down":
            for shape, (path, old) in original.items():
                if shape[1:] == (4864, 2560) and old != alt[shape][1]:
                    shutil.copyfile(restricted/alt[shape][0], dest/path)
        expected = choices(dest)
        env = dict(os.environ, FLASHINFER_AUTOTUNE_CACHE_DIR=str(dest),
                   FLASHINFER_FP4_GEMM_DISABLE_STREAM_K="0", VLLM_ENABLE_V1_MULTIPROCESSING="0")
        subprocess.run([sys.executable, __file__, model, source, output, arm], env=env, check=True)
        if choices(dest) != expected:
            raise ValueError("changed tactics")
        path = output/(arm+".json")
        tactics = [[*shape, value] for shape, (_, value) in sorted(expected.items())]
        path.write_text(json.dumps(dict(json.loads(path.read_text()), tactics=tactics))+"\n")


if __name__ == "__main__":
    model, source, output = map(Path, sys.argv[1:4])
    if len(sys.argv) == 4:
        replay(model, source, output.resolve())
    else:
        arm = sys.argv[4]
        if arm not in ("control", "down") or os.getenv("FLASHINFER_AUTOTUNE_CACHE_DIR") != str(output/arm):
            raise ValueError("expected isolated cache")
        (output/(arm+".json")).write_text(json.dumps(run(model)))
