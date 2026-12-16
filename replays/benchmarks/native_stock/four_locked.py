"""Control MLP down tactics at fixed dispatch geometry over full answers."""
from argparse import ArgumentParser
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


WIDTHS = (4, 1, 2, 3)


def dispatches(group, first):
    lengths = [len(ids) for ids, _ in group]
    if len(group) != 4 or first not in WIDTHS or any(n != 64 for _, n in group):
        raise ValueError("expected four requests with 64 outputs")
    if first == 4:
        return [lengths] + [[1]*4]*63
    return [lengths[:first], [1]*first + lengths[first:]] + [[1]*4]*62 + [[1]*(4-first)]


def run(model, waves=False):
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
            for first in (WIDTHS if waves else (4,)):
                if first == 4:
                    replies = llm.generate(prompts, params, use_tqdm=False)
                else:
                    llm.enqueue(prompts[:first], params, use_tqdm=False)
                    if any(r.finished for r in llm.llm_engine.step()):
                        raise ValueError("request completed before second wave")
                    llm.enqueue(prompts[first:], params, use_tqdm=False)
                    replies = llm.wait_for_completion(use_tqdm=False)
                    # enqueue may return internal IDs with randomized suffixes.
                    by_prompt = {tuple(r.prompt_token_ids): r for r in replies}
                    if len(by_prompt) != 4 or len(replies) != 4:
                        raise ValueError("missing or duplicate prompts")
                    replies = [by_prompt[tuple(tokens)] for tokens, _ in group]
                steps, = llm.collective_rpc("take_dispatches")
                if steps != dispatches(group, first):
                    raise ValueError(("unexpected dispatch", steps[:3], len(steps)))
                trials.append(dict(steps=steps, tokens=[list(r.outputs[0].token_ids) for r in replies]))
        print("finished", seed, len(trials), flush=True)
        result["panels"][seed] = dict(schedule=schedule_digest(panel), trials=trials)
    return result


def replay(model, source, output, waves=False):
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
        command = [sys.executable, __file__, model, source, output, arm]
        if waves:
            command.append("--waves")
        subprocess.run(command, env=env, check=True)
        if choices(dest) != expected:
            raise ValueError("changed tactics")
        path = output/(arm+".json")
        tactics = [[*shape, value] for shape, (_, value) in sorted(expected.items())]
        path.write_text(json.dumps(dict(json.loads(path.read_text()), tactics=tactics))+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("model", "source", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("arm", choices=("control", "down"), nargs="?")
    parser.add_argument("--waves", action="store_true",
                        help="test the full burst and every two-wave arrival boundary")
    args = parser.parse_args()
    if args.arm is None:
        replay(args.model, args.source, args.output.resolve(), args.waves)
    else:
        if os.getenv("FLASHINFER_AUTOTUNE_CACHE_DIR") != str(args.output/args.arm):
            parser.error("expected isolated cache")
        result = run(args.model, args.waves)
        (args.output/(args.arm+".json")).write_text(json.dumps(result))
