"""Compare resumable Qwen prefill with its bundled whole forward on real weights."""

import argparse
import gzip
import json
import sys
from pathlib import Path
from time import perf_counter
import weakref

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from runtime.extension import load_module


def replay(package, panel):
    manifest = json.loads((package / "muxrt_model.json").read_text())
    target, = (t for t in manifest["targets"]["cuda"] if t["profile"] == "mtp-draft-int8")
    context = dict(root=package, plan=dict(context=target["context"]))
    worker = load_module(package / "model.py").build(context)
    provider = load_module(package / "qwen_prefill_worker.py")
    runner = provider.bind(worker, context, target["speculative_decoding"]["options"])
    unbound = runner.open("rsi-generate", dict(input_ids=[[1, 2]], output_tokens=1))
    assert "output" in runner.step_with_budget(unbound, 0)
    runner.bind_stages({"prefill": {"forward": "qwen35.layer-turn"}})
    with gzip.open(panel, "rt") as stream:
        ids = json.loads(next(stream))["input_ids"][0]
    cases = [
        ("one-token", "rsi-generate", dict(input_ids=[[ids[0]]], output_tokens=1)),
        ("panel", "rsi-generate", dict(input_ids=[ids], output_tokens=32)),
        ("long", "rsi-generate", dict(input_ids=[(ids * 512)[:512]], output_tokens=8)),
        ("chat", "chat", dict(messages=[dict(role="user", content="Name one planet.")], max_tokens=8)),
        ("chat-one", "chat", dict(messages=[dict(role="user", content="Repeat: blue")], max_tokens=1)),
    ]
    results = {}
    for label, task, data in cases:
        pair = {}
        for arm in ("whole", "sliced"):
            state = runner.open(task, data)
            yields = 0
            def advance():
                if arm == "whole":
                    return provider.Decoder.step_with_budget(runner, state, None)
                return runner.step_with_budget(state, 0)
            reply = advance()
            while not state.generated:
                assert reply["phase"] == "prefill_layers"
                yields += 1
                reply = advance()
            if arm == "sliced":
                assert yields == (runner.body.config.num_hidden_layers - 1) // runner.group
            tensors = {"hidden": state.verified_hidden, "shifted": state.shifted}
            for idx, layer in enumerate(state.cache.layers):
                for name in ("keys", "values", "conv_states", "recurrent_states"):
                    tensor = getattr(layer, name, None)
                    if isinstance(tensor, torch.Tensor):
                        tensors[f"{idx}.{name}"] = tensor
            if arm == "whole":
                expected = {k: v.detach().cpu().clone() for k, v in tensors.items()}
            else:
                assert tensors.keys() == expected.keys()
                for key, tensor in tensors.items():
                    assert torch.equal(tensor.cpu(), expected[key]), (label, key)
            while "output" not in reply:
                reply = advance()
            output = {k: v for k, v in reply["output"].items()
                      if k not in ("prefill_s", "decode_s", "slice_rounds", "slice_ms")}
            pair[arm] = output
        assert pair["whole"] == pair["sliced"], label
        results[label] = dict(input_tokens=state.lengths[0], prefill_yields=yields,
                              identical_tensors=len(expected), output=output)
    state = runner.open("rsi-generate", cases[1][2])
    assert runner.step_with_budget(state, 0)["phase"] == "prefill_layers"
    ref = weakref.ref(state.prefill_cursor.hidden)
    del state
    assert ref() is None
    # Both paths use the same resident decoder. Alternate to limit time-order bias.
    timings = {"whole": [], "sliced": []}
    for arm in ("whole", "sliced", "sliced", "whole") * 6:
        state = runner.open("rsi-generate", cases[1][2])
        started = perf_counter()
        if arm == "whole":
            provider.Decoder.step_with_budget(runner, state, None)
        else:
            runner.step_with_budget(state, None)
        timings[arm].append(1000 * (perf_counter() - started))
    return dict(cases=results, unbound_single_turn=True, released_cancelled_hidden=True, solo_prefill_ms=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "panel", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.package, args.panel), indent=2) + "\n")
