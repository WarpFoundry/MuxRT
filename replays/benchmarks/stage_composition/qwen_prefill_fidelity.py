"""Compare resumable Qwen prefill with its bundled whole forward on real weights."""

import argparse
import gzip
import json
import sys
from pathlib import Path
from time import perf_counter
import weakref
from unittest.mock import patch

import torch

_REPO = Path(__file__).resolve().parents[3]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.extension import load_module


def replay(package, panel, *, yield_after_setup=False):
    manifest = json.loads((package / "muxrt_model.json").read_text())
    target, = (t for t in manifest["targets"]["cuda"] if t["profile"] == "mtp-draft-int8")
    context = dict(root=package, plan=dict(context=target["context"]))
    worker = load_module(package / "model.py").build(context)
    provider = load_module(package / "qwen_prefill_worker.py")
    runner = provider.bind(worker, context, target["speculative_decoding"]["options"])
    unbound = runner.open("rsi-generate", dict(input_ids=[[1, 2]], output_tokens=1))
    assert "output" in runner.step_with_budget(unbound, 0)
    provider_id = "qwen35.setup-turn" if yield_after_setup else "qwen35.layer-turn"
    runner.bind_stages({"prefill": {"forward": provider_id}})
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
            yields = setup_yields = 0
            def advance():
                if arm == "whole":
                    return provider.Decoder.step_with_budget(runner, state, None)
                with patch.object(provider, "yield_requested", return_value=True):
                    return runner.step_with_budget(state, 0)
            reply = advance()
            while not state.generated:
                if reply["phase"] == "prefill_setup":
                    assert yields == setup_yields == state.prefill_cursor.layer == 0
                    setup_yields += 1
                else:
                    assert reply["phase"] == "prefill_layers"
                    yields += 1
                reply = advance()
            if arm == "sliced":
                assert setup_yields == int(yield_after_setup)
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
        results[label] = dict(input_tokens=state.lengths[0], prefill_yields=yields, setup_yields=setup_yields,
                              identical_tensors=len(expected), output=output)
    state = runner.open("rsi-generate", cases[1][2])
    with patch.object(provider, "yield_requested", return_value=True):
        assert runner.step_with_budget(state, 0)["phase"] == ("prefill_setup" if yield_after_setup else "prefill_layers")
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
    parser.add_argument("--yield-after-setup", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.package, args.panel, yield_after_setup=args.yield_after_setup), indent=2) + "\n")
