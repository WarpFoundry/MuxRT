"""Compare whole and interleaved prefill state in a bound recurrent MTP package."""

import argparse
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
import weakref
from tempfile import NamedTemporaryFile

import torch

_REPO = Path(__file__).resolve().parents[3]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime import cooperation
from runtime.release_modules import ReleaseModules


def snapshot(state):
    tensors = {"hidden": state.verified_hidden, "shifted": state.shifted}
    for idx, layer in enumerate(state.cache.layers):
        for name in ("keys", "values", "conv_states", "recurrent_states"):
            tensor = getattr(layer, name, None)
            if isinstance(tensor, torch.Tensor):
                tensors[f"{idx}.{name}"] = tensor
    return {key: tensor.detach().cpu().clone() for key, tensor in tensors.items()}


def load_decoder(package):
    release = ReleaseModules(package)
    plan = json.loads((package / "muxrt_model.json").read_bytes())["targets"]["cuda"]
    selection = {stage: {slot: spec["provider"] for slot, spec in slots.items()}
                 for stage, slots in plan["stage_composition"]["stages"].items()}
    context = dict(root=package, plan=dict(context=plan["context"]),
                   stage_providers=release.stage_providers(selection, plan["stage_entrypoints"]))
    target = release.module("model").build(context)
    spec = plan["speculative_decoding"]
    module, name = spec["entrypoint"].split(":")
    decoder = getattr(release.module(module), name)(target, context, spec["options"])
    assert decoder.bind_stages(selection) == selection
    return decoder, selection, spec


def replay(package, reference, *, urgent=False, entry_handoff=False, cache_handoff=False, setup_handoff=False,
           attention_handoff=False, neighbor_lengths=False, norm_handoff=False):
    decoder, selection, spec = load_decoder(package)
    with gzip.open(reference, "rt") as stream:
        first = json.loads(next(stream))
    ids, first_token = first["input_ids"][0], first["token_ids"][0][0]
    cases = {"normal": dict(input_ids=[ids], output_tokens=16),
             "explicit-first-stop": dict(input_ids=[ids], output_tokens=16, stop_ids=[first_token]),
             "one-token": dict(input_ids=[[ids[0]]], output_tokens=1)}
    reversed_ids = list(reversed(ids))
    if reversed_ids != ids:
        cases["same-shape-peer"] = dict(input_ids=[reversed_ids], output_tokens=4)
    if neighbor_lengths:
        if len(ids) > 1:
            cases["shorter"] = dict(input_ids=[ids[:-1]], output_tokens=4)
        cases["longer"] = dict(input_ids=[ids + ids[-1:]], output_tokens=4)
    provider = decoder.prefill_forward
    def finish(state, reply):
        while "output" not in reply:
            reply = decoder.step_with_budget(state, None)
        output = reply["output"]
        assert 0 < output["decode_started_ns"] <= perf_counter_ns()
        return {k: v for k, v in output.items()
                if k not in ("prefill_s", "decode_s", "decode_started_ns", "slice_rounds", "slice_ms")}

    expected = {}
    decoder.prefill_forward = None
    for label, data in cases.items():
        state = decoder.open("rsi-generate", dict(data, measure_decode=True))
        reply = decoder.step_with_budget(state, None)
        assert state.generated
        expected[label] = snapshot(state), finish(state, reply)
    if "same-shape-peer" in expected:
        assert not torch.equal(expected["normal"][0]["hidden"], expected["same-shape-peer"][0]["hidden"])
    decoder.prefill_forward = provider
    states = {k: decoder.open("rsi-generate", dict(v, measure_decode=True)) for k, v in cases.items()}
    released = decoder.open("rsi-generate", cases["normal"])
    if cache_handoff:
        for state in [released, *states.values()]:
            reply = decoder.step_with_budget(state, 60000)
            assert reply["phase"] == "prefill_cache" and reply["next_phase"] == "prefill_layers"
            assert reply["work"] == dict(unit="sessions", count=1)
            assert not state.generated and not hasattr(state, "prefill_cursor")
        caches = {key: weakref.ref(state.unfilled_prefill_cache) for key, state in states.items()}
        assert len({id(ref()) for ref in caches.values()}) == len(states)
        dropped = weakref.ref(released.unfilled_prefill_cache)
        del released
        assert dropped() is None
        released = decoder.open("rsi-generate", cases["normal"])
        assert decoder.step_with_budget(released, 60000)["phase"] == "prefill_cache"
    if entry_handoff:
        for state in [released, *states.values()]:
            reply = decoder.step_with_budget(state, 60000)
            assert reply["phase"] == "prefill_entry" and reply["next_phase"] == "prefill_layers"
            assert reply["work"] == dict(unit="layers", count=0)
            assert not state.generated and not hasattr(state, "prefill_cursor")
    if attention_handoff or norm_handoff:
        lengths = spec["options"]["prefill_graph_tokens"]
        eligible = [key for key, data in cases.items() if len(data["input_ids"][0]) in lengths]
        for state in [released, *(states[key] for key in eligible)]:
            reply = decoder.step_with_budget(state, 60000)
            phase, unit = ("prefill_input_norm", "normalizations") if norm_handoff else ("prefill_attention", "attention_blocks")
            assert reply["phase"] == phase and reply["next_phase"] == "prefill_layers"
            assert reply["work"] == dict(unit=unit, count=1)
            assert state.prefill_cursor.layer == 0 and not state.generated
    elif setup_handoff:
        for state in [released, *states.values()]:
            reply = decoder.step_with_budget(state, 60000)
            assert reply["phase"] == "prefill_setup" and reply["next_phase"] == "prefill_layers"
            assert reply["work"] == dict(unit="sessions", count=1)
            assert not state.generated and state.prefill_cursor.layer == 0
    else:
        assert decoder.step_with_budget(released, 0)["phase"] == "prefill_layers"
    if norm_handoff:
        saved = weakref.ref(released.prefill_cursor.first_normalized)
        assert states["normal"].prefill_cursor.first_normalized.data_ptr() != states["same-shape-peer"].prefill_cursor.first_normalized.data_ptr()
    hidden = weakref.ref(released.prefill_cursor.hidden)
    del released
    assert hidden() is None
    if norm_handoff:
        assert saved() is None

    result = {}
    boundaries = {label: [] for label in states}
    while len(result) < len(states):
        for label, state in states.items():
            if label in result:
                continue
            reply = decoder.step_with_budget(state, 60000 if urgent else 0)
            if not state.generated:
                assert reply["phase"] == reply["next_phase"] == "prefill_layers"
                if cache_handoff:
                    assert state.prefill_cursor.cache is caches[label]()
                    assert not hasattr(state, "unfilled_prefill_cache")
                boundaries[label].append(state.prefill_cursor.layer)
                continue
            tensors, control = expected[label]
            current = snapshot(state)
            assert current.keys() == tensors.keys()
            for key, value in current.items():
                assert torch.equal(value, tensors[key]), (label, key)
            output = finish(state, reply)
            assert output == control, label
            check_layers = 1 if urgent else spec["options"]["layers_per_check"]
            assert boundaries[label] == list(range(check_layers, decoder.body.config.num_hidden_layers, check_layers))
            result[label] = dict(layers=boundaries[label], identical_tensors=len(tensors), output=output)
    assert result["explicit-first-stop"]["output"]["token_ids"] == [[first_token]]
    return dict(bindings=selection, released_partial_state=True, cases=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "reference", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--urgent-layer-handoff", action="store_true",
                        help="require handoff at every layer with a live worker yield hint")
    parser.add_argument("--entry-handoff", action="store_true",
                        help="require a single yield before setup when an urgent peer is waiting")
    parser.add_argument("--cache-handoff", action="store_true",
                        help="verify a session can hand off and resume with its own unfilled cache")
    parser.add_argument("--setup-handoff", action="store_true",
                        help="require one yield after setup and before the first layer")
    parser.add_argument("--norm-handoff", action="store_true",
                        help="pause matched shapes after the first input normalization")
    parser.add_argument("--attention-handoff", action="store_true",
                        help="pause matched graphs between the first attention and feed-forward operations")
    parser.add_argument("--neighbor-lengths", action="store_true",
                        help="also interleave requests one token below and above the reference shape")
    args = parser.parse_args()
    if args.urgent_layer_handoff or args.entry_handoff or args.cache_handoff or args.setup_handoff or args.attention_handoff or args.norm_handoff:
        with NamedTemporaryFile() as page:
            page.write(bytes([1]))
            page.flush()
            os.environ["MUXRT_WORKER_YIELD_PAGE"] = page.name
            cooperation.attach()
            result = replay(args.package.resolve(), args.reference, urgent=True, entry_handoff=args.entry_handoff, cache_handoff=args.cache_handoff,
                            setup_handoff=args.setup_handoff, attention_handoff=args.attention_handoff, norm_handoff=args.norm_handoff,
                            neighbor_lengths=args.neighbor_lengths)
            if args.cache_handoff:
                result["cache_handoff"] = True
            if args.norm_handoff:
                result["norm_handoff"] = True
            if args.attention_handoff:
                result["attention_handoff"] = True
            if args.setup_handoff:
                result["setup_handoff"] = True
            if args.entry_handoff:
                result["entry_handoff"] = True
            result["urgent_layer_handoff"] = True
    else:
        result = replay(args.package.resolve(), args.reference, neighbor_lengths=args.neighbor_lengths)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
