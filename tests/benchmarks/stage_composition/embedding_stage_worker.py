"""Exercise a package-provided tensor stage with a bounded, instance-owned CUDA graph."""

from pathlib import Path

from runtime.release_modules import ReleaseModules, stage_loader
from worker import load, serve


def _load_staged(plan, exports):
    backend = load(plan)
    model = backend.model
    eager = model.encode_inputs
    width, length = plan["options"]["graph_shape"]

    def bind(selected):
        input_factory = exports.get("prepare", {}).get("tokenize")
        provider = selected.get("encode", {}).get("forward")
        supported = {"encode": {"forward": provider}}
        shape_factory = exports.get("encode", {}).get("shapes")
        if shape_factory is not None:
            supported["encode"]["shapes"] = selected["encode"]["shapes"]
        graph_factory = exports.get("encode", {}).get("capture")
        if graph_factory is not None:
            supported["encode"]["capture"] = selected["encode"]["capture"]
        else:
            graph_factory = ReleaseModules(Path(__file__).resolve().parents[1]).module("worker.embedding_graph").capture
        turn = selected.get("encode", {}).get("turn")
        turn_factory = exports.get("encode", {}).get("turn")
        tokenize = selected.get("prepare", {}).get("tokenize")
        if input_factory is not None or (tokenize == "embedding.tokenizer.ids-only" and turn):
            supported["prepare"] = {"tokenize": tokenize}
        if turn_factory is not None or turn in ("embedding.cuda.row-turn", "embedding.cuda.prepared-row-turn"):
            supported["encode"]["turn"] = turn
        if selected != supported or provider not in ("embedding.cuda.graph", "embedding.cuda.cls-graph"):
            raise ValueError("unsupported embedding stage bindings")
        if backend.managed is not None:
            raise ValueError("the selected embedding graph requires resident weights")
        if provider == "embedding.cuda.cls-graph":
            minimum = plan["options"]["cls_min_positions"]
            if type(minimum) is not int or minimum < 1:
                raise ValueError("CLS projection threshold must be a positive integer")
            encode_tensors = model.encode_tensors

            def encode_pooled(ids, types, mask):
                return encode_tensors(ids, types, mask, cls_only=ids.numel() >= minimum)

            model.encode_tensors = encode_pooled
        if shape_factory is None:
            from embedding_shape_graphs import bind as shape_factory
        shapes = [(width, length), *plan["options"].get("extra_graph_shapes", [])]
        model.encode_inputs = shape_factory(backend, shapes, graph_factory, model.encode_tensors, eager,
                                          8 * plan["max_sessions"], model.limit)
        prepare = None
        if input_factory is not None:
            if not callable(getattr(model, "prepare_inputs", None)):
                raise ValueError("model must expose prepare_inputs for the shared tokenizer")
            prepare = input_factory(model.tokenizer, backend.torch)
            model.prepare_inputs = prepare
        elif tokenize:
            from embedding_row_inputs import bind as bind_inputs
            prepare = bind_inputs(model.tokenizer, backend.torch)
        if turn:
            if provider != "embedding.cuda.cls-graph":
                raise ValueError("row turns require the normalized CLS provider")
            args = (backend, plan["options"]["row_shape"], minimum, encode_tensors, graph_factory)
            if turn_factory is not None:
                turn_factory(*args, prepare=prepare)
            else:
                from embedding_row_turn import bind_rows
                bind_rows(*args, prepare=prepare, yield_after_prepare=turn == "embedding.cuda.prepared-row-turn")
        return supported

    backend.bind_stages = bind
    return backend


load_staged = stage_loader(_load_staged, Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    serve(load_staged)
