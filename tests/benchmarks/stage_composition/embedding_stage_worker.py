"""Exercise a package-provided tensor stage with a bounded, instance-owned CUDA graph."""

from worker import load, serve


def capture(backend, width, length, encode):
    """Capture one resident shape. The caller consumes the result before replay."""
    torch = backend.torch
    with torch.inference_mode():
        host = torch.zeros((3, width, length), dtype=torch.long, pin_memory=True)
        packed = torch.zeros_like(host, device="cuda")
        ids, types, mask = packed.unbind()
        mask.fill_(1)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            output = torch.empty_like(encode(ids, types, mask))
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            # The instance owns the result across replays and graph destruction.
            output.copy_(encode(ids, types, mask))

    def forward(input_ids, token_types, attention_mask):
        rows, tokens = input_ids.shape
        # Mask the unused suffix. The package consumes the output synchronously.
        for index, source in enumerate((input_ids, token_types, attention_mask)):
            host[index, :rows, :tokens].copy_(source)
        host[2, :rows, tokens:].zero_()
        backend.model.transfers.copy_into(packed, host, "encoded_input")
        graph.replay()
        return output[:rows]

    return forward


def load_staged(plan):
    backend = load(plan)
    model = backend.model
    eager = model.encode_inputs
    width, length = plan["options"]["graph_shape"]

    def bind(selected):
        from pathlib import Path
        from runtime.release_modules import ReleaseModules

        entries = plan["options"].get("stage_entrypoints", {})
        exports = ReleaseModules(Path(__file__).resolve().parents[1]).stage_providers(selected, entries) if entries else {}
        input_factory = exports.get("prepare", {}).get("tokenize")
        provider = selected.get("encode", {}).get("forward")
        supported = {"encode": {"forward": provider}}
        turn = selected.get("encode", {}).get("turn")
        tokenize = selected.get("prepare", {}).get("tokenize")
        if input_factory is not None or (tokenize == "embedding.tokenizer.ids-only" and turn):
            supported["prepare"] = {"tokenize": tokenize}
        if turn in ("embedding.cuda.row-turn", "embedding.cuda.prepared-row-turn"):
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
        if not 1 <= width <= 8 * plan["max_sessions"] or not 1 <= length <= model.limit:
            raise ValueError("capture shape exceeds the embedding input envelope")
        short = capture(backend, width, length, model.encode_tensors)

        def forward(ids, types, mask):
            rows, tokens = ids.shape
            if rows <= width and tokens <= length:
                return short(ids, types, mask)
            return eager(ids, types, mask)

        model.encode_inputs = forward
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
            from embedding_row_turn import bind_rows
            if provider != "embedding.cuda.cls-graph":
                raise ValueError("row turns require the normalized CLS provider")
            bind_rows(backend, plan["options"]["row_shape"], minimum, encode_tensors, capture,
                      prepare=prepare, yield_after_prepare=turn == "embedding.cuda.prepared-row-turn")
        return supported

    backend.bind_stages = bind
    return backend


if __name__ == "__main__":
    serve(load_staged)
