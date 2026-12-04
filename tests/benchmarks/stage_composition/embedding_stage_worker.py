"""Exercise a package-provided tensor stage with a bounded, instance-owned CUDA graph."""

from worker import load, serve


def load_staged(plan):
    backend = load(plan)
    model = backend.model
    torch = backend.torch
    eager = model.encode_inputs
    width, length = plan["options"]["graph_shape"]

    def bind(selected):
        provider = selected.get("encode", {}).get("forward")
        supported = {"encode": {"forward": provider}}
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
        with torch.inference_mode():
            host = torch.zeros((3, width, length), dtype=torch.long, pin_memory=True)
            packed = torch.zeros_like(host, device="cuda")
            ids, types, mask = packed.unbind()
            mask.fill_(1)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                model.encode_tensors(ids, types, mask)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = model.encode_tensors(ids, types, mask)

        def forward(input_ids, token_types, attention_mask):
            rows, tokens = input_ids.shape
            if rows > width or tokens > length:
                return eager(input_ids, token_types, attention_mask)
            # Mask the unused suffix. The package consumes the output synchronously.
            for index, source in enumerate((input_ids, token_types, attention_mask)):
                host[index, :rows, :tokens].copy_(source)
            host[2, :rows, tokens:].zero_()
            model.transfers.copy_into(packed, host, "encoded_input")
            graph.replay()
            return output[:rows]

        model.encode_inputs = forward
        return supported

    backend.bind_stages = bind
    return backend


if __name__ == "__main__":
    serve(load_staged)
