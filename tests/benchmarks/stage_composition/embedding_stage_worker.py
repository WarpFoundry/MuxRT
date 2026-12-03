"""Exercise a package-provided tensor stage with a bounded, instance-owned CUDA graph."""

from worker import load, serve


def load_staged(plan):
    backend = load(plan)
    model = backend.model
    torch = backend.torch
    eager = model.encode_tensors
    width, length = plan["options"]["graph_shape"]

    def bind(selected):
        supported = {"encode": {"forward": "embedding.cuda.graph"}}
        if selected != supported or backend.managed is not None:
            raise ValueError("the selected embedding graph requires resident weights")
        if not 1 <= width <= 8 * plan["max_sessions"] or not 1 <= length <= model.limit:
            raise ValueError("capture shape exceeds the embedding input envelope")
        with torch.inference_mode():
            ids = torch.zeros((width, length), device="cuda", dtype=torch.long)
            types = torch.zeros_like(ids)
            mask = torch.ones_like(ids)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                eager(ids, types, mask)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = eager(ids, types, mask)

        def forward(input_ids, token_types, attention_mask):
            rows, tokens = input_ids.shape
            if rows > width or tokens > length:
                return eager(input_ids, token_types, attention_mask)
            # Mask the unused suffix. The package consumes the output synchronously.
            for source, target in zip(
                (input_ids, token_types, attention_mask), (ids, types, mask)
            ):
                target[:rows, :tokens].copy_(source)
            mask[:rows, tokens:].zero_()
            graph.replay()
            return output[:rows]

        model.encode_tensors = forward
        return supported

    backend.bind_stages = bind
    return backend


if __name__ == "__main__":
    serve(load_staged)
