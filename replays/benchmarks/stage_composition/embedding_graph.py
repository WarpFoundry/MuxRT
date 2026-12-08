"""Package-local CUDA capture for an encoder with a synchronously consumed result."""


def capture(backend, width, length, encode, *, host_result=False, capture_input=False):
    """Capture one resident shape. The caller consumes the result before replay."""
    transfers = backend.model.transfers
    record = None
    if host_result:
        record = getattr(transfers, "record_transfer", None)
        if not callable(record):
            raise ValueError("a captured host result requires completed-transfer accounting")
    torch = backend.torch
    with torch.inference_mode():
        host = torch.zeros((3, width, length), dtype=torch.long, pin_memory=True)
        packed = torch.zeros_like(host, device="cuda")
        ids, types, mask = packed.unbind()
        mask.fill_(1)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            sample = encode(ids, types, mask)
            output = (torch.empty_like(sample, device="cpu", pin_memory=True)
                      if host_result else torch.empty_like(sample))
            del sample
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if capture_input:
                packed.copy_(host, non_blocking=True)
            # The instance owns the result across replays and graph destruction.
            output.copy_(encode(ids, types, mask), non_blocking=host_result)

    input_bytes = host.numel() * host.element_size()
    output_bytes = output.numel() * output.element_size()

    def forward(input_ids, token_types, attention_mask):
        rows, tokens = input_ids.shape
        # Mask the unused suffix. The package consumes the output synchronously.
        for index, source in enumerate((input_ids, token_types, attention_mask)):
            host[index, :rows, :tokens].copy_(source)
        host[2, :rows, tokens:].zero_()
        if not capture_input:
            transfers.copy_into(packed, host, "encoded_input")
        graph.replay()
        if host_result:
            # The caller can read the host view immediately, including on a partial row turn.
            torch.cuda.current_stream(packed.device).synchronize()
            if capture_input:
                record(host.device, packed.device, input_bytes, "encoded_input")
            record(packed.device, output.device, output_bytes, "encoded_output")
        return output[:rows]

    return forward


def capture_host_result(backend, width, length, encode):
    return capture(backend, width, length, encode, host_result=True)


def capture_round_trip(backend, width, length, encode):
    return capture(backend, width, length, encode, host_result=True, capture_input=True)
