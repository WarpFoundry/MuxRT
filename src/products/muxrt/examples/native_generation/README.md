# Native paged generation

This eight-token causal model exercises the native ABI, the optional LLM execution unit and the CUDA provider. A single attention layer embeds queries and keys from the package, pads each vector to 32 channels and attends to one-hot values. The first eight output channels are logits. This small model is a protocol and correctness fixture.

The instance reserves four sessions of 128 positions, with four tokens per page and a six-token aggregate step limit. Only live positions occupy logical slots. A chunk consumes up to three prompt tokens. Finished prefill rows rejoin the queue as decode rows. GPU buffers are allocated from the fixed grant. The device kernel never owns a session, and the global dispatcher never reads token IDs.

From the repository root, with a CUDA toolkit and the nlohmann JSON headers available, run the following.

```sh
cargo build --locked --release -p muxrt --bin muxrt
cargo build --locked --release -p muxrt --no-default-features --example stream_input
```
