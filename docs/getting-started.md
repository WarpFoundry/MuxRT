# First local chat

1. Choose a [tested checkpoint](graph-runtime.md#supported-models) and download its original BF16 weights, tokenizer, configuration and shard index together.
2. Check that the NVIDIA driver sees the GPU with `nvidia-smi`. Allow space for a cached copy of the weights. Set `MUXRT_CACHE` to a private writable directory if needed.
3. [Verify and extract the archive](../README.md#quick-start). Keep the `bin` and `plugins` directories together. Run the chat example from the extracted directory.

For the first test, check that the response answers the prompt. The exact
wording can change with the model and execution plan. To repeat the test,
keep the checkpoint, driver and library environment fixed.

If you have an AxonMill build, point chat at the entire
[verified checkpoint](graph-runtime.md#run-a-verified-hybrid-checkpoint).
For a deployment with its own runtime, follow the
[generate instructions](graph-runtime.md#generate-text).
