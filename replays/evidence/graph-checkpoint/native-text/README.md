# Native text completion from paired BF16 checkpoints

Use MuxRT 4ae64871 and AxonMill 36f05bc with the same build environment
as the [paired imports](../checkpoint-pair/). Set MUXRT_GRAPH_ARCH=sm_120
for the RTX 5060 Ti. Build both archives with `--decoder-only` and use
[the text example](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/graph-runtime.md#generate-text-without-python)
with each checkpoint listed in [proof.json](proof.json).

Each case used the checkpoint tokenizer with special tokens enabled,
padding and truncation disabled. Supply input_ids as token_ids to
`muxrt stream PAIR/onnx/deploy.json` with max_new_tokens 12. Decode
output_ids up to the first EOS with special tokens skipped. Both native
generate commands reproduced that text with only the extracted runtime
on PATH. Replacing one tokenizer with the other triggered an error
before loading the executor. The English and Chinese examples check
encoding and execution equivalence. Some continuations are incorrect.
These examples do not establish accuracy or performance parity.
