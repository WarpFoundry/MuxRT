# MuxRT graph runtime for Linux x86_64

Choose either this runtime or the full MuxRT archive. Extract into a fresh
directory. Both provide the same bin paths. Keep bin/muxrt-cuda-probe next
to bin/muxrt on the NVIDIA CUDA host.

For offline import, extract the matching muxrt-graph-builder archive into
the same parent directory. Activate a trusted Python environment with
ONNX for .onnx or PyTorch for torch.export .pt2 files. Run from the
installation root, using a new destination for each trusted input.

```sh
bin/muxrt import --graph model.onnx onnx-deployment
bin/muxrt import --graph model.pt2 torch-deployment
```

For checkpoint-backed exports supported by the builder's installed
providers, use `bin/muxrt import CHECKPOINT OUT --graph SOURCE`.
The graph runtime requires a local checkpoint and a matching exported
graph for this command. The full archive also supports direct checkpoint
import without an export.

For inference, copy the complete deployment directory to a compatible
GPU host with this runtime. The builder, Python, training frameworks and
original export files can stay on the build machine. Use JSON Lines
requests matching the input names and shapes of the deployed graph.

```sh
bin/muxrt run onnx-deployment/deploy.json < requests.jsonl
bin/muxrt stream torch-deployment/deploy.json --reuse < requests.jsonl
```

This archive excludes checkpoint adapters, model plugins, download recipes
and the chat, image and transcribe commands. Use the full distribution
for those workflows.
