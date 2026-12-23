# Mixed service with a separate strategy executable

Run the [installed comparison](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#替换离线策略)
with MuxRT version memory, AxonMill c9812cf and its executable
evidence/external-mixed/strategy.py. The [fixed](fixed.json) and
[external](external.json) reports share the same archives, optimizer,
CUDA device, exports and prompts. Both Torch files used upgrade_torch
before the comparison. The migrated examples matched exactly.

For both ONNX and Torch the decoder selected the third candidate.
Inspected workspace per session was 4,136,704, 2,447,104 and 1,602,304
bytes. The denoiser retained the seed at 18 MiB against two 20 MiB
reservations. Both workers together held 1,378 MiB after each panel.
Each frontend completed four interleaved pairs with matching token and
image outputs, both streaming resume paths and observed worker release.
This tests functional interchangeability and resident usage. It does
not compare throughput, peak memory or quality against a serving engine.
