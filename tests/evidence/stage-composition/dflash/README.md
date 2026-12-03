# DFlash linear and tree service replay

The frozen 4B BF16 and 8B FP8 linear winners and their fastest archived tree variants were tested through the shared service. Each run warmed the 16-prompt panel, then served three passes of 64 output tokens at batch one. All 192 request outputs match their original MuxRT sequences. Decode throughput measures from the first generated token to receipt of the complete response. The historical 8B tree remains faster than this replay. [Per-profile results and original log paths](summary.json)
