# Other decoder families

Each panel uses the prior release and tokenized inputs in its paired reference. Local artifacts and runtimes were kept at their recorded versions. The public MuxRT service ran with one request in flight, GPU runs serialized, worker CPUs 0–7, greedy decoding and each panel's original warm-up and output budget. For each prompt and repeat the client checked the exact input and all generated token IDs. The reference includes a batch dimension for its single output sequence.

The original logs measure request wall time, including prefill and transport. The corresponding throughput is the sum of output tokens divided by total request time. A separate decode rate is only reported when both logs include its measurement. Prompt lookup and EAGLE3 use different algorithms and workloads. Compare each result with its own frozen control. [Results and archive origins](summary.json)

## Decoder attachment after target binding

The 135M SmolLM2 graph test uses a target that initially exposes a rejecting lookup verifier. At LOAD its `decode.verify` stage installs the qualified graph factory. The installed prompt-lookup decoder must capture that factory to warm up and serve the panel. Each start warmed 16 prompts and reproduced all 48 archived sequences at 64 tokens each. The staged/stock/stock/staged crossover kept the same checkpoint, CUDA grant, graph capacity, service binary and worker CPUs. Stock uses the release's own decoder. Staged uses MuxRT's installed lookup decoder. Each sample includes request delivery and prefill.

To reproduce the staged arm, add [the target module](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/additional-decoders/bound-target/staged_target.py) to the graph package's files and select `staged_target:load`. Set the lookup profile's `stage_composition` to the one in the [measurements](bound-target/summary.json) and its decoder to `plugins.decoding.prompt_lookup:bind` with `source` set to `installed`. Run the existing stage-composition panel with the original short lookup reference. [Frozen input and output rows](tiny-lookup-reference.jsonl.gz)

A separate whole/staged/staged/whole crossover used the same installed decoder in both arms. The whole arm provided the graph factory at construction, while the staged arm installed it at LOAD. Each arm matched all 96 frozen outputs. The per-start request rates and pooled rates include prefill and delivery. [Matched decoder measurements](bound-target/matched.json)
