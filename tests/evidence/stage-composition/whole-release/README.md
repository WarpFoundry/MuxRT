# Whole release replay

Six serialized, batch-one service runs on an RTX 5060 Ti 16 GiB, on the executor at commit 33ae145. Each worker used the deployment CPU list 0–7 on this host. The model packages were kept whole. The 0.8B model uses width-three MTP, the 4B model uses XPress, and the 8B FP8 model uses the masked or tree profile appropriate to its panel.

Each replay used the archived prompt IDs, tokenized inputs and repeats, four unmeasured warm-ups, a short or long output cap of 64 or 256 tokens, and the checkpoint's natural stop tokens. Decode rate counts tokens after the first through delivery of the response. Request rate includes delivery of every output token, request processing and prefill. Both use the ratio of total tokens to total wall time. The comparison groups repeated prompts for its paired bootstrap. A single GPU run per panel measures the combined worker and affinity configuration. The bootstrap does not account for variation between separate process launches.

The included long 0.8B reference is the archived width-three long-panel service run. The other references already ship in the speculative decoding evidence directory. To verify all input matches, token agreement and rates from the paired raw logs, run `python3 -m tests.benchmarks.stage_composition.whole_release_report` at the repository root. [Results](summary.json)
