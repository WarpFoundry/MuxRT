# Other decoder families

Each panel uses the prior release and tokenized inputs in its paired reference. Local artifacts and runtimes were kept at their recorded versions. The public MuxRT service ran with one request in flight, GPU runs serialized, worker CPUs 0–7, greedy decoding and each panel's original warm-up and output budget. For each prompt and repeat the client checked the exact input and all generated token IDs. The reference includes a batch dimension for its single output sequence.

The original logs measure request wall time, including prefill and transport. The corresponding throughput is the sum of output tokens divided by total request time. A separate decode rate is only reported when both logs include its measurement. Prompt lookup and EAGLE3 use different algorithms and workloads. Compare each result with its own frozen control. [Results and archive origins](summary.json)
