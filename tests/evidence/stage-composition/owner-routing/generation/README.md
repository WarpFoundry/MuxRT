# Whole-package generation through the shared service

Six frozen panels cover Qwen3.5 0.8B MTP, Qwen3 4B DFlash with XPress refinement, and Qwen3 8B FP8 DSpark. Each panel runs batch one in a fresh MuxRT service with four warmups and worker CPUs 0–7. The plan revision, compute device, fixed memory grant, request token cap and explicit stop settings match the preceding suite. Each arm produced exactly the 388 archived output sequences.

The routing-only suite reached the original throughput on all 12 metrics. None reached the pre-turn high across complete suites or the inclusive high. A four-start short 4B crossover found 242.731/213.367 decode/request tok/s on the previous controller and 242.706/213.304 on the routing change. Its first candidate start supplies the short 4B panel. This single-model workload showed little change from route lookup.

The suite with socket handler reuse reached all 12 original rates, six complete-suite highs and three inclusive highs. Its short 4B request rate reached 213.535 tok/s. The short 8B rates reached 212.527 decode and 184.561 request tok/s.

The comparison cutoff is f5f4f9d, preceding these controller changes. Each directory lists the earlier complete suites and single-panel trials. In addition to the previously frozen comparison inputs, qualification scans archived receipts at the cutoff for matching model, device, generation policy, exact prompts, repeats and outputs. The summary records both the source of every prior high and the signed difference from it.

[Routing-only suite](suite/highs.json) · [Short 4B crossover](short-crossover/rates.json) · [Socket reuse suite](handler-suite/highs.json) · [Inclusive comparison inputs](handler-suite/comparison-inputs.json)
