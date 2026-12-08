# Packed XPress gate and up projections

A package-local experiment concatenated the two MLP projection weights at load and split the single projection result during proposal refinement. All 42 short and 64 long requests retained the frozen outputs and the same proposal, acceptance and verification counts as the prior recorded XPress feature experiment. The validated-startup controller measured 242.573/213.284 decode/request tok/s on the short panel and 117.948/113.371 on the long panel. Both missed the respective historical highs. The selected model package keeps its separate projections.

[Tested package change](candidate.patch) · [Measured rates](rates.json)
