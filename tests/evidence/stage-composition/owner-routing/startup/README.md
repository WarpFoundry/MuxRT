# Validate large local releases before publishing the endpoint

The 8B short-generation package declares 51 files totaling 14,926,572,462 bytes. The 4B package declares 18 files totaling 9,296,100,297 bytes. Checksumming the original file contents is part of their local release identity. Each package ran in serial/parallel/parallel/serial order on CPUs 0–7. Every file's source and SHA-256, plus the complete release revision, matched within each group. At most four files of 8 MiB or larger were hashed concurrently. The host page cache was left intact.

Four fresh MuxRT starts separately measured the same 8B release through its public socket. Each used the same validated-startup executable and catalog builder. The crossover selected the old or new hashing implementation in that builder. Each start queried the plan, requested activation and verified the same revision, fixed grant and speculative warm-up, with distinct worker PIDs. Time from process launch to a successful plan query decreased from 8.221 to 5.009 seconds at the median. Time to the ready worker decreased from 34.893 to 30.886 seconds. Both measurements include real catalog resolution. The second also includes model loading and warm-up.

[Summary](summary.json) · [Per-package digest trials](digest-trials.jsonl) · [Plan and worker receipts](8b-starts.json)
