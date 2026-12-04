# Stage a verified MTP token packet for host acceptance

The experimental target graph collects its proposal and target prediction IDs in one packet and copies it asynchronously to preallocated pinned host memory during replay. The package waits on the worker's current stream before reading the packet, uses the actual remaining proposal width on a padded tail, and keeps the existing eager readback for uncaptured verification. The host still performs the same acceptance and stop checks.

Both service runs used batch one, four warmups, the preceding release's fixed grants and the same explicit stop policy per panel. All 176 outputs matched. Short decode and request rates were 352.208 and 318.666 tok/s. Long rates were 343.166 and 329.267 tok/s. The long result exceeds the preceding direct-history high on both measures. Each initial panel used one fresh process. These results describe a candidate package.

[Implementation change](candidate.patch) · [Paired workload identities and rates](rates.json)
