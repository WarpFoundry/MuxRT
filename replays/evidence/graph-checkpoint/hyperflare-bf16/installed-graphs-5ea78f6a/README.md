# Qwen3.5 installed graph comparison

[Results](results.json) for one RTX 5060 Ti 16 GiB on 24 December 2026.
Run `bash compare.sh | diff - results.json` here with Bash, gzip and jq.
The script verifies both capture hashes per size, checks agreement across
restarts and derives latency and answer counts from the recorded runs.
It checks the arithmetic separately from release qualification.

* 0.8B uses the [installed comparison](../installed-5ea78f6a/) with live
  Hyperflare 0.7.8, alternating requests and AxonMill ef8e873.
* 2B and 4B use the same unmodified MuxRT runtime archive built from
  5ea78f6a and the AxonMill 50111a6 wheel. We compared each import with
  the corresponding rounds from [archived Hyperflare](../rebuilt-cores/).
  The two imports reuse the same reference medians. For 2B the first
  attempt timed out on startup during 4B export. We discarded that
  attempt and ran both sizes serially after export.

For each larger size run `axonmill hybrid-bundle MODEL PAIR --capacity 1024
--paired --graph-rounding --prefill-tail POLICY > build.json` with
`matrix` on 2B and `mixer-matrix` on 4B. Use a new output directory for
each invocation. Run [run-graph-sequential.sh](../../../../benchmarks/decoder_panel/run-graph-sequential.sh)
with the installed muxrt binary, pair directory, build.json, questions
and a new result directory. The numbered directories contain the resulting
manifests, tool hashes, worker options and losslessly compressed captures.

Each import ran 30 timing requests, the 384 questions in both orders and
30 more timing requests. At each length the first two requests warmed up
the engine. For each of the two rounds we used the median of eight TTFTs
and the median of eight elapsed times from token 1 to token 16. Decode
throughput is 15,000 divided by that elapsed time in milliseconds. The
gain is the percentage change relative to Hyperflare within each comparison.
The published ranges span both imports and rounds. These are service
measurements on a development panel used for policy selection.
