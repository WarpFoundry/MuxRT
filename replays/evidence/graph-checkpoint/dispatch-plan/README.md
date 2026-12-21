# Hardware calibration and paired BF16 replay

MuxRT bc8dfef4 and AxonMill 1270c5e ran on one RTX 5060 Ti. The installed
decoder-memory-27138b8 host used the updated graph builder and CUDA worker.
Both pairs used capacity 640, 512 prefill rows, a 16-turn stream, compact
diagnostics and the same projection and RMS fusion flags for all trials.

Profile each ONNX deployment with 512 prompt tokens, 15 decode steps,
`--calibrate-projections DIR --filter-regressions`. Pass the saved JSON to
`decoder-v1 --dispatch-profile FILE --auto-tune --max-session-mib 128`
with the ONNX and PT2 graphs and `--pair-projections --parallel-linear
--fuse-residual-rms --fuse-rms-rotary`. Decompress the records before
checking the hashes in policy.json.

SmolLM2-135M-Instruct passed local calibration. The candidate achieved
1.030x and 1.031x decode speed on screen and holdout, with first-token
speed of 0.932x and 0.959x. Selection retained the control.
Qwen3-0.6B had no qualifying change and kept the ordinary candidate set.

These are internal plan comparisons. The [external baseline suite](../auto-tune-suite/)
remains the release criterion.
