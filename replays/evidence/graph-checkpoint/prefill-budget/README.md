# BF16 prefill sizing on RTX 5060 Ti

MuxRT 78f554c4 with the installed decoder host and AxonMill 2d6b920.
Compare fixed 128 rows (original) with auto on the same graph and worker.
Build paired ONNX and Torch exports with capacity 640 using decoder-v1,
--max-session-mib 128 --stream-turns 16 --pair-projections --parallel-linear
--fuse-residual-rms --fuse-rms-rotary. Change only --prefill-rows.
Use muxrt import --graph --measure --decoder with the two phase-providers
panels, --repeats 7 --top-scores. Each compressed JSON contains both orders.
Divide the pooled original median by the auto median at each prompt length.

| Model / graph | Rows | Workspace MiB fixed → auto | First token 16 / 128 / 512 | Next 16 at 16 / 128 / 512 |
| --- | --- | --- | --- | --- |
| SmolLM2-135M-Instruct ONNX | 512 | 33 → 65 | .996 / .991 / 1.508 | 1.000 / .999 / .999 |
| SmolLM2-135M-Instruct Torch | 512 | 33 → 65 | .984 / 1.011 / 1.507 | 1.000 / 1.002 / 1.001 |
| Qwen3-0.6B ONNX | 192 | 109 → 128 | 1.005 / 1.009 / 1.120 | 1.001 / 1.000 / 1.001 |
| Qwen3-0.6B Torch | 192 | 109 → 128 | .994 / 1.003 / 1.120 | 1.000 / 1.001 / 1.001 |

Output hashes match within each panel and all recorded top scores match
between widths. Larger reservations trade memory for fewer prompt splits.
These internal comparisons do not establish external release parity.
