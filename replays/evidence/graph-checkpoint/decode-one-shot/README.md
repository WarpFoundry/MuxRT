# Single-request cost of issuing independent branches

MuxRT 254e878c, CUDA 13, RTX 5060 Ti, BF16. Repeat the
[decode burst instructions](../decode-burst/) with `--one-shot` added to
the Python invocation. Recompute from the repository root with
`PYTHONPATH=. python3 -B replays/evidence/graph-checkpoint/decode-one-shot/recheck.py`.

Each request starts from its own prompt. The same instrumented worker
compares ordinary submission, a second stream, and a fresh branched graph
launched once. The second stream runs paired projections and adjacent
rotations while the main stream may run an independent linear projection.
Events order the streams before inputs are consumed and before outputs are
reused. The graph mode uses the [broader dependency test](../decode-branches/).
The two modes allow different amounts of concurrency.

ONNX uses the order above and Torch Export reverses it. Six warmup
requests precede 24 measured requests per mode and frontend. All 288
measured sequences matched the archived IDs. Table entries are median
client milliseconds from receipt of the first ID through the final 15 IDs,
including submission, worker instrumentation, completion and response.
Graph mode includes capture, instantiation and destruction. GPU event
measurements in the raw reports exclude graph construction.

| Checkpoint | Input | Direct | Two streams | Fresh graph |
|---|---:|---:|---:|---:|
| SmolLM2 | 16 | 21.526 | 21.688 | 30.627 |
| SmolLM2 | 128 | 21.962 | 21.978 | 30.919 |
| SmolLM2 | 512 | 23.670 | 23.863 | 33.024 |
| Qwen3 | 16 | 55.403 | 55.087 | 63.799 |
| Qwen3 | 128 | 55.987 | 55.749 | 64.515 |
| Qwen3 | 512 | 59.424 | 59.235 | 67.979 |

Keep direct submission. Two streams changed time by less than 1% in
opposite directions across checkpoints. Rebuilding the graph every time
added 8.396 to 9.354 ms. Cross-request reuse would require validated live
bindings and a measured memory budget. No external peers were rerun.
