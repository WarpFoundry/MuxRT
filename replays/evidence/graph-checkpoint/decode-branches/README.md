# Independent branches in one captured continuation

MuxRT 87d433b8, CUDA 13, sm_120, RTX 5060 Ti. Both arms run the
[15-step probe](../decode-burst/) with identical frozen BF16 plans.
Use the same build, import and replay commands there, adding
`--compare-branches` to the Python invocation. Recompute from this checkout
with `PYTHONPATH=. python3 -B replays/evidence/graph-checkpoint/decode-branches/recheck.py`.

The worker changes capture edges for consecutive single-row projections
and rotations with immutable weights. Each operation waits on earlier
conflicting byte ranges, including readers of reused scratch space.
Every other operation joins the outstanding leaves. A fork counts an
opportunity for the GPU scheduler, not proof of simultaneous execution.
Per continuation SmolLM2 had 900 opportunities among 4590 nodes and
Qwen3 had 840 among 4290 nodes. Node counts matched the serial arm.

ONNX runs serial then branched, Torch Export runs the reverse order.
Each arm discards six prompts per import and retains eight of each length.
All 192 measured requests matched the archived sequences on the final
launch. The table reports median GPU milliseconds for the 15 steps,
using the median of three warm launches per request.

| Model | Input | Serial | Branched | Time saved |
|---|---:|---:|---:|---:|
| SmolLM2 | 16 | 20.348 | 18.980 | 6.72% |
| SmolLM2 | 128 | 20.752 | 19.322 | 6.89% |
| SmolLM2 | 512 | 22.482 | 21.107 | 6.12% |
| Qwen3 | 16 | 54.345 | 52.850 | 2.75% |
| Qwen3 | 128 | 54.781 | 53.401 | 2.52% |
| Qwen3 | 512 | 58.361 | 56.886 | 2.53% |

Capture and instantiation are excluded. The private worker repeats the same
request at fixed addresses. It cannot safely reuse these graphs across
requests. Before changing the runtime, measure the cost of issuing these
dependencies once per request with fresh state and include client time.
Neither the external engines nor the quality panel were rerun.
