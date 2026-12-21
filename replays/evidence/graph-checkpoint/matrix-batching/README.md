# Mixed-length matrix requests on CUDA

AxonMill 3772222 built the same bounded BF16 forward graph from two
exports and compared widths 1, 2 and 4 using round-robin on an RTX
5060 Ti with driver 595.112.07. The host was built with native-chat,
the graph worker for sm_120 and the current graph builder. Each input
had four columns and 1 to 8 rows. The [ONNX](run-0.json.gz) and
[Torch](run-1.json.gz) reports cover both process orders. Each process
ran a full pass and at least 150 ms of warmup before 15 measured passes.

**The [published policy](policy.json) kept width one.** Both wider
plans lost on latency and P95. The numbers are minimum ratios of control
to candidate time over mixes, orders and both captures. P95 uses each
individual completion time from the group write. Brief GPU peaks may
escape the 10 ms sampler. This small graph tests admission, numerical
equivalence and fallback. It provides no external engine comparison.

| Width | Screen median | Screen P95 | Holdout median | Holdout P95 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 1 | 1 |
| 2 | 0.865 | 0.618 | 0.178 | 0.166 |
| 4 | 0.209 | 0.145 | 0.280 | 0.252 |

Timed outputs matched the control. The published directory passed
selection with a 1 MiB session budget and separately replayed all holdout
requests. In a [second CUDA check](native.json) the input and output
widths were both 16. Four simultaneous requests shared pointwise work.
Lengths 1, 5 and 8 used one projection call. Length 12 ran its own.
After native replacement the opaque region ran per request and the same
three requests still shared the projection. All responses matched Torch.

## Reproduction

Use absolute HOST, WORK and AXONMILL paths. Run from MuxRT with a fresh
WORK and the CUDA fixture from the [row range test](../dynamic-rows/README.md)
built at WORK/demo.so.

```sh
r=replays/evidence/graph-checkpoint/matrix-batching
(cd "$AXONMILL" && python3 -B -c '
import sys
from pathlib import Path
from tests.check_dynamic_rows import exports
exports(Path(sys.argv[1]))' "$WORK")
PYTHONPATH="$AXONMILL" python3 -Bm axonmill.compilers.compete_matrices \
  --muxrt "$HOST" --source "$WORK/input.onnx" --source "$WORK/input.pt2" \
  --measure replays.benchmarks.graph_variants:compare --max-session-mib 4 \
  --widths 1 2 4 --scheduler round-robin --row-range 1 8 --repeats 15 \
  --screen "$r/screen.json" --holdout "$r/holdout.json" --output "$WORK/winner"
(cd "$AXONMILL" && python3 -Bm tests.check_matrix_batch "$HOST" "$WORK/demo.so")
```

To reproduce only the offline decision, decompress the two reports into
WORK, then run select_regions with run-0.json, --repeat run-1.json and
--max-session-mib 4. Compare the JSON output byte for byte with policy.json.
