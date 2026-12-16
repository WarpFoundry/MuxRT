# Native arrivals and KV progress

Use the first dispatch size in each [traced burst](../README.md) as
the number of requests to send immediately. Send any remaining requests
after a 10 ms pause. This replays the wave sizes, leaving MuxRT free to
schedule execution. The hardware, four-session worker, model, request
order, greedy policy and output budgets match the production NVFP4
captures from the [split experiment](../../README.md).

For each run check that only the planned gaps exceed 9 ms in accepted
timestamps. The 35 deliberate gaps per run measured 10.023 to 10.631 ms
across the three modes. Check each cache commit against the balanced
window size, allow page reservations only before a long mixed prompt,
require 64 outputs per request and reconstruct the host dispatches
from their shared start timestamps and reported widths.

| Mode | Prompt cap | Mixed dispatches | Bursts with mixing | Changed token streams /256 |
| --- | ---: | ---: | ---: | ---: |
| Default | 1024 | 0 | 0 | 0 |
| Explicit chunks | 320 | 0 | 0 | 0 |
| Mixed prefill and decode | 320 | 131 | 64 | 0 |

All 16384 token IDs per mode matched the corresponding original
production bursts. Wide host dispatches can execute as separate pairs
in the CUDA plugin. These results apply to this device, model, layout
and workload. They do not establish universal batch invariance or
recover the asynchronous stock successes missing in production.

Run with the original four-slot CLI. Place gzipped copies of the JSON
runs beside this file in a scratch checkout for the offline check.

```sh
T=replays/benchmarks/native_stock
python "$T/four_arrivals.py" "$FP" "$CLI" "$FRESH_DIRECTORY"
python "$T/check_four_arrivals.py" "$FP"
```
