# Stateless worker input framing

The experiment serialized INFER directly from the request, like cooperative OPEN. It preserved the terminal-call protocol and its optional scheduling budget. The integration controller at bd7a3aa used the original encoding. The alternative lives on `experiment/stateless-input-frame` at 58cc143. MuxRT retains the integration controller's encoding after the following crossovers.

The real Intel NPU worker, MNIST graph and sample were identical in all 32 service starts. Each start verified accelerator activity, the expected class 3, SDK parity and rejection of a malformed warmup. Two eight-start series per CPU setting reversed every treatment assignment. Each arm served 808 measured short requests and 2,408 warmed requests. The short series inherited CPU placement with 101 measurements per start. The warmed series constrained the full benchmark process tree to CPUs 0–7, with 64 warmups and 301 measurements per start. P95 uses inclusive interpolation.

| NPU latency, median / P95 in µs | Original | Borrowed input |
|---|---:|---:|
| Short, first order | 1176 / 1564 | 1069 / 1460 |
| Short, reversed | 1159 / 1526 | 1305 / 1931 |
| Short, both | 1167 / 1542 | 1195 / 1847 |
| Warm, first order | 1722 / 2126 | 1684 / 2105 |
| Warm, reversed | 1768 / 2127 | 1662 / 2059 |
| Warm, both | 1744 / 2127 | 1673 / 2087 |

A second benchmark isolated transfer of integer arrays through the public Unix service to a checksum worker. Each request checked the result, length and negotiated 42 ms grant. The CPU-set 0–7 replay used four starts per controller with 60 measured requests and 16 warmups at each size. At 262,144 elements the borrowed path reduced median latency from 29.72 to 28.40 ms and median controller high-water RSS from 33,162 to 24,836 KiB. With 16 elements median latency increased from 51 to 221 µs. RSS is the lifetime peak of each service after processing the indicated input sizes in ascending order. The independent inherited-CPU series also improved time and memory for the two largest inputs. These are transport measurements with a CPU checksum and do not establish inference throughput for a large model. The short NPU result changed direction with launch order and the pooled tail regressed, so the memory savings alone do not qualify a global change.

Run `python3 -m replays.benchmarks.scheduler_ticks.stateless_inputs CONTROL CANDIDATE OUTPUT` for the inherited-CPU series. For the pinned series prefix the command with `taskset -c 0-7` and append `--candidate-first --warmups 16 --requests 60`. The NPU replay uses the [native single-call harness](../../npu/stateless-inference/README.md) and the archived worker digest. [Aggregate statistics and service digests](summary.json) · [Native measurements](npu-trials.json.gz) · [Transport measurements](cpu-trials.json.gz)
