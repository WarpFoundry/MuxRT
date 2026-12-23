# Public Unix socket handler reuse

When the service has an idle handler, the listener hands it the next connection. When the handler is occupied, another client can immediately submit, append, cancel or inspect an instance through a separate handler. A Rust test holds an inference reply open while a second connection sends a cancellation and receives its acknowledgement.

The CPU crossover measured the routing-only controller and the same controller with handler reuse. Four independent starts per executable served 60 measured requests per payload size after 16 warmups. The client opens a new Unix connection for every call. All 1,440 timed results matched the input array length and the expected sum.

| Input elements | Previous median, µs | Reused median, µs | Previous P95, µs | Reused P95, µs |
|---:|---:|---:|---:|---:|
| 16 | 122.2 | 110.6 | 207.5 | 171.6 |
| 8,192 | 836.2 | 853.1 | 977.7 | 955.4 |
| 65,536 | 7,218.5 | 6,957.7 | 7,434.7 | 7,166.8 |

[Binary identities and timings](payloads.json) · [Raw calls](payload-trials.json.gz) · [Replay driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/request_inputs.py)
