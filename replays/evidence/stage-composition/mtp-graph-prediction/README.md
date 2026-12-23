# Sharing a verifier prediction provider across model packages

The Qwen3.5 MTP verifier can select the same dense BF16 greedy head as the Qwen3 XPress and DSpark graph packages. Its release binds three slots at activation. The prefill provider owns interruptible layer execution, the recurrent provider prepares the verifier's decay parameters and the prediction provider prepares width-specific graph storage. A graph without prediction support rejects this binding at load. The scheduler sees the same grant and cooperative steps. The optional builder flag is `--graph-prediction`. [Package builder](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/mtp_recurrent_package.py)

On an RTX 5060 Ti, the control and candidate used identical frozen inputs, stop policies, output lengths, fixed quotas and CPU affinity. The controller ran control, candidate, candidate, control independently on each panel. Each start included four warmups. Pooled rates divide all eligible tokens by their total elapsed time. The candidate adds the prediction stage and the package's graph implementation required to execute it.

| Qwen3.5-0.8B panel | Exact requests per arm | Control decode tok/s | Candidate decode tok/s | Control request tok/s | Candidate request tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 96 | 367.61 | 367.78 | 332.18 | 332.05 |
| Long | 256 | 361.75 | 362.04 | 346.50 | 347.06 |

One initial run of each panel preceded the crossover. Its timings are archived separately. [Initial traces](initial)

The long-panel gain was small on both starts. Short end-to-end throughput was slightly lower. The existing deployment profiles remain the defaults. A direct replay interleaved three sessions, checked 50 tensors per case, checked a first-token stop, and confirmed that releasing a partial session freed its state. [Crossover traces and receipts](crossover) · [Rates by start](crossover.json) · [Interleaved model state](interleaved-states.json)

The release worker subsequently added a load-time check that an older verifier actually implements the prediction provider interface. Both an old graph and a missing graph failed this check before serving a session. A fresh build of the final package and controller reproduced all 48 short and 128 long token sequences. [Final package traces and activation receipts](final)
