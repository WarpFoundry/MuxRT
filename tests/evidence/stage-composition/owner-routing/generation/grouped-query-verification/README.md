# Group masked queries during target verification

On the RTX 5060 Ti, the 4B XPress target previously expanded each KV head into four copies before masked scaled dot-product attention. The new package folds the query group into the query-row dimension, reuses each original KV head and repeats the visibility mask in the corresponding row order. Unmasked prefill retains its existing attention backend. The release binds the implementation to its own attention modules at load. The scheduler, worker protocol, model weights and fixed grants are identical to the control.

| Qwen3-4B workload | Prior service decode / request tok/s | Screening package | Installed release |
|---|---:|---:|---:|
| Short, 42 requests | 242.881 / 213.618 | 247.926 / 217.507 | 248.536 / 217.994 |
| Long, 64 requests | 117.931 / 113.358 | 123.808 / 118.719 | 124.020 / 118.937 |

Each cell represents one independent service start, batch one and four warmups. The candidate rows matched all frozen token IDs and retained the original per-workload stop policy, CPU affinity, controller digest and fixed memory grants. The release improved decode throughput by 2.33% on short requests and 5.16% on long requests against the preceding shipped controller and package. The screen and release ran sequentially. These observations do not estimate run-to-run variance.

The optional operator lives in AxonMill commit `fc6b930` in `axonmill/runtime/masked_query_groups.py`. The release uses a copy of that module inside the model package. Package hashes, prior results and per-start measurements are in the [4B comparison](4b-comparison.json).

Two earlier implementation choices failed qualification. Selecting cuBLASLt for the worker changed GSM8K prompt 1 at output index 54 from token 3491 to 62619. A BF16 gate kernel matched 65,280 finite BF16 SiLU inputs and three additional packed projection tensors bit for bit, then failed the package's CUDA Graph warmup under the fixed allocator. The installation uses the original BLAS and gate implementation.

## FP8 target and tree visibility

The same package operator ran with a Qwen3-8B FP8 target and DSpark proposal tree. The query groups repeat each node's own visibility row. Each of 42 short and 64 long requests reproduced its frozen output, including branches with sibling nodes. The short panel improved from 212.486 to 215.994 decode tok/s and from 184.384 to 187.083 request tok/s. The long panel improved from 107.166 to 111.341 decode tok/s and from 95.204 to 98.464 request tok/s. Model weights, tree policy and fixed grants matched the preceding service. The package uses the same operator source as the 4B release. [8B package identity, rates and grants](8b-comparison.json)

Two interleaved 4B requests returned their exact 256-token sequences after 44 and 28 dispatches. A request beyond the declared context was rejected. A subsequent request matched its reference prefix, and unload released the fixed grant. [Interleaved sessions](4b-sessions.json) · [Excluded package identities and failures](rejected.json)
