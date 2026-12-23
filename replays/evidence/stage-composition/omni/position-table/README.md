# Fixed rotary table in the multimodal package

This variant of the text-only attention provider builds a BF16 rotary table for 1,024 positions at activation. A session retains a private cursor and borrows immutable rows. A request outside the table range uses the original multimodal decode. Prefill always uses the checkpoint implementation.

Four new service starts ran provider/eager/eager/provider with the same checkpoint, 42 ms cooperative budget, group size and fixed grant. All 96 timed responses reproduced the archived outputs. Every start also verified two overlapping sessions. The table contains raw median client milliseconds over eight calls per input and execution path.

| Input | Eager / table, ms | Resident greedy in eager / table starts, ms |
|---|---:|---:|
| Image | 202.63 / 201.12 | 202.65 / 203.40 |
| Audio | 417.24 / 418.87 | 415.24 / 419.57 |
| Image and audio | 311.87 / 317.35 | 314.58 / 316.05 |

The table reduced latency for the image example, while audio and combined-input latency increased. Resident reference latency also varied between starts. These three inputs give insufficient grounds for an automatic route based on modality. The original deployment selection remains available. Apply the [qualification patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/omni/position-table/prototype.patch.gz) to f1ef55a and run the [Omni replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/omni/README.md) with its text-attention option. [Medians and startup times](summary.json) · [Paired traces and grants](trials.json.gz)
