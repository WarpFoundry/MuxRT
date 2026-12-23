# Rejected borrowed draft input

A 4B XPress experiment replaced the DFlash decoder's cloned input window with a view into committed request history and assembled verifier input with a concatenation. All other files and the runtime were the same. Each of two starts per arm ran four warmups and the same 64 long or 42 short requests with eight worker CPUs, batch one, 12 verification rounds per turn and the buffered draft cache. The candidate ran first and last on both panels. Each input, output token sequence, proposal count, acceptance count and verifier round count matched across these frozen requests.

| Panel | Control decode tok/s | Borrowed decode tok/s | Control request tok/s | Borrowed request tok/s |
|---|---:|---:|---:|---:|
| Long | 117.806 | 117.960 | 113.223 | 113.358 |
| Short | 242.656 | 242.718 | 213.276 | 213.307 |

An independent CPU regression remapped the proposal anchor in place. The borrowed view changed the already committed first target ID from 54 to 55. The production adapter before this experiment protected that specific view, but an adapter remapping the preceding ID could still rewrite the prompt or earlier output. The accepted change gives the proposer its own history and verifies from the committed target ID. Its regression compares all eight output IDs against ordinary greedy generation and checks the original prompt. The borrowed implementation was discarded. These traces describe the rejected experiment. [Per-start measurements](summary.json) · [Regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/dflash_block.py)
