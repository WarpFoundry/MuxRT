# Session ownership and device admission

Two simultaneous sessions of the 8B short package requested 15,616 MiB on the RTX 5060 Ti. With 15,609 MiB free and 128 MiB of device headroom, MuxRT reported 15,481 MiB grantable. No worker or reservation was created. The queued qualification request was cancelled. No two-session throughput or output result is reported for this 8B deployment.

The original 4B buffered DFlash package admitted two sessions, reproduced two interleaved 256-token outputs, rejected an oversized input and released its fixed grant. The AxonMill CUDA regression in `tests/test_tree_kv_columns.py` separately exercises the new column bank across two sessions on a small dense transformer. It switches owners after committing both main and sibling paths, then compares predictions, hidden features and the materialized KV of every layer with the per-layer copy implementation. Both the strided-bank test and the session test passed on the device.

[8B capacity observation](8b-two-session-capacity.json) · [4B service trace](4b-interleaved.json)
