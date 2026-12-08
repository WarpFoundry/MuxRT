# Replays

Everything here needs inputs the automated suite cannot assume: a CUDA or NPU device,
downloaded checkpoints, a built `muxrt` binary, or minutes of wall-clock time. Nothing in
`tests/` imports from this directory (`tests/boundaries/layers.py` enforces it), so
`python3 -m tests` stays runnable on a bare checkout.

| Directory | What it holds |
| --- | --- |
| `integration/` | End-to-end service replays: real models through one local host, device relocation, multi-GPU mixtures. |
| `plugins/`, `runtime/`, `scheduler/` | Trials of one subsystem against real hardware or real packages. Same split as `tests/`. |
| `benchmarks/` | Measurement scripts. Each subdirectory has its own README; `test_*.py` there are fast unit tests of the benchmark code and run with the automated suite. `scheduler_ticks/` holds the Cargo benches. |
| `evidence/` | Recorded results (JSON/JSONL and per-experiment READMEs) that docs cite. Data, not code. |

## Running one

Every module is a CLI; `--help` lists its inputs.

```sh
cargo build                                   # most replays drive target/debug/muxrt
python3 -m replays.integration.four_gpu_tasks --help
python3 -m replays.scheduler.device_headroom --help
```

Shared drivers (the local service, NPU helpers, device headroom probes) live in
`tests/harness/`. A replay imports from there; the harness never imports a replay.

## Adding one

- A check that runs in seconds on any machine belongs in `tests/`, not here.
- Put reusable setup in `tests/harness/` and keep the replay module to argument parsing
  and the trial itself.
- If a doc quotes a number, record it under `evidence/` and link the file from the doc.
