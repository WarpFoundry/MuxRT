# Preparing a local reference release

On the original nine Qwen4 FP4-Local shards, the mean wall time for `muxrt prepare` fell from 58.81 to 26.09 seconds across two runs per build. This is a release preparation measurement. It includes catalog resolution and verification, excludes import, worker startup and generation, and says nothing about warm inference throughput.

| Order | Host | Wall seconds |
|---:|---|---:|
| 1 | Serial | 65.85 |
| 2 | Parallel | 24.99 |
| 3 | Parallel | 27.18 |
| 4 | Serial | 51.77 |

Each arm used a separate empty release cache on the same machine. The system file cache was left intact. Background builds overlapped some measurements. All four processes reported the same model revision and the transition from local to installed. The GPU UUID was replaced with GPU-0. See [binary hashes](binaries.sha256) and [observations](prepare.jsonl).

For reference storage the host verifies large local data files in batches of up to four readers. The CPU availability limit also applies. The existing digest, source stamp checks before and after publication, and temporary staging directory remain in effect. Copied objects and remote fetches keep their previous path. A damaged second shard must leave no published release.

Build the host before and after the change using `cargo build --release --locked -p muxrt --features decoder-chat --bin muxrt`. Import the [matrix package](../compute-mode/) once. From this directory run `bash run.sh "$CONTROL" "$TRIAL" "$DEPLOY/deploy.json" > fresh.jsonl` and `jq -es -f check.jq fresh.jsonl`. Use prepare.jsonl to check the archive. The test command is `cargo test --release --locked -p muxrt-host --lib`. Two consecutive runs in the same explicit cache passed all 114 tests after making the preparation fixture unique per invocation.
