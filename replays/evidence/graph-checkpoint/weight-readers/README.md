# Shared weight readers

Compare the Python import and digest operation separately from command-line
packaging. Each operation runs in a fresh interpreter, in forward and reverse
order. The CLI comparison checks all files byte for byte by SHA-256. The
direct probe checks both hashes against the corresponding mapping.json.
Each median is from two Linux peak RSS measurements. The native inspector
runs in a separate process and its RSS is excluded.

The [decoder verification inputs](../../decoder-verification/README.md)
use the standard ONNX export and a Torch export converted with AxonMill
upgrade_torch. The external variant stores the inline tensors in one file.
All three yield a 483-node graph and 269,038,208 bytes of BF16 weights.
The reports record the source file digest and the deployed weight digest.
The external ONNX file digest alone does not cover the sidecar.

Run from MuxRT with the same native worker for both versions. Set PT and
ONNX to absolute paths and use a Python environment containing both frameworks.

```sh
(
  set -eu
  tmp=$(mktemp -d)
  trap 'rm -r -- "$tmp"' EXIT
  git archive f666d39c builders/graph | tar -xC "$tmp"
  python3 - "$ONNX" "$tmp/external.onnx" <<'PY'
import onnx, sys
onnx.save(onnx.load(sys.argv[1]), sys.argv[2], save_as_external_data=True,
          location="weights.data", size_threshold=0)
PY
  for input in "$PT" "$ONNX" "$tmp/external.onnx"; do
    python3 -Bm replays.benchmarks.graph_import "$tmp" "$PWD" "$WORKER" "$input" --check-identity
  done
)
```

| Input | Direct before → after (MiB) | CLI before → after (MiB) |
| --- | ---: | ---: |
| [decoder.pt2](decoder.pt2.json) | 1212.8 → 957.6 | 957.9 → 957.9 |
| [decoder.onnx](decoder.onnx.json) | 572.0 → 570.2 | 570.2 → 570.3 |
| [external.onnx](external.onnx.json) | 317.3 → 60.6 | 60.9 → 60.8 |
