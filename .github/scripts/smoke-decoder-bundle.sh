#!/bin/sh
# Run a trusted, relocated decoder with no builder or Python on PATH.
set -eu
[ "$#" = 1 ] || { echo "usage: $0 BUNDLE" >&2; exit 2; }
bundle=$(realpath -e "$1")
test -f "$bundle/runtime.json"
test ! -e "$bundle/libexec"
test ! -e "$bundle/exports"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
# Validate the local runtime before launching either executable. Only
# fixed package paths may be read from a trusted release directory.
cd "$bundle"
jq -e '.schema == "decoder-runtime-v1"' runtime.json >/dev/null
for file in bin/muxrt bin/muxrt-cuda-probe LICENSE THIRD-PARTY-NOTICES.txt; do
    digest=$(jq -er --arg file "$file" '.files[$file]' runtime.json)
    test "$digest" = "$(sha256sum "$file" | cut -d' ' -f1)"
done
for entry in tokenizer.json:tokenizer package/muxrt_model.json:manifest; do
    digest=$(jq -er --arg key "${entry#*:}_sha256" '.[$key]' text.json)
    test "$digest" = "$(sha256sum "${entry%:*}" | cut -d' ' -f1)"
done
if [ -f policy.json ] || jq -e '.files | has("policy.json")' runtime.json >/dev/null; then
    for file in policy.json text.json deploy.json; do
        digest=$(jq -er --arg file "$file" '.files[$file]' runtime.json)
        test "$digest" = "$(sha256sum "$file" | cut -d' ' -f1)"
    done
    jq -e --slurpfile runtime runtime.json --slurpfile deploy deploy.json --slurpfile text text.json '
        .schema == "graph-decoder-v1" and
        .host_sha256 == $runtime[0].files["bin/muxrt"] and
        .artifact.direct_stream == $deploy[0].direct_stream and
        .artifact.manifest_sha256 == $text[0].manifest_sha256 and
        .tokenizer_sha256 == $text[0].tokenizer_sha256
    ' policy.json >/dev/null
    for entry in worker:worker weights.bin:weights muxrt_model.json:manifest; do
        digest=$(jq -er --arg key "${entry#*:}_sha256" '.artifact[$key]' policy.json)
        test "$digest" = "$(sha256sum "package/${entry%:*}" | cut -d' ' -f1)"
    done
else
    # A local preview carries the source receipt instead of a release policy.
    # Older preview receipts cover just the binaries and notices.
    if jq -e '.files | has("sources.json") or has("text.json") or has("deploy.json")' runtime.json >/dev/null; then
        for file in sources.json text.json deploy.json; do
            digest=$(jq -er --arg file "$file" '.files[$file]' runtime.json)
            test "$digest" = "$(sha256sum "$file" | cut -d' ' -f1)"
        done
    fi
    jq -e --slurpfile runtime runtime.json --slurpfile plan prefix-plan.json '
        .host_sha256 == $runtime[0].files["bin/muxrt"] and
        (.planned_from == "onnx" or .planned_from == "pt2") and
        (.sources | all(.[]; type == "string" and test("^[0-9a-f]{64}$"))) and
        ((.schema == "decoder-sources-v1" and (.sources | keys) == ["onnx","pt2"] and
          .sources.onnx != .sources.pt2 and
          .checked.format == (if .planned_from == "onnx" then "pt2" else "onnx" end)) or
         (.schema == "decoder-source-only-v1" and
          .checked.format == .planned_from and (.sources | keys) == [.planned_from])) and
        .checked.schema == "graph-source-v1" and
        (.checked.graph_sha256 | test("^[0-9a-f]{64}$")) and
        .checked.graph_sha256 == $plan[0].graph_sha256 and
        .checked.weights_sha256 == $plan[0].weights_sha256 and
        .checked.weights_sha256 == .files["package/weights.bin"]
    ' sources.json >/dev/null
    for file in deploy.json prefix-plan.json package/worker package/weights.bin package/muxrt_model.json; do
        digest=$(jq -er --arg file "$file" '.files[$file]' sources.json)
        test "$digest" = "$(sha256sum "$file" | cut -d' ' -f1)"
    done
fi
cd "$work"
for pass in cold warm; do
    env -i HOME="$work" LD_LIBRARY_PATH="${LD_LIBRARY_PATH-}" PATH="$bundle/bin" MUXRT_CACHE="$work/cache" \
        "$bundle/bin/muxrt" generate "$bundle" "The capital of France is" 12 > "$pass"
done
cmp cold warm
test -s cold
cat cold
