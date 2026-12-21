#!/bin/sh
# Instrument a private copy. Never install the probe as a production worker.
set -eu
out=$(realpath -- "${1:?expected a new probe path}")
test ! -e "$out"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp -r extensions/graph-cuda "$work/src"
cp replays/benchmarks/graph_cuda/decode_burst.cuh replays/benchmarks/graph_cuda/decode_branches.cuh "$work/src/"
mkdir -p "$work/include/muxrt"
sed '
/^namespace muxrt::cuda::projection {/a static thread_local cudaStream_t probe_stream=cudaStreamPerThread;
/<<</s/>>>/ ,0,probe_stream>>>/
' src/plugins/devices/cuda/native/include/muxrt/bf16_projection_rows.cuh > "$work/include/muxrt/bf16_projection_rows.cuh"
sed -i '
/kernel<<<rows\*(n\/width),32>>>/s/>>>/,0,panels::probe_stream>>>/
/rotate<<</s/>>>/,0,panels::probe_stream>>>/
s/\[inst\](const auto\& f,const auto\& spec,void\* dst){inst.launch(f,spec,dst);}/[inst](const auto\& f,const auto\& spec,void* dst){streams.before(inst.op,inst.args,f,spec,dst); bool branch=branches.before(inst.op,inst.args,f,spec,dst); inst.launch(f,spec,dst); if (branch) branches.after(); streams.after(inst.op);}/
/^#include "generation.cuh"/a #include "decode_burst.cuh"
/^            embedding(frame,args/i\
            if (frame.position==prompt_size(frame.request)) probe.begin();\
            if (frame.position>=prompt_size(frame.request)) probe.step();
/^                  if (measure && f.request.value("trace_top_scores"/i\
                  if (f.position>=prompt_size(f.request)) probe.finish();
' "$work/src/worker.cu"
test "$(grep -Fc "branches.before(" "$work/src/worker.cu")" = 1
for mark in probe.begin probe.finish; do
    test "$(grep -Fc "$mark();" "$work/src/worker.cu")" = 1
done
sed "s|-Isrc/platform|-I$work/include -Isrc/platform|;s|extensions/graph-cuda/worker.cu|\"$work/src/worker.cu\"|" "$work/src/build.sh" > "$work/build.sh"
sh "$work/build.sh" "$out"
