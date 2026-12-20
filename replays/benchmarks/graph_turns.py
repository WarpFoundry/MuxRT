"""Build a private single-stream decoder probe with CUPTI-clock worker boundaries."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]

# Flush only after the last request. Never include prompt text, token IDs or session IDs.
CLOCK = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
extern "C" int cuptiGetTimestamp(uint64_t*);
namespace turn_probe {
struct Trace {
    struct Mark { uint64_t ns; const char* event; };
    Mark marks[65536];
    size_t used=0;
    ~Trace() {
        auto path=std::getenv("MUXRT_TURN_TRACE");
        if (!path || !used) return;
        auto out=std::fopen(path,"a");
        if (!out) std::abort();
        for (size_t i=0;i<used;++i)
            std::fprintf(out,"%llu %s\n",(unsigned long long)marks[i].ns,marks[i].event);
        std::fclose(out);
    }
};
static Trace trace;
static void mark(const char* event) {
    if (trace.used==65536) std::abort();
    auto& item=trace.marks[trace.used++];
    item.event=event;
    if (cuptiGetTimestamp(&item.ns)!=0) std::abort();
}
}
"""


def patch(path, edits):
    code = path.read_text()
    for needle, replacement in edits:
        if code.count(needle) != 1:
            raise ValueError(f"ambiguous worker marker at {needle}")
        code = code.replace(needle, replacement)
    path.write_text(code)


def build(folder, cupti, output):
    source = folder/"graph-cuda"
    shutil.copytree(ROOT/"extensions/graph-cuda", source)
    headers = folder/"include"
    shutil.copytree(ROOT/"src/platform/native/include", headers)
    worker = source/"worker.cu"
    worker.write_text(CLOCK+worker.read_text())
    command = 'const auto op = msg.at("op").get<std::string>();'
    patch(headers/"muxrt/model_worker.hpp", [
        (command, command+'\n            if (op=="tick" || op=="open_tick") turn_probe::mark("parsed");'),
        ('reply = envelope.dump();', 'reply = envelope.dump();\n            if (tick) turn_probe::mark("reply");')])
    copy = 'check(cudaMemcpy(latest,sample.data(),count*sizeof(int),cudaMemcpyDeviceToHost));'
    patch(source/"generation.cuh", [
        ('feedback<<<', 'turn_probe::mark("submit");\n    feedback<<<'),
        (copy, 'turn_probe::mark("copy");\n    '+copy+'\n    turn_probe::mark("ready");')])
    subprocess.run(["nvcc", "-std=c++17", "-O3", "--default-stream", "per-thread",
                    "-arch="+os.environ.get("MUXRT_GRAPH_ARCH", "compute_80"),
                    "-I"+str(headers), "-I"+str(ROOT/"src/plugins/devices/cuda/native/include"),
                    worker, "-ldl", "-Xlinker", cupti, "-Xlinker", "-rpath", "-Xlinker", cupti.parent, "-o", output],
                   check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cupti", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp), args.cupti.resolve(strict=True), args.output)
