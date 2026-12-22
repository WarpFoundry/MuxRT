"""Build an isolated instrumented graph worker from the production sources."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def replace(path, anchor, replacement):
    source = path.read_text()
    if source.count(anchor) != 1:
        raise ValueError(f"expected one {anchor} in {path}")
    path.write_text(source.replace(anchor, replacement))


def build(out):
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        src = root/"extensions/graph-cuda"
        shutil.copytree("extensions/graph-cuda", src)
        (root/"src").symlink_to(Path("src").resolve())
        shutil.copyfile(Path(__file__).with_name("submit_probe.cuh"), src/"submit_probe.cuh")
        replace(src/"worker.cu", '#include "decode_graph.cuh"',
                '#include "submit_probe.cuh"\n#include "decode_graph.cuh"')
        graph = src/"decode_graph.cuh"
        for anchor, before, after in [
            ("check(cudaStreamBeginCapture(", "probe.begin();", ""),
            ("check(cudaStreamEndCapture(", "", "probe.add(probe.capture);"),
            ("auto status=cudaGraphExecUpdate(", "++probe.updates; probe.start();", "probe.add(probe.update);"),
            ("check(cudaGraphLaunch(", "probe.before();", "probe.after();"),
        ]:
            line, = [line for line in graph.read_text().splitlines() if line.strip().startswith(anchor)]
            replace(graph, line, f"{before}\n{line}\n{after}")
        replace(graph, "if (!executable) check(cudaGraphInstantiate(&executable,graph.value,0));",
                """if (!executable) {
                    ++probe.builds; probe.start();
                    check(cudaGraphInstantiate(&executable,graph.value,0));
                    probe.add(probe.build);
                }""")
        fence = src/"command_fence.cuh"
        replace(fence, "auto output=resolve();", """bool waiting=!stops.is_null();
            if (waiting) { ++probe.stops; probe.start(); }
            auto output=resolve();
            if (waiting) probe.add(probe.stop);""")
        replace(fence, "covered();\n        active=false;\n    }\n    void cancel",
                "covered();\n        active=false;\n        probe.finish();\n    }\n    void cancel")
        replace(src/"generation.cuh", "if (ids.empty()) ids=read_predictions(sample,begin,end);",
                "if (ids.empty()) { probe.start(); ids=read_predictions(sample,begin,end); if (probe.captures) probe.add(probe.read); }")
        subprocess.run(["sh", "extensions/graph-cuda/build.sh", out.resolve()], cwd=root, check=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
