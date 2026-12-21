"""Instrument a disposable graph worker source copy, never the installed worker."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
def insert(name, key, replacement):
    path = root / name
    text = path.read_text()
    assert text.count(key) == 1
    path.write_text(text.replace(key, replacement))

insert("decode_graph.cuh", "    DecodeGraph()=default;", """
    struct Trace {
        cudaEvent_t start{}, end{};
        uint64_t begin_ns{}, submitted_ns{};
    };
    Trace timings[15];
    unsigned used=0;
    static uint64_t now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    DecodeGraph() {
        for (auto& t:timings) {
            check(cudaEventCreate(&t.start));
            check(cudaEventCreate(&t.end));
        }
    }
    void report() {
        if (!used) return;
        require(used==15,"expected 15 decode launches");
        check(cudaEventSynchronize(timings[used-1].end));
        auto* file=std::fopen(std::getenv("MUXRT_STEP_LOG"),"a");
        require(file,"missing probe log");
        for (unsigned i=0;i<used;++i) {
            auto& t=timings[i];
            float gap=0, duration=0;
            if (i) check(cudaEventElapsedTime(&gap,timings[i-1].end,t.start));
            check(cudaEventElapsedTime(&duration,t.start,t.end));
            std::fprintf(file,"%u %.6f %.6f %.6f\\n",i,
                         (t.submitted_ns-t.begin_ns)*1e-6,gap,duration);
        }
        std::fclose(file);
        used=0;
    }""")
insert("decode_graph.cuh", "    ~DecodeGraph() {", """    ~DecodeGraph() {
        for (auto& t:timings) {
            cudaEventDestroy(t.start);
            cudaEventDestroy(t.end);
        }""")
insert("decode_graph.cuh", "        check(cudaStreamBeginCapture", """        require(used<15,"too many launches");
        timings[used].begin_ns=now();
        check(cudaStreamBeginCapture""")
launch = "        check(cudaGraphLaunch(executable,cudaStreamPerThread));"
insert("decode_graph.cuh", launch, """        auto& t=timings[used++];
        t.submitted_ns=now();
        check(cudaEventRecord(t.start,cudaStreamPerThread));
""" + launch + """
        check(cudaEventRecord(t.end,cudaStreamPerThread));""")
insert("command_fence.cuh", "        covered();\n        active=false;\n    }\n    void cancel",
       "        decoder.report();\n        covered();\n        active=false;\n    }\n    void cancel")
