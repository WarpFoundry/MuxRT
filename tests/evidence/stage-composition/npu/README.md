# Native Intel NPU service replay

The pre-composition service (53f2977) and the service with stage support and its optimized worker pipe (33ae145) used the same installed NPU worker, compiled MNIST graph and input. Each process verified class 3, SDK/service output parity and rejection of an invalid warm-up shape. The container exposed the real accelerator to the unprivileged process through the render group.

The first ABBA replay used two independent starts and 101 timed requests per start with inherited CPU placement. The subsequent counterbalanced replay used four starts per executable, CPUs 0–7, 64 untimed requests and 301 timed requests per start. Each condition has its own comparison. The early sample improved at P95 and regressed at the median. The longer warmed series improved at both. The values in microseconds cover the service request and reply. The pooled P95 uses inclusive linear interpolation. [Latency summary](service-latency.json)
