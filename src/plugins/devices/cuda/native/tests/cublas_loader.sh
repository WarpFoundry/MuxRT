#!/bin/sh
# No toolkit or GPU required. Use a unique soname to avoid the host CUDA stack.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/plugins/devices/cuda/native/include \
    -x c++ - -ldl -o "$work/resolve" <<'CPP'
#include <muxrt/cublas_loader.hpp>
#include <iostream>
int main() {
    auto lib=muxrt::cuda::open_blas("libmuxrt_probe.so.13");
    if (!lib) { std::cout<<"missing"; return 0; }
    auto fn=reinterpret_cast<int(*)()>(dlsym(lib,"identify"));
    if (!fn) return 1;
    std::cout<<fn();
    dlclose(lib);
}
CPP
fixture() {
    mkdir -p "$1"
    printf 'int identify(void){return %s;}\n' "$2" |
        cc -fPIC -shared -x c - -o "$1/libmuxrt_probe.so.13"
}
fixture "$work/system" 1
fixture "$work/custom/lib" 2
fixture "$work/toolkit/lib64" 3
fixture "$work/data/muxrt/optional/cublas-13/lib" 4
fixture "$work/home/.local/share/muxrt/optional/cublas-13/lib" 5
fixture "$work/home/lib" 6
cd "$work"
export HOME="$work/home" XDG_DATA_HOME="$work/data" CUDA_HOME="$work/toolkit" MUXRT_CUBLAS_ROOT="$work/custom"
test "$(LD_LIBRARY_PATH="$work/system" ./resolve)" = 1
unset LD_LIBRARY_PATH
test "$(./resolve)" = 2
unset MUXRT_CUBLAS_ROOT
test "$(./resolve)" = 3
unset CUDA_HOME
test "$(./resolve)" = 4
unset XDG_DATA_HOME
test "$(./resolve)" = 5
unset HOME
test "$(MUXRT_CUBLAS_ROOT=custom CUDA_HOME=toolkit XDG_DATA_HOME=data ./resolve)" = missing
test "$(cd home && MUXRT_CUBLAS_ROOT=. ../resolve)" = missing
