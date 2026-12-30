// Same monotonic clock as native_stock/kernel_trace.cpp.
#include <cstdio>
#include <ctime>
int main() {
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC, &now)) return 1;
    std::printf("%llu\n", now.tv_sec*1000000000ull+now.tv_nsec);
}
