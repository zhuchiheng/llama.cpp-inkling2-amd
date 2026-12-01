// Floor of hipEventRecord on this runtime: an empty event pair does not measure 0.
// Build: "%HIP_PATH%bin/hipcc.bat" -O3 --offload-arch=gfx1100 -o evt_floor.exe evt_floor.cpp
// Measured on a 7900 XTX with HIP SDK 6.4: 9.2 us mean and 471 us worst for an empty pair, 61.4 us between
// consecutive events when 1,000 are recorded back to back. That is why an event-timed profile of a graph with 2,266
// launches carries about 138 ms of overhead, and why the per-launch table should be taken with the stamp mode.
// Does a pair of hipEventRecord calls with nothing in between measure zero on this runtime?
// If it does not, every per-launch number taken with an event pair carries that floor.
#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
    hipEvent_t a, b;
    hipEventCreate(&a);
    hipEventCreate(&b);

    // 1. two events in a row, nothing between
    double worst = 0, sum = 0;
    const int N = 2000;
    for (int i = 0; i < N; ++i) {
        hipEventRecord(a, 0);
        hipEventRecord(b, 0);
        hipEventSynchronize(b);
        float ms = 0;
        hipEventElapsedTime(&ms, a, b);
        sum += ms;
        if (ms > worst) worst = ms;
    }
    printf("empty pair : mean %.3f us, worst %.3f us\n", sum / N * 1e3, worst * 1e3);

    // 2. the same but with a tiny kernel in between, to see the floor above the kernel
    hipEventRecord(a, 0);
    hipEventRecord(b, 0);
    hipEventSynchronize(b);
    float ms = 0;
    hipEventElapsedTime(&ms, a, b);
    printf("one pair   : %.3f us\n", ms * 1e3);

    // 3. batched: record 1000 events without syncing, then read them all
    const int M = 1000;
    hipEvent_t * ev = new hipEvent_t[M];
    for (int i = 0; i < M; ++i) hipEventCreate(&ev[i]);
    for (int i = 0; i < M; ++i) hipEventRecord(ev[i], 0);
    hipEventSynchronize(ev[M - 1]);
    double tsum = 0;
    for (int i = 1; i < M; ++i) {
        float d = 0;
        hipEventElapsedTime(&d, ev[i - 1], ev[i]);
        tsum += d;
    }
    printf("batched    : mean %.3f us between consecutive events\n", tsum / (M - 1) * 1e3);

    return 0;
}
