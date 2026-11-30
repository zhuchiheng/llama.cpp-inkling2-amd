// Peak int8 WMMA rate on this card, for the dense Q8_0 projections (MMQ path).
// Build: "%HIP_PATH%bin/hipcc.bat" -O3 --offload-arch=gfx1100 -o wmma_peak_i8.exe wmma_peak_i8.cpp
// 145 TOPS on a 7900 XTX, the same rate as FP16 (143 TFLOPS): int8 buys no rate on gfx1100.
// Each call is one 16x16x16 i8 op; ggml calls it twice per 16x16x16 logical op to split K in halves.
#include <hip/hip_runtime.h>
#include <cstdio>

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

#define NACC 16

__global__ void k_i8(float * out, int iters) {
    int32x8_t acc[NACC];
    int32x4_t a, b;
#pragma unroll
    for (int i = 0; i < 4; ++i) { a[i] = 1; b[i] = 1; }
#pragma unroll
    for (int k = 0; k < NACC; ++k) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[k][i] = 0;
    }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int k = 0; k < NACC; ++k) {
            acc[k] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, acc[k], true);
            acc[k] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, acc[k], true);
        }
    }
    int s = 0;
#pragma unroll
    for (int k = 0; k < NACC; ++k) {
#pragma unroll
        for (int i = 0; i < 8; ++i) s += acc[k][i];
    }
    if (threadIdx.x == 0) out[blockIdx.x] = float(s);
}

static void run(const char * name, int grid, int threads, int iters, int ncu) {
    float * out = nullptr;
    hipMalloc(&out, 4096 * sizeof(float));
    hipEvent_t e0, e1;
    hipEventCreate(&e0);
    hipEventCreate(&e1);
    k_i8<<<grid, threads>>>(out, 64);
    hipDeviceSynchronize();
    hipEventRecord(e0);
    k_i8<<<grid, threads>>>(out, iters);
    hipEventRecord(e1);
    hipEventSynchronize(e1);
    float ms = 0;
    hipEventElapsedTime(&ms, e0, e1);
    const double warps = double(grid) * (threads / 32.0);
    // each call is one 16x16x16 i8 op: 2*16*16*16 flops
    const double ops = warps * double(iters) * NACC * 2.0 * (2.0 * 16.0 * 16.0 * 16.0);
    printf("%-7s grid %4d thr %3d : %7.2f ms  %7.2f TOPS  %5.2f op/cycle/CU (CU=%d)\n",
        name, grid, threads, ms, ops / (ms * 1e-3) / 1e12, ops / 2.0 / (ms * 1e-3) / ncu / 2.4e9, ncu);
    hipFree(out);
    hipEventDestroy(e0);
    hipEventDestroy(e1);
}

int main() {
    int ndev = 0;
    hipGetDeviceCount(&ndev);
    int best = 0, best_cu = 0;
    for (int d = 0; d < ndev; ++d) {
        hipDeviceProp_t p;
        hipGetDeviceProperties(&p, d);
        printf("  %d: %s  warp %d  cu/mp %d  clock %d kHz  arch %s\n", d, p.name, p.warpSize, p.multiProcessorCount, p.clockRate, p.gcnArchName);
        if (p.multiProcessorCount > best_cu) { best_cu = p.multiProcessorCount; best = d; }
    }
    hipSetDevice(best);
    hipDeviceProp_t p;
    hipGetDeviceProperties(&p, best);
    const int ncu = p.multiProcessorCount;
    printf("running on %d: %s (%d cu/mp)\n", best, p.name, ncu);
    for (int thr : {64, 128, 256, 512}) {
        run("i8", ncu * 4, thr, 100000, ncu);
    }
    return 0;
}
