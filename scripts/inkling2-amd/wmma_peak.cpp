// Peak WMMA rate on this card: f32 accumulate vs f16 accumulate, 16x16x16 f16 inputs.
// Build: "%HIP_PATH%bin/hipcc.bat" -O3 --offload-arch=gfx1100 -o wmma_peak.exe wmma_peak.cpp
// 143 TFLOPS f32 accumulator, 144 f16 on a 7900 XTX at 2.43 GHz (see NOTES-local.md).
#include <hip/hip_runtime.h>
#include <cstdio>

using halfx16_t = __attribute__((ext_vector_type(16))) _Float16;
using floatx8_t = __attribute__((ext_vector_type(8))) float;

#define NACC 8

__global__ void k_f32(float * out, int iters) {
    floatx8_t acc[NACC];
    halfx16_t a, b;
#pragma unroll
    for (int i = 0; i < 16; ++i) { a[i] = (_Float16)1; b[i] = (_Float16)1; }
#pragma unroll
    for (int k = 0; k < NACC; ++k) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[k][i] = 0.f;
    }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int k = 0; k < NACC; ++k) acc[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[k]);
    }
    float s = 0;
#pragma unroll
    for (int k = 0; k < NACC; ++k) {
#pragma unroll
        for (int i = 0; i < 8; ++i) s += acc[k][i];
    }
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

__global__ void k_f16(float * out, int iters) {
    halfx16_t acc[NACC];
    halfx16_t a, b;
#pragma unroll
    for (int i = 0; i < 16; ++i) { a[i] = (_Float16)1; b[i] = (_Float16)1; }
#pragma unroll
    for (int k = 0; k < NACC; ++k) {
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[k][i] = (_Float16)0;
    }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int k = 0; k < NACC; ++k) acc[k] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a, b, acc[k], 0);
    }
    float s = 0;
#pragma unroll
    for (int k = 0; k < NACC; ++k) {
#pragma unroll
        for (int i = 0; i < 16; ++i) s += acc[k][i];
    }
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

static void run(const char * name, int grid, int threads, int iters, int which, int ncu) {
    float * out = nullptr;
    hipMalloc(&out, 4096 * sizeof(float));
    hipEvent_t e0, e1;
    hipEventCreate(&e0);
    hipEventCreate(&e1);
    if (which == 1) { k_f16<<<grid, threads>>>(out, 64); } else { k_f32<<<grid, threads>>>(out, 64); }
    hipDeviceSynchronize();
    hipEventRecord(e0);
    if (which == 1) { k_f16<<<grid, threads>>>(out, iters); } else { k_f32<<<grid, threads>>>(out, iters); }
    hipEventRecord(e1);
    hipEventSynchronize(e1);
    float ms = 0;
    hipEventElapsedTime(&ms, e0, e1);
    const double warps = double(grid) * (threads / 32.0);
    const double inst = warps * double(iters) * NACC;
    const double flops = inst * 2.0 * 16 * 16 * 16;
    printf("%-7s grid %4d thr %3d : %7.2f ms  %7.2f TFLOPS  %5.2f WMMA/cycle/CU (CU=%d)\n",
        name, grid, threads, ms, flops / (ms * 1e-3) / 1e12, inst / (ms * 1e-3) / ncu / 2.4e9, ncu);
    hipFree(out);
    hipEventDestroy(e0);
    hipEventDestroy(e1);
}

int main() {
    int ndev = 0;
    hipGetDeviceCount(&ndev);
    int best = 0, best_cu = 0;
    printf("devices: %d\n", ndev);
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
    const int iters = 100000;
    for (int thr : {128, 256, 512}) {
        run("f32acc", ncu * 4, thr, iters, 0, ncu);
    }
    for (int thr : {128, 256, 512}) {
        run("f16acc", ncu * 4, thr, iters, 1, ncu);
    }
    return 0;
}
