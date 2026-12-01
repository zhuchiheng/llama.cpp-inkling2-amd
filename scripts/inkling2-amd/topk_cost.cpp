// Cost of ink2_topk_rank_cuda in isolation, to check what the tracer attributes to it: the same grid, block and rank
// loop, with random logits so the ids scatter is exercised. 26.9 us on a 7900 XTX where GGML_CUDA_INK2_TRACE_GRAPH
// reports 2,681 us for the launch that contains it (see NOTES-local.md).
// Build: "%HIP_PATH%bin/hipcc.bat" -O3 --offload-arch=gfx1100 -o topk_cost.exe topk_cost.cpp
// Reproduce ink2_topk_rank_cuda<128> in isolation: 192 blocks of 8x128 threads, rank 128 experts per row.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cfloat>

#define RPB 8

__global__ void __launch_bounds__(RPB * 128, 1)
topk_rank(const float * logits, float * weights, int * ids, const float * bias, const int n_rows,
          const int n_used, const float scale) {
    __shared__ float s_sel[RPB][128];
    __shared__ float s_w[RPB][32];

    const int e = threadIdx.x;
    const int wy = threadIdx.y;
    const int row = blockIdx.x * blockDim.y + wy;
    const bool active = row < n_rows;

    float wt = 0.f;
    if (active) wt = logits[(long long) 128 * row + e];
    __syncthreads();

    float sel = 0.f;
    if (active) {
        wt = 1.f / (1.f + expf(-wt));
        sel = wt + bias[e];
        s_sel[wy][e] = sel;
    }
    __syncthreads();

    if (active) {
        int rank = 0;
#pragma unroll 8
        for (int j = 0; j < 128; j += 4) {
            const float4 v = *(const float4 *) &s_sel[wy][j];
            rank += (v.x > sel || (v.x == sel && j + 0 < e)) ? 1 : 0;
            rank += (v.y > sel || (v.y == sel && j + 1 < e)) ? 1 : 0;
            rank += (v.z > sel || (v.z == sel && j + 2 < e)) ? 1 : 0;
            rank += (v.w > sel || (v.w == sel && j + 3 < e)) ? 1 : 0;
        }
        if (rank < n_used) {
            ids[(long long) 128 * row + rank] = e;
            s_w[wy][rank] = wt;
        }
    }
    __syncthreads();

    if (active && e < 32) {
        float v = 0.f, sum = 0.f;
        if (e < n_used) { v = s_w[wy][e] * scale; weights[(long long) n_used * row + e] = v; sum += v; }
    }
}

int main() {
    const int n_rows = 1536, n_used = 8;
    float *logits, *weights, *bias;
    int *ids;
    hipMalloc(&logits, 128LL*n_rows*4);
    hipMalloc(&weights, (long long)n_used*n_rows*4);
    hipMalloc(&bias, 128*4);
    hipMalloc(&ids, 128LL*n_rows*4);
    {
        // real logits: random, so the ranks scatter across the ids rows like a real router
        float * h = new float[128LL*n_rows];
        unsigned s = 12345u;
        for (long long i = 0; i < 128LL*n_rows; ++i) { s = s*1664525u + 1013904223u; h[i] = ((s >> 8) & 0xFFFF)/65536.0f*10.f - 5.f; }
        hipMemcpy(logits, h, 128LL*n_rows*4, hipMemcpyHostToDevice);
        delete[] h;
    }
    hipMemset(bias, 0, 128*4);

    const dim3 grid((n_rows + RPB - 1)/RPB);
    const dim3 block(128, RPB);
    for (int i = 0; i < 3; ++i) topk_rank<<<grid, block>>>(logits, weights, ids, bias, n_rows, n_used, 1.f);
    hipDeviceSynchronize();

    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    const int reps = 200;
    hipEventRecord(a);
    for (int i = 0; i < reps; ++i) topk_rank<<<grid, block>>>(logits, weights, ids, bias, n_rows, n_used, 1.f);
    hipEventRecord(b); hipEventSynchronize(b);
    float ms = 0; hipEventElapsedTime(&ms, a, b);
    printf("grid %u block %u x %u: %.3f ms per launch (%.1f us)\n", grid.x, block.x, block.y, ms/reps, ms*1e3/reps);
    return 0;
}
