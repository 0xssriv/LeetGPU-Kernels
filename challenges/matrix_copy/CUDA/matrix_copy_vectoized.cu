#include <cuda_runtime.h>

/*
   Copy matrix from one memory buffer to another using vectorization
 */

__global__ void copy_matrix_kernel(const float4* __restrict__ A, float4* __restrict__ B, int N_4packed ,int N) 
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if(idx < N_4packed)
    {
        B[idx] = A[idx];
    }
    int scalar_offset = ((N_4packed << 2) - N_4packed) + idx;
    if(scalar_offset < N)
    {
        const float* a = (const float*)A; 
        float* b = (float*)B; 
        b[scalar_offset] = a[scalar_offset];
    }
}


// A, B are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, float* B, int N) 
{
    const int N_THREADS = 256;
    const int N_linear = N*N;
    const int N_4packed = N_linear >> 2;
    const int remaining_scalars = N_linear & 3;
    const int thread_count = N_4packed + remaining_scalars;
    const int N_BLOCKS = (thread_count + N_THREADS - 1) / N_THREADS;

    copy_matrix_kernel<<<N_BLOCKS, N_THREADS>>>((const float4*)A, (float4*)B, N_4packed ,N_linear);
}
