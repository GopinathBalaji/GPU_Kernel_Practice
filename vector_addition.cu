#include <cuda_runtime.h>
#include <vector_types.h>

// Method 1: Basic 1D idx
// __global__ void vector_add(const float* A, const float* B, float* C, int N) {
//     int idx = blockIdx.x * blockDim.x + threadIdx.x;

//     if(idx < N){
//         C[idx] = A[idx] + B[idx];
//     }
// }



// Method 2: Grid-Stride loop + float4
/*
In this kernel, each thread processes 4 consecutive float elements at a time per loop iteration, then jumps forward by the total number of threads in the entire grid until the array is finished.
Here is a line-by-line breakdown of how the data is grouped, where .x, .y, .z, .w come from, and what each thread actually does.

1. Where do .x, .y, .z, .w come from?

float4 is a built-in CUDA vector struct defined in the CUDA headers (vector_types.h). Under the hood, it is simply a 16-byte struct containing four standard 32-bit floats:
cpp
struct __align__(16) float4 {
    float x, y, z, w;
};
Use code with caution.
When you execute:
cpp
const float4* a4 = reinterpret_cast<const float4*>(a);
Use code with caution.
You are not copying or rearranging any data in memory. You are just telling the compiler to view the flat array of individual floats as chunks of four floats:
• a4[0] maps directly to {a[0], a[1], a[2], a[3]} -> .x is a[0], .y is a[1], .z is a[2], .w is a[3].
• a4[1] maps directly to {a[4], a[5], a[6], a[7]} -> .x is a[4], .y is a[5], .z is a[6], .w is a[7].
Because the struct is 16-byte aligned (128 bits), reading float4 va = a4[i]; compiles into a single 128-bit memory load instruction (LDG.E.128) rather than four separate 32-bit loads.

2. Thread Setup & Grid Stride

cpp
int tid = blockIdx.x * blockDim.x + threadIdx.x;
int stride = blockDim.x * gridDim.x;
int n4 = n / 4;
Use code with caution.
• tid: The unique global ID of the current thread (from 0 to total_threads - 1).
• stride: The total number of threads launched across the entire GPU grid. For example, if you launch 2 blocks of 4 threads each, stride = 8.
• n4: The number of complete 4-element chunks in your array. (If n = 10, integer division 10 / 4 gives n4 = 2 full float4 chunks, covering 8 floats, with 2 floats left over).

3. What Each Thread Processes in the Loop

cpp
for (int i = tid; i < n4; i += stride) {
    float4 va = a4[i];
    float4 vb = b4[i];
    out4[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
}
Use code with caution.
Let's trace a concrete example where n = 42 floats (n4 = 10 chunks of 4 floats), and we launch stride = 4 total threads (tid 0, 1, 2, 3):
1. Iteration 1 (i = tid):
	• Thread 0 processes a4[0] -> adds a[0..3] + b[0..3] -> writes out[0..3].
	• Thread 1 processes a4[1] -> adds a[4..7] + b[4..7] -> writes out[4..7].
	• Thread 2 processes a4[2] -> adds a[8..11] + b[8..11] -> writes out[8..11].
	• Thread 3 processes a4[3] -> adds a[12..15] + b[12..15] -> writes out[12..15].
	• Notice how adjacent threads (0, 1, 2, 3) read adjacent 16-byte chunks (0..15, 16..31, etc.) in lockstep—this guarantees 100% coalesced global memory transactions across a warp.
2. Iteration 2 (i += stride, so i = tid + 4):
	• Thread 0 jumps to a4[4] -> adds a[16..19] + b[16..19].
	• Thread 1 jumps to a4[5] -> adds a[20..23] + b[20..23].
	• Thread 2 jumps to a4[6] -> adds a[24..27] + b[24..27].
	• Thread 3 jumps to a4[7] -> adds a[28..31] + b[28..31].
3. Iteration 3 (i = tid + 8):
	• Thread 0 jumps to a4[8] -> adds a[32..35] + b[32..35].
	• Thread 1 jumps to a4[9] -> adds a[36..39] + b[36..39].
	• Threads 2 & 3 see i >= 10 (10 < 10 and 11 < 10 are false), so they exit the loop.

4. Handling Leftover Elements (The Tail)

cpp
int rem_idx = n4 * 4 + tid;
if (rem_idx < n) {
    out[rem_idx] = a[rem_idx] + b[rem_idx];
}
Use code with caution.
If n is not divisible by 4, up to 3 leftover elements remain at the end of the array (n4 * 4 marks the exact index where the float4 chunks stopped).
Continuing our n = 42 example (n4 * 4 = 40):
• Thread 0 (tid = 0): rem_idx = 40 + 0 = 40. Since 40 < 42, it computes out[40] = a[40] + b[40].
• Thread 1 (tid = 1): rem_idx = 40 + 1 = 41. Since 41 < 42, it computes out[41] = a[41] + b[41].
• Threads 2+ (tid >= 2): rem_idx >= 42, so the if condition is false and they do nothing.
Because there are never more than 3 leftover elements, only Threads 0, 1, and 2 ever participate in this cleanup step—no loop is needed.

Important Hardware Caveat: Alignment

For reinterpret_cast<const float4*>(a) to work safely without crashing (throwing a misaligned address hardware exception), the base addresses of a, b, and out must be multiples of 16 bytes.
• Pointers returned directly by cudaMalloc are always 256-byte aligned, so they are safe.
• However, if you pass an offset pointer into the kernel—such as vectorAddOptimized(d_a + 1, d_b + 1, d_out + 1, n)—the address is shifted by 4 bytes (no longer 16-byte aligned), and the float4 load will fail at runtime.
Would you like to explore:
How to handle unaligned pointers safely (e.g., peeling off the first 1–3 unaligned elements before starting the float4 loop)How to choose the optimal gridDim and blockDim to maximize SM occupancy for a grid-stride loop
*/
__global__ void vector_add(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    if(tid < N){
        C[tid] = A[tid] + B[tid];
    }

    int n4 = N / 4;

    const float4* a4 = reinterpret_cast<const float4*>(A);
    const float4* b4 = reinterpret_cast<const float4*>(B);
    float4* out4 = reinterpret_cast<float4*>(C);

    for(int i = tid; i < n4; i += stride){
        float4 va = a4[i];
        float4 vb = b4[i];
        out4[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }

    int rem_idx = n4 * 4 + tid;
    if(rem_idx < N){
        C[rem_idx] = A[rem_idx] + B[rem_idx];
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    vector_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
