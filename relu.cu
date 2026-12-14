#include <cuda_runtime.h>

// Method 1: Grid stride
/*
For the [LeetGPU ReLU challenge](https://leetgpu.com/challenges/relu), I'll give you progressive hints so you can implement it yourself in CUDA.

### Hint 1 — Understand the operation

ReLU is an element-wise operation.

\[
\text{ReLU}(x)=\max(0,x)
\]

Every output element depends only on its corresponding input element. You don't need shared memory, atomic operations, or thread synchronization.

### Hint 2 — Calculate your global thread index

You probably already know this expression:

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

This determines the **first element** each thread will process.

### Hint 3 — Calculate the grid stride

Ask yourself how many threads you have launched across the entire grid.

```cpp
int stride = blockDim.x * gridDim.x;
```

This determines how far each thread jumps to process its next element. [NVIDIA Technical Blog](https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops?utm_source=chatgpt.com)

### Hint 4 — Visualize the execution

Suppose you have:

- `N = 20`
- `blockDim.x = 4`
- `gridDim.x = 2`
- `stride = 8`

| Global thread ID | Iteration 1 | Iteration 2 | Iteration 3 |
|---|---|---|---|
| 0 | 0 | 8 | 16 |
| 1 | 1 | 9 | 17 |
| 2 | 2 | 10 | 18 |
| 3 | 3 | 11 | 19 |
| 4 | 4 | 12 | — |
| 5 | 5 | 13 | — |
| 6 | 6 | 14 | — |
| 7 | 7 | 15 | — |

Notice how every element is processed exactly once, and neighboring threads access consecutive memory locations.

### Hint 5 — Complete this kernel skeleton

Try filling in the blanks yourself.

```cpp
__global__ void relu_kernel(const float* input,
                            float* output, int N) {
    int idx = ______;
    int stride = ______;

    for (int i = ______; i < ______; i += ______) {
        output[i] = ______;
    }
}
```

For the ReLU operation, consider using CUDA's `fmaxf()` function.

### Hint 6 — Kernel launch configuration

Start with:

```cpp
int threadsPerBlock = 256;
int blocksPerGrid = 128;
```

This launches 32,768 threads. The grid-stride loop allows these threads to process millions of elements by reusing each thread.

You can experiment with the block count later for performance.

### 🧠 Think about this

If you calculate your grid size using the conventional formula:

```cpp
int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
```

**How many times will each active thread execute your grid-stride loop?**

Understanding the answer will help you appreciate why grid-stride loops are useful.
*/
__global__ void relu_kernel(const float* input, float* output, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for(int i = tid; i < N; i += stride){
        output[i] = fmaxf(input[i], 0);
    }
}


// Method 2: Grid-stride loop + float4 vectorized memory access
/*
Yes! Your grid-stride implementation is already efficient, but there are a few optimizations worth exploring.

The most promising one is **vectorized memory access using `float4` combined with your grid-stride loop.**

## 1. Understand the bottleneck

Your kernel performs three operations per element.

| Operation | Cost |
|---|---|
| Read `input[i]` | 4 bytes |
| Compute `fmaxf()` | 1 max operation |
| Write `output[i]` | 4 bytes |

ReLU is typically **memory-bandwidth bound** for large inputs. The GPU spends much of its time moving data.

Your current implementation already achieves coalesced memory access. The next opportunity is reducing the number of instructions required to move that data.

## 2. Vectorized memory access using `float4`

Currently, each thread processes one float per iteration.

With `float4`, each thread processes four consecutive floats per iteration.

| Thread | Your implementation | `float4` implementation |
|---|---|---|
| 0 | `[0]` | `[0, 1, 2, 3]` |
| 1 | `[1]` | `[4, 5, 6, 7]` |
| 2 | `[2]` | `[8, 9, 10, 11]` |
| 3 | `[3]` | `[12, 13, 14, 15]` |

This allows the compiler to generate 128-bit memory load and store instructions, reducing instruction overhead. [NVIDIA Technical Blog](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/?utm_source=chatgpt.com)

This assumes both pointers are 16-byte aligned, as required for `float4` access.

### Why do we need the remaining-elements check?

Suppose `N = 11`.

- `N4 = 11 / 4 = 2`
- First `float4` processes indices `0–3`.
- Second `float4` processes indices `4–7`.
- Indices `8–10` still need processing.

This is commonly called **tail handling**.

Also, notice that `stride` remains unchanged because we're now indexing an array of `float4` objects.

## 3. Other optimizations worth exploring

| Optimization | Potential benefit |
|---|---|
| `float4` vectorization | Fewer memory instructions |
| Loop unrolling | Reduced loop overhead and increased instruction-level parallelism |
| `__restrict__` pointers | Allows additional compiler optimizations when buffers don't overlap |
| Block size tuning | Better GPU utilization |
| Grid size tuning | Better latency hiding and thread reuse |
| Shared memory | Little benefit here because there is no data reuse |

I'd also experiment with different launch configurations using 128, 256, and 512 threads per block.

## 4. How to measure performance

For this problem, effective memory bandwidth is an especially useful metric. [docs.nvidia.com](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html?utm_source=chatgpt.com)

\[
\text{Bandwidth (GB/s)}=\frac{8N}{\text{Time (seconds)}\times10^9}
\]

For example, if `N = 25,000,000`:

| Execution time | Effective bandwidth |
|---|---|
| 1 ms | 200 GB/s |
| 0.5 ms | 400 GB/s |
| 0.25 ms | 800 GB/s |
| 0.1 ms | 2,000 GB/s |

**Important:** `float4` does not guarantee a 4× speedup. You're still transferring the same number of bytes, and your original kernel may already be close to saturating memory bandwidth. I haven't benchmarked these implementations on LeetGPU's hardware.

## 5. Recommended learning progression

I'd benchmark these implementations in order:

1. One element per thread.
2. Scalar grid-stride loop — your current implementation.
3. `float2` grid-stride loop.
4. `float4` grid-stride loop.
5. `float4` grid-stride loop with manual loop unrolling.

This will help you understand where each optimization actually contributes to performance.

**Recommended reading:** [NVIDIA — Increase Performance with Vectorized Memory Access](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/). It's particularly relevant to this problem.
*/
// __global__ void relu_kernel(const float* input, float* output, int N) {
//     int tid = blockIdx.x * blockDim.x + threadIdx.x;
//     int stride = blockDim.x * gridDim.x;

//     const float4* in4 = reinterpret_cast<const float4*>(input);
//     float4* out4 = reinterpret_cast<float4*>(output);

//     int N4 = N / 4;

//     for (int i = tid; i < N4; i += stride) {
//         float4 val = in4[i];

//         val.x = fmaxf(val.x, 0.0f);
//         val.y = fmaxf(val.y, 0.0f);
//         val.z = fmaxf(val.z, 0.0f);
//         val.w = fmaxf(val.w, 0.0f);

//         out4[i] = val;
//     }

//     // Handle remaining elements
//     int i = N4 * 4 + tid;

//     if (i < N) {
//         output[i] = fmaxf(input[i], 0.0f);
//     }
// }

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    relu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    cudaDeviceSynchronize();
}
