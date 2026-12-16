#include <cuda_runtime.h>

// Method 1: Gride-stride loops + parallel tree reduction
/*
For the [LeetGPU Reduction challenge](https://leetgpu.com/challenges/reduction), you'll combine three CUDA concepts:

- **Grid-stride loops** — from your ReLU problem.
- **Shared memory and synchronization** — from matrix transpose.
- **Parallel tree reduction** — a new concept.

I'll give you progressive hints without revealing the complete solution.

## Hint 1 — Understand the problem

You're given an array of `N` floating-point numbers, and you need to compute their sum and store it in `output[0]`. [Agicy's Blog](https://blog.agicy.cn/techniques/leetgpu/challenges/medium/4_reduction.html?utm_source=chatgpt.com)

For example:

```cpp
input  = [1, 2, 3, 4, 5, 6, 7, 8]
output = [36]
```

Mathematically,

\[
\text{output}[0] = \sum_{i=0}^{N-1}\text{input}[i]
\]

The challenge is that multiple threads must contribute to a **single output value**.

## Hint 2 — Understand parallel tree reduction

Suppose you have eight threads and eight elements.

Instead of adding elements sequentially, add pairs of elements in parallel.

| Thread | Initial | Stride = 4 | Stride = 2 | Stride = 1 |
|---|---|---|---|---|
| T0 | 1 | 1+5 = 6 | 6+10 = 16 | 16+20 = **36** |
| T1 | 2 | 2+6 = 8 | 8+12 = 20 | |
| T2 | 3 | 3+7 = 10 | | |
| T3 | 4 | 4+8 = 12 | | |
| T4 | 5 | | | |
| T5 | 6 | | | |
| T6 | 7 | | | |
| T7 | 8 | | | |

Notice the pattern:

- Initially, eight threads have values.
- Four threads perform additions.
- Two threads perform additions.
- One thread performs the final addition.

The number of active threads halves at every iteration.

This takes \(\log_2(N)\) parallel reduction stages for a power-of-two input with enough threads.

## Hint 3 — Use shared memory

Just like your matrix transpose problem, threads need to communicate with each other.

Assume you're launching 256 threads per block.

```cpp
__shared__ float shared[256];
```

You'll need two thread indices:

```cpp
int tid = threadIdx.x;
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

| Variable | Purpose |
|---|---|
| `tid` | Index into shared memory |
| `idx` | Index into global input memory |

## Hint 4 — Calculate a local sum using grid-stride

You already know this technique.

```cpp
int stride = blockDim.x * gridDim.x;

float local_sum = 0.0f;

for (int i = idx; i < N; i += stride) {
    local_sum += ____;
}
```

Suppose you have 16 elements and launch one block of four threads.

| Thread | Elements processed | Local sum |
|---|---|---|
| T0 | 1, 5, 9, 13 | 28 |
| T1 | 2, 6, 10, 14 | 32 |
| T2 | 3, 7, 11, 15 | 36 |
| T3 | 4, 8, 12, 16 | 40 |

Now you only need to reduce four partial sums.

## Hint 5 — Store local sums in shared memory

```cpp
shared[tid] = local_sum;

__syncthreads();
```

Your shared memory now contains:

```cpp
[28, 32, 36, 40]
```

**Important:** Don't return early when `idx >= N`. Those threads should contribute zero and still participate in synchronization.

## Hint 6 — Implement the reduction loop

This is the most important part of the problem.

Starting with:

```cpp
[28, 32, 36, 40]
```

**Iteration 1 — stride = 2**

```cpp
shared[0] += shared[2];  // 28 + 36
shared[1] += shared[3];  // 32 + 40
```

Result:

```cpp
[64, 72, 36, 40]
```

**Iteration 2 — stride = 1**

```cpp
shared[0] += shared[1];  // 64 + 72
```

Result:

```cpp
[136, 72, 36, 40]
```

The final block sum is now stored in `shared[0]`.

Try completing this loop:

```cpp
for (int s = blockDim.x / 2; s > 0; s /= 2) {

    if (tid < ____) {
        shared[tid] += shared[____];
    }

    __syncthreads();
}
```

Keep `__syncthreads()` outside the `if` condition so every thread participates.

## Hint 7 — Combine results from multiple blocks

Here's where things become interesting.

Suppose you launch four blocks.

| Block | Partial sum |
|---|---|
| Block 0 | 100 |
| Block 1 | 200 |
| Block 2 | 300 |
| Block 3 | 400 |

Each block has its own independent shared memory.

How do you combine these into a single result of `1000`?

You might think of doing this:

```cpp
if (tid == 0) {
    output[0] += shared[0];
}
```

But this introduces a **race condition** because multiple blocks can update `output[0]` simultaneously.

Look into CUDA's `atomicAdd()` function.

```cpp
if (tid == 0) {
    atomicAdd(____, ____);
}
```

This way, you perform only one atomic addition per block. [NVIDIA Technical Blog](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/?utm_source=chatgpt.com)

Remember to initialize the output to zero inside `solve()` before launching the kernel:

```cpp
cudaMemset(output, 0, sizeof(float));
```

## Hint 8 — Complete this kernel skeleton

```cpp
__global__ void reduction_kernel(const float* input,
                                 float* output, int N) {

    __shared__ float shared[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // Step 1: Thread-level reduction
    float local_sum = 0.0f;

    for (int i = idx; i < N; i += stride) {
        local_sum += ____;
    }

    // Step 2: Store partial sums
    shared[____] = ____;

    __syncthreads();

    // Step 3: Block-level reduction
    for (int s = blockDim.x / 2; s > 0; s /= 2) {

        if (tid < ____) {
            shared[tid] += shared[____];
        }

        __syncthreads();
    }

    // Step 4: Grid-level reduction
    if (____) {
        atomicAdd(____, ____);
    }
}
```

Start with 256 threads per block and, for experimentation, 128 blocks.

## Hint 9 — Understand the three levels of reduction

| Level | Technique | Memory |
|---|---|---|
| Thread | Grid-stride accumulation | Registers |
| Block | Parallel tree reduction | Shared memory |
| Grid | Atomic addition | Global memory |

Once you get this working, you can explore faster implementations using **warp shuffle instructions (`__shfl_down_sync`)** and two-pass reduction. Two-pass reduction can also improve numerical reproducibility because floating-point atomic additions can occur in different orders.

**My recommendation:** Focus on understanding Hint 6 first. The halving-stride reduction loop is a fundamental CUDA pattern that you'll encounter again in dot products, softmax, layer normalization, and other machine learning kernels.
*/
__global__ void reduction_kernel(const float* input, float* output, int N){
    __shared__ float shared[256];


    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float local_sum = 0.0f;

    for(int i = idx; i < N; i += stride){
        local_sum += input[i];
    }

    shared[tid] = local_sum;

    __syncthreads();

    for(int s = blockDim.x / 2; s > 0; s /= 2){
        if(tid < s){
            shared[tid] += shared[tid + s];
        }

        __syncthreads();
    }

    
    if(tid == 0){
        atomicAdd(output, shared[0]);
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    cudaMemset(output, 0, sizeof(float));

    int threadsPerBlock = 256;
    int blocksPerGrid = min(128, (N + threadsPerBlock - 1) / threadsPerBlock);

    reduction_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);

    cudaDeviceSynchronize();
}



// Other Methods
/*
Let's optimize your existing reduction kernel using both methods. They address two different bottlenecks in your current implementation.

| Method | What it optimizes |
|---|---|
| Warp shuffle reduction | Shared memory access and synchronization overhead |
| Two-pass reduction | Atomic contention and floating-point reproducibility |
| Combining both | Both of the above |

# Method 1 — Warp Shuffle Reduction

## 1. Understand what a warp is

A warp consists of 32 threads.

Since you're launching 256 threads per block, each block contains eight warps.

| Warp ID | Thread IDs | Lane IDs |
|---|---|---|
| 0 | 0–31 | 0–31 |
| 1 | 32–63 | 0–31 |
| 2 | 64–95 | 0–31 |
| 3 | 96–127 | 0–31 |
| 4 | 128–159 | 0–31 |
| 5 | 160–191 | 0–31 |
| 6 | 192–223 | 0–31 |
| 7 | 224–255 | 0–31 |

You can calculate these using:

```cpp
int lane = threadIdx.x % 32;
int warp_id = threadIdx.x / 32;
```

## 2. Understand `__shfl_down_sync()`

This CUDA intrinsic allows threads within a warp to exchange register values directly, avoiding shared memory for that exchange. [NVIDIA Technical Blog](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/?utm_source=chatgpt.com)

```cpp
__shfl_down_sync(mask, value, offset);
```

| Parameter | Meaning |
|---|---|
| `mask` | Which lanes participate |
| `value` | The calling thread's value |
| `offset` | How many lanes ahead to retrieve a value from |

For example:

```cpp
value += __shfl_down_sync(0xffffffff, value, 16);
```

This performs the following operations for the first 16 lanes:

```cpp
T0  += T16;
T1  += T17;
T2  += T18;
...
T15 += T31;
```

The mask `0xffffffff` indicates that all 32 lanes participate.

## 3. Implement warp-level reduction

```cpp
__device__ __forceinline__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    return val;
}
```

This follows the same halving pattern as your shared memory reduction.

| Iteration | Offset | Useful partial sums remaining |
|---|---:|---:|
| Initial | — | 32 |
| 1 | 16 | 16 |
| 2 | 8 | 8 |
| 3 | 4 | 4 |
| 4 | 2 | 2 |
| 5 | 1 | 1 |

After this function finishes, **lane 0 contains the entire warp's sum.**

## 4. Combine all eight warps

Previously, you allocated:

```cpp
__shared__ float shared[256];
```

Now you only need to store one partial sum per warp:

```cpp
__shared__ float warp_sums[8];
```

The reduction happens in three stages:

1. Each warp reduces its 32 thread-local sums.
2. Lane 0 of each warp writes its result into shared memory.
3. The first warp reduces those eight values, with its remaining 24 lanes contributing zero.

## 5. Complete implementation

```cpp
#include <cuda_runtime.h>

__device__ __forceinline__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void reduction_kernel(const float* input,
                                 float* output, int N) {

    __shared__ float warp_sums[8];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    int lane = tid % 32;
    int warp_id = tid / 32;

    // Step 1: Thread-level reduction
    float local_sum = 0.0f;

    for (int i = idx; i < N; i += stride) {
        local_sum += input[i];
    }

    // Step 2: Warp-level reduction
    local_sum = warpReduceSum(local_sum);

    // Step 3: Store one sum per warp
    if (lane == 0) {
        warp_sums[warp_id] = local_sum;
    }

    __syncthreads();

    // Step 4: First warp reduces all warp sums
    if (warp_id == 0) {

        float block_sum = (lane < 8)
                        ? warp_sums[lane]
                        : 0.0f;

        block_sum = warpReduceSum(block_sum);

        // Step 5: Grid-level reduction
        if (lane == 0) {
            atomicAdd(output, block_sum);
        }
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    cudaMemset(output, 0, sizeof(float));

    int threadsPerBlock = 256;
    int blocksPerGrid = min(128, (N + 255) / 256);

    reduction_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        input, output, N
    );

    cudaDeviceSynchronize();
}
```

### What did we improve?

| Property | Your original kernel | Warp shuffle |
|---|---:|---:|
| Shared memory per block | 1,024 bytes | 32 bytes |
| `__syncthreads()` per block | 9 | 1 |
| Atomic additions per block | 1 | 1 |
| Threads per block | 256 | 256 |

The full-warp mask is safe here because every participating warp executes the shuffle with all 32 lanes, including lanes contributing zero.

# Method 2 — Two-Pass Reduction

Your current implementation has one remaining potential bottleneck:

```cpp
atomicAdd(output, block_sum);
```

If you launch 128 blocks, 128 threads compete to update the same memory location.

We can eliminate atomic operations by launching the reduction kernel twice.

## 1. Understand the approach

Suppose you have 1,048,576 elements and 128 blocks.

### First pass

Each block computes its own partial sum and writes it to a unique location.

```cpp
partial_sums[blockIdx.x] = block_sum;
```

### Second pass

Launch a single block to reduce all 128 partial sums into one final result.

```mermaid
flowchart TD
    A["Input array — 1,048,576 elements"]
    A --> B["Block 0"]
    A --> C["Block 1"]
    A --> D["Blocks 2–126"]
    A --> E["Block 127"]
    B --> F["128 partial sums"]
    C --> F
    D --> F
    E --> F
    F --> G["Second kernel — 1 block"]
    G --> H["output[0]"]
```

Each block writes to a separate address during the first pass, eliminating atomic contention. [NVIDIA Technical Blog](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/?utm_source=chatgpt.com)

## 2. Modify your original kernel

You only need to change the final operation in your original shared memory kernel.

**Previously:**

```cpp
if (tid == 0) {
    atomicAdd(output, shared[0]);
}
```

**Now:**

```cpp
if (tid == 0) {
    output[blockIdx.x] = shared[0];
}
```

## 3. Modify your `solve()` function

```cpp
extern "C" void solve(const float* input, float* output, int N) {

    int threadsPerBlock = 256;
    int blocksPerGrid = min(128, (N + 255) / 256);

    float* partial_sums;

    cudaMalloc(&partial_sums,
               blocksPerGrid * sizeof(float));

    // Pass 1: N elements -> blocksPerGrid partial sums
    reduction_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        input, partial_sums, N
    );

    // Pass 2: Partial sums -> one final sum
    reduction_kernel<<<1, threadsPerBlock>>>(
        partial_sums, output, blocksPerGrid
    );

    cudaDeviceSynchronize();

    cudaFree(partial_sums);
}
```

Notice three things:

- We reuse the same kernel for both passes.
- We don't need `cudaMemset()` because each result is assigned directly.
- We don't need synchronization between launches because both kernels execute in the same CUDA stream.

# Method 3 — Combine Warp Shuffle and Two-Pass Reduction

This is the implementation I'd recommend benchmarking next.

```cpp
#include <cuda_runtime.h>

__device__ __forceinline__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    return val;
}

__global__ void reduction_kernel(const float* input,
                                 float* output, int N) {

    __shared__ float warp_sums[8];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    int lane = tid % 32;
    int warp_id = tid / 32;

    // Thread-level reduction
    float local_sum = 0.0f;

    for (int i = idx; i < N; i += stride) {
        local_sum += input[i];
    }

    // Warp-level reduction
    local_sum = warpReduceSum(local_sum);

    if (lane == 0) {
        warp_sums[warp_id] = local_sum;
    }

    __syncthreads();

    // Block-level reduction
    if (warp_id == 0) {

        float block_sum = (lane < 8)
                        ? warp_sums[lane]
                        : 0.0f;

        block_sum = warpReduceSum(block_sum);

        if (lane == 0) {
            output[blockIdx.x] = block_sum;
        }
    }
}

extern "C" void solve(const float* input, float* output, int N) {

    int threadsPerBlock = 256;
    int blocksPerGrid = min(128, (N + 255) / 256);

    float* partial_sums;

    cudaMalloc(&partial_sums,
               blocksPerGrid * sizeof(float));

    reduction_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        input, partial_sums, N
    );

    reduction_kernel<<<1, threadsPerBlock>>>(
        partial_sums, output, blocksPerGrid
    );

    cudaDeviceSynchronize();

    cudaFree(partial_sums);
}
```

# Performance comparison

| Property | Original | Warp shuffle | Two-pass | Combined |
|---|---:|---:|---:|---:|
| Shared memory per block | 1024 B | 32 B | 1024 B | 32 B |
| Block barriers per block | 9 | 1 | 9 | 1 |
| Atomic operations | Yes | Yes | No | No |
| Reduction kernel launches | 1 | 1 | 2 | 2 |
| Temporary global buffer | No | No | Yes | Yes |
| Fixed addition order | No | No | Yes | Yes |

**Important for LeetGPU:** The combined approach isn't guaranteed to be the fastest. `cudaMalloc()`, `cudaFree()`, and the additional kernel launch introduce overhead. The warp shuffle with atomic addition may outperform it.

I checked the indexing and reduction logic through simulation on 12 input sizes, but haven't compiled or benchmarked these kernels on a CUDA GPU. Floating-point rounding can also affect accuracy, particularly for large inputs.

## What I recommend learning next

Once you're comfortable with these implementations, explore the following optimizations in order:

1. **Warp shuffle** — register-level communication.
2. **Two-pass reduction** — eliminating atomic contention.
3. **`float4` vectorization** — reducing memory instruction count.
4. **Multiple accumulators** — increasing instruction-level parallelism.
5. **Loop unrolling** — reducing loop overhead.

Recommended reading:

- [NVIDIA — Faster Parallel Reductions](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/)
- [NVIDIA — Using CUDA Warp-Level Primitives](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)
*/
