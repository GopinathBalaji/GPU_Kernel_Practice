#include <cuda_runtime.h>

// Method 1: Using Redundant Reductions (NOT A GOOD KERNEL)
/*
With your fixed `solve()` function, we have to approach this differently.

```cpp
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    softmax_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        input, output, N
    );

    cudaDeviceSynchronize();
}
```

You have three constraints:

- Multiple blocks are launched.
- Only one kernel launch is available.
- You cannot allocate intermediate buffers inside `solve()`.

The main challenge is that **`__syncthreads()` only synchronizes threads within the same block.** [docs.nvidia.com](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html?utm_source=chatgpt.com)

# Approach 1 — Multi-block softmax with redundant reductions

This is the simplest approach that works with your existing `solve()` function.

The idea is that every block independently calculates the global maximum and global exponential sum, but writes only its assigned output elements.

## Hint 1 — Understand the thread mapping

Suppose:

```cpp
N = 1024;
threadsPerBlock = 256;
blocksPerGrid = 4;
```

Your blocks should perform the following operations:

| Block | Maximum reduction | Sum reduction | Output indices |
|---|---|---|---|
| Block 0 | 0–1023 | 0–1023 | 0–255 |
| Block 1 | 0–1023 | 0–1023 | 256–511 |
| Block 2 | 0–1023 | 0–1023 | 512–767 |
| Block 3 | 0–1023 | 0–1023 | 768–1023 |

Notice that every block calculates the same maximum and denominator independently.

This eliminates the need for inter-block synchronization.

## Hint 2 — Calculate two different thread indices

```cpp
int tid = threadIdx.x;
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

| Variable | Purpose |
|---|---|
| `tid` | Local thread index for reductions |
| `idx` | Global thread index for writing output |

This distinction is particularly important for this approach.

## Hint 3 — Find the maximum

Since every block needs to examine the entire input, start your loop with `tid`.

```cpp
float local_max = -INFINITY;

for (int i = tid; i < N; i += blockDim.x) {
    local_max = fmaxf(____, ____);
}
```

Think about why using `idx` and `blockDim.x * gridDim.x` here would produce an incorrect result.

## Hint 4 — Perform shared memory maximum reduction

```cpp
shared[tid] = local_max;

__syncthreads();

for (int s = blockDim.x / 2; s > 0; s /= 2) {

    if (tid < s) {
        shared[tid] = fmaxf(____, ____);
    }

    __syncthreads();
}

float max_val = shared[0];

__syncthreads();
```

Every block now independently knows the global maximum.

## Hint 5 — Calculate the exponential sum

Again, every block processes the entire input.

```cpp
float local_sum = 0.0f;

for (int i = tid; i < N; i += blockDim.x) {
    local_sum += expf(____);
}
```

Follow this with your familiar shared memory sum reduction.

## Hint 6 — Write the output

This is where you use `idx`.

```cpp
if (idx < N) {
    output[idx] = expf(____) / ____;
}
```

Each thread writes one unique output element.

# Complete kernel skeleton

Try filling in the blanks yourself.

```cpp
__global__ void softmax_kernel(const float* input,
                               float* output, int N) {

    __shared__ float shared[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Step 1: Thread-local maximum
    float local_max = -INFINITY;

    for (int i = tid; i < N; i += blockDim.x) {
        local_max = fmaxf(____, ____);
    }

    shared[tid] = local_max;
    __syncthreads();

    // Step 2: Maximum reduction
    for (int s = blockDim.x / 2; s > 0; s /= 2) {

        if (tid < s) {
            shared[tid] = fmaxf(____, ____);
        }

        __syncthreads();
    }

    float max_val = shared[0];

    __syncthreads();

    // Step 3: Thread-local exponential sum
    float local_sum = 0.0f;

    for (int i = tid; i < N; i += blockDim.x) {
        local_sum += ____;
    }

    shared[tid] = local_sum;
    __syncthreads();

    // Step 4: Sum reduction
    for (int s = blockDim.x / 2; s > 0; s /= 2) {

        if (tid < s) {
            shared[tid] += ____;
        }

        __syncthreads();
    }

    float sum = shared[0];

    // Step 5: Normalize
    if (idx < N) {
        output[idx] = ____;
    }
}
```

# Approach 2 — Limit active blocks inside the kernel

The previous approach has a significant performance problem.

Suppose `N = 500,000`.

\[
\text{blocksPerGrid}=\left\lceil\frac{500000}{256}\right\rceil=1954
\]

Every block independently scans 500,000 elements twice.

That's approximately **1.95 billion input element reads** just for the reductions.

We can reduce this redundant work while keeping `solve()` unchanged.

## Hint 1 — Restrict participating blocks

At the beginning of your kernel:

```cpp
int active_blocks = min(16, (int)gridDim.x);

if (blockIdx.x >= active_blocks) {
    return;
}
```

This is safe because the entire block returns together, before any synchronization.

## Hint 2 — Keep your reductions unchanged

```cpp
for (int i = tid; i < N; i += blockDim.x)
```

Each participating block still calculates the global maximum and denominator independently.

## Hint 3 — Use a grid-stride loop for normalization

Since only 16 blocks participate, each thread must now process multiple output elements.

```cpp
int stride = blockDim.x * active_blocks;

for (int i = idx; i < N; i += stride) {
    output[i] = ____;
}
```

**Be careful:** Use `active_blocks` instead of `gridDim.x` when calculating the output stride, otherwise some elements will never be processed.

### Comparison

For `N = 500,000`:

| Active blocks | Input reads during reductions |
|---:|---:|
| 1954 | 1,954,000,000 |
| 128 | 128,000,000 |
| 64 | 64,000,000 |
| 16 | 16,000,000 |
| 8 | 8,000,000 |
| 1 | 1,000,000 |

You can benchmark different active block counts to balance redundant computation against GPU utilization.

# Approach 3 — Last-block reduction with online softmax

**Difficulty: Advanced**

This is another way to eliminate redundant reductions while respecting your fixed kernel launch.

The idea is to let every block calculate its own local maximum and exponential sum, then allow the last block to finish the global calculation.

```mermaid
flowchart TD
    A["Input array"] --> B["Block 0"]
    A --> C["Block 1"]
    A --> D["Block 2"]
    A --> E["Block 3"]
    B --> F["Partial maximum and sum pairs"]
    C --> F
    D --> F
    E --> F
    F --> G["Last block to finish"]
    G --> H["Combine partial results"]
    H --> I["Normalize entire output"]
```

### Hints

1. Calculate a maximum and exponential sum for each block's portion of the input.
2. Store those partial results in global memory. You can temporarily reuse `output` for the pairs when it has sufficient space, handling `N = 1` separately and assuming distinct input and output buffers.
3. Use a device-global atomic counter to identify the last block to finish.
4. Ensure partial results are visible before incrementing the counter using CUDA's documented memory-fencing and visibility pattern. [docs.nvidia.com](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html?utm_source=chatgpt.com)
5. Have the last block combine all partial results using the online softmax formula.
6. Let that block normalize the entire array using a block-stride loop.

Remember the pair combination formula:

\[
m=\max(m_a,m_b)
\]

\[
d=d_a e^{m_a-m}+d_b e^{m_b-m}
\]

This approach requires careful counter initialization, resetting and memory ordering. Avoid implementing a spin-wait barrier between all blocks because it can deadlock.

---

## My recommendation

Given your current progress with CUDA, I'd implement these in order:

| Priority | Approach | Learning objective |
|---|---|---|
| 1 | Redundant multi-block reduction | Correctness and thread indexing |
| 2 | Limited active blocks | Reducing redundant computation |
| 3 | Limited blocks with warp shuffle | Reducing synchronization overhead |
| 4 | Last-block online reduction | Inter-block communication |

**Start with Approach 1, then modify it into Approach 2.** You only need to change a few lines, and you can benchmark the performance difference yourself. I haven't benchmarked these approaches on LeetGPU, so the optimal active block count and whether they meet its time limit remain to be tested.
*/
__global__ void softmax_kernel(const float* input, float* output, int N) {
    __shared__ float shared[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float local_max = -INFINITY;

    for(int i = tid; i < N; i += blockDim.x){
        local_max = fmaxf(local_max, input[i]);
    }

    shared[tid] = local_max;
    __syncthreads();

    for(int s = blockDim.x / 2; s > 0; s /= 2){
        if(tid < s){
            shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        }

        __syncthreads();
    }

    float max_val = shared[0];

    __syncthreads();

    

    float local_sum = 0.0f;

    for(int i = tid; i < N; i += blockDim.x){
        local_sum += expf(input[i] - max_val);
    }

    shared[tid] = local_sum;

    __syncthreads();


    for(int s = blockDim.x / 2; s > 0; s /= 2){
        if(tid < s){
            shared[tid] += shared[tid + s];
        }

        __syncthreads();
    }
    
    float sum = shared[0];


    if(idx < N){
        output[idx] = expf(input[idx] - max_val) / sum;
    }

}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    softmax_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    cudaDeviceSynchronize();
}
