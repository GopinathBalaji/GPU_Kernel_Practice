#include <cuda_runtime.h>

// Method 1: Each thread writes two adjacent values
/*
For [Interleave Arrays](https://leetgpu.com/challenges/interleave-arrays), you can reuse the thread indexing from Value Clipping. The new part is that each input index produces **two adjacent output elements**: one from `A` and one from `B`.

The supplied launcher starts with 256 threads per block and enough threads to cover `N` input pairs. You can modify the launch configuration while keeping the `solve()` signature unchanged. The challenge measures performance at `N = 25,000,000`, so memory access is worth examining after you have a correct baseline. [LeetGPU](https://leetgpu.com/challenges/interleave-arrays?utm_source=chatgpt.com)

## Hint 1 — Understand the operation

Given two arrays of length \(N\):

```text
A = [a0, a1, a2]
B = [b0, b1, b2]
```

the output alternates between them:

```text
output = [a0, b0, a1, b1, a2, b2]
```

For each input index `i`, find the two corresponding output positions:

| Input index | Value from A | Value from B | Output positions |
| --- | --- | --- | --- |
| 0 | `A[0]` | `B[0]` | 0 and 1 |
| 1 | `A[1]` | `B[1]` | 2 and 3 |
| 2 | `A[2]` | `B[2]` | 4 and 5 |

Complete the general relationship:

```cpp
output[____] = A[i];
output[____] = B[i];
```

How many floats must the output array hold?

## Hint 2 — Assign one input pair to each thread

Start with one thread per index `i`. Each active thread reads `A[i]` and `B[i]`, then writes the corresponding pair.

| Thread | Reads | Writes |
| --- | --- | --- |
| T0 | `A[0]`, `B[0]` | `output[0]`, `output[1]` |
| T1 | `A[1]`, `B[1]` | `output[2]`, `output[3]` |
| T2 | `A[2]`, `B[2]` | `output[4]`, `output[5]` |

Use the familiar global thread index:

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
```

Even though the output contains `2 * N` elements, the number of **input pairs** is `N`. Which bound should you use before reading `A[i]` and `B[i]`?

## Hint 3 — Complete the baseline kernel

```cpp
__global__ void interleave_kernel(
    const float* A,
    const float* B,
    float* output,
    int N
) {
    int i = ____________________;

    if (____________________) {
        return;
    }

    float a = ____________________;
    float b = ____________________;

    output[____________________] = a;
    output[____________________] = b;
}
```

Check that every active thread writes a distinct pair. Do any threads need to communicate or synchronize?

## Hint 4 — Examine memory access

For a warp, each input load accesses consecutive elements:

| Access | T0 | T1 | T2 | … | T31 |
| --- | --- | --- | --- | --- | --- |
| Read A | `A[0]` | `A[1]` | `A[2]` | … | `A[31]` |
| Read B | `B[0]` | `B[1]` | `B[2]` | … | `B[31]` |
| Write A value | `output[0]` | `output[2]` | `output[4]` | … | `output[62]` |
| Write B value | `output[1]` | `output[3]` | `output[5]` | … | `output[63]` |

The input loads are consecutive. The two **scalar store instructions**, considered individually, write every other output position. Together they fill a contiguous range, but each instruction has a stride of two floats across the warp.

This gives you an optimization question: can each thread write its two adjacent output values as **one `float2` store**? Benchmark that against the scalar version. A `float2` store requires an appropriately aligned output address; use it only when the pointer alignment is guaranteed or checked.

## Hint 5 — Try multiple input pairs per thread

You can use the striped mapping from Value Clipping. With four pairs per thread:

```cpp
int tileStart = blockIdx.x * blockDim.x * 4;
int first = tileStart + threadIdx.x;

// This thread handles input indices:
// first
// first + blockDim.x
// first + 2 * blockDim.x
// first + 3 * blockDim.x
```

For each valid input index `i`, the thread still reads `A[i]` and `B[i]` and writes the corresponding two output positions.

With a block of **4 threads**, block 0 maps like this:

| Thread | First pair | Second pair | Third pair | Fourth pair |
| --- | ---: | ---: | ---: | ---: |
| T0 | 0 | 4 | 8 | 12 |
| T1 | 1 | 5 | 9 | 13 |
| T2 | 2 | 6 | 10 | 14 |
| T3 | 3 | 7 | 11 | 15 |

For example, when T1 handles input pair 5, which two output indices should it write?

Add a bounds check for **each** input index. Then calculate blocks based on the number of input pairs each block handles:

```cpp
int pairsPerBlock = threadsPerBlock * pairsPerThread;
int blocksPerGrid = (N + pairsPerBlock - 1) / pairsPerBlock;
```

Try 1, 2, and 4 pairs per thread. More work per thread may help, but it can also reduce parallelism, so measure each version.

## Hint 6 — Test indexing and boundaries

| Test | What to check |
| --- | --- |
| `A = [1]`, `B = [9]` | One pair produces `[1, 9]` |
| `A = [1, 2, 3]`, `B = [4, 5, 6]` | Values alternate in the right order |
| `A = [0, 0]`, `B = [1, 1]` | Even positions come from A; odd positions come from B |
| `N = 257`, 256 threads per block | The last input pair is processed |
| `N` not divisible by pairs per block | Bounds checks cover the final tile |

**Challenge question:** If you accidentally launch enough threads for `2 * N` while each thread handles an input pair, what happens to threads with indices from `N` through `2 * N - 1`? What changes if you keep the `i < N` guard?
*/
__global__ void interleave_kernel(const float* A, const float* B, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N){
        return;
    }

    float a = A[idx];
    float b = B[idx];

    output[2 * idx] = a;
    output[2 * idx + 1] = b;
}



// Other methods: Striped mapping, float2 approach
/*
## Hint 4 — Examine memory access

For a warp, each input load accesses consecutive elements:

| Access | T0 | T1 | T2 | … | T31 |
| --- | --- | --- | --- | --- | --- |
| Read A | `A[0]` | `A[1]` | `A[2]` | … | `A[31]` |
| Read B | `B[0]` | `B[1]` | `B[2]` | … | `B[31]` |
| Write A value | `output[0]` | `output[2]` | `output[4]` | … | `output[62]` |
| Write B value | `output[1]` | `output[3]` | `output[5]` | … | `output[63]` |

The input loads are consecutive. The two **scalar store instructions**, considered individually, write every other output position. Together they fill a contiguous range, but each instruction has a stride of two floats across the warp.

This gives you an optimization question: can each thread write its two adjacent output values as **one `float2` store**? Benchmark that against the scalar version. A `float2` store requires an appropriately aligned output address; use it only when the pointer alignment is guaranteed or checked.

## Hint 5 — Try multiple input pairs per thread

You can use the striped mapping from Value Clipping. With four pairs per thread:

```cpp
int tileStart = blockIdx.x * blockDim.x * 4;
int first = tileStart + threadIdx.x;

// This thread handles input indices:
// first
// first + blockDim.x
// first + 2 * blockDim.x
// first + 3 * blockDim.x
```

For each valid input index `i`, the thread still reads `A[i]` and `B[i]` and writes the corresponding two output positions.

With a block of **4 threads**, block 0 maps like this:

| Thread | First pair | Second pair | Third pair | Fourth pair |
| --- | ---: | ---: | ---: | ---: |
| T0 | 0 | 4 | 8 | 12 |
| T1 | 1 | 5 | 9 | 13 |
| T2 | 2 | 6 | 10 | 14 |
| T3 | 3 | 7 | 11 | 15 |

For example, when T1 handles input pair 5, which two output indices should it write?

Add a bounds check for **each** input index. Then calculate blocks based on the number of input pairs each block handles:

```cpp
int pairsPerBlock = threadsPerBlock * pairsPerThread;
int blocksPerGrid = (N + pairsPerBlock - 1) / pairsPerBlock;
```

Try 1, 2, and 4 pairs per thread. More work per thread may help, but it can also reduce parallelism, so measure each version.
*/


// A, B, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    interleave_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, output, N);
    cudaDeviceSynchronize();
}
