#include <cuda_runtime.h>


// Method 1: Simple 1D thread mapping
/*
Since you **cannot modify the existing `solve()` launcher**, you need to design your kernel around its existing 1D thread mapping.

I verified that the [LeetGPU Matrix Addition](https://leetgpu.com/challenges/matrix-addition) starter code uses:

```cpp
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N * N + threadsPerBlock - 1) / threadsPerBlock;

    matrix_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
```

## Hint 1 — Understand the existing launch configuration

The launcher already assigns enough threads to cover every matrix element.

\[
\text{Total elements}=N^2
\]

\[
\text{Blocks}=\left\lceil\frac{N^2}{256}\right\rceil
\]

| N | Matrix elements | Blocks | Threads launched |
|---:|---:|---:|---:|
| 4 | 16 | 1 | 256 |
| 16 | 256 | 1 | 256 |
| 32 | 1,024 | 4 | 1,024 |
| 64 | 4,096 | 16 | 4,096 |
| 4096 | 16,777,216 | 65,536 | 16,777,216 |

Since this is a 1D launch:

```cpp
blockDim.x = 256;
blockDim.y = 1;

threadIdx.y = 0;
blockIdx.y = 0;
```

Therefore, your previous 2D matrix multiplication indexing would need to be adapted.

## Hint 2 — Think of matrix addition as vector addition

Consider two `4 × 4` matrices.

\[
A=
\begin{bmatrix}
a_0&a_1&a_2&a_3\\
a_4&a_5&a_6&a_7\\
a_8&a_9&a_{10}&a_{11}\\
a_{12}&a_{13}&a_{14}&a_{15}
\end{bmatrix}
\]

\[
B=
\begin{bmatrix}
b_0&b_1&b_2&b_3\\
b_4&b_5&b_6&b_7\\
b_8&b_9&b_{10}&b_{11}\\
b_{12}&b_{13}&b_{14}&b_{15}
\end{bmatrix}
\]

Both matrices are stored as contiguous arrays in global memory.

Can you perform the entire operation without calculating row and column coordinates?

## Hint 3 — Thread mapping

Use the same indexing approach as your color inversion kernel.

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

For `N = 4`, the mapping is:

| | Col 0 | Col 1 | Col 2 | Col 3 |
|---|---|---|---|---|
| **Row 0** | T0 | T1 | T2 | T3 |
| **Row 1** | T4 | T5 | T6 | T7 |
| **Row 2** | T8 | T9 | T10 | T11 |
| **Row 3** | T12 | T13 | T14 | T15 |

Each thread processes one element.

| Thread | Read A | Read B | Write C |
|---|---|---|---|
| T0 | A[0] | B[0] | C[0] |
| T1 | A[1] | B[1] | C[1] |
| T2 | A[2] | B[2] | C[2] |
| T3 | A[3] | B[3] | C[3] |
| ... | ... | ... | ... |
| T15 | A[15] | B[15] | C[15] |
| T16–T255 | — | — | Return |

## Hint 4 — Boundary condition

Consider `N = 20`.

- Total elements = 400.
- Blocks launched = 2.
- Total threads = 512.
- Excess threads = 112.

Your boundary condition must prevent these 112 threads from accessing invalid memory.

```cpp
if (idx >= ____________) {
    return;
}
```

Should you compare `idx` against `N` or `N * N`?

## Hint 5 — Complete the kernel

You only need to modify this function:

```cpp
__global__ void matrix_add(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    int idx = ____________________;

    if (idx >= ____________) {
        return;
    }

    C[____] = A[____] + B[____];
}
```

You don't need:

- Shared memory
- `__syncthreads()`
- A reduction
- A loop
- Explicit row and column calculations

## Hint 6 — Analyze memory coalescing

Consider Warp 0 of Block 0.

| Operation | T0 | T1 | T2 | T3 | ... | T31 |
|---|---:|---:|---:|---:|---:|---:|
| Read A | 0 | 1 | 2 | 3 | ... | 31 |
| Read B | 0 | 1 | 2 | 3 | ... | 31 |
| Write C | 0 | 1 | 2 | 3 | ... | 31 |

All three operations access consecutive floats, providing coalesced memory access.

Each thread performs:

- Two 4-byte reads.
- One floating-point addition.
- One 4-byte write.

The arithmetic intensity is:

\[
\frac{1}{12}\approx0.0833\text{ FLOPs/byte}
\]

This makes matrix addition primarily memory-bandwidth-bound.

## Bonus hint — Can you still use `float4`?

Yes, even with the fixed launcher.

Recall your `uchar4` color inversion implementation.

```cpp
const float4* A4 = reinterpret_cast<const float4*>(A);
const float4* B4 = reinterpret_cast<const float4*>(B);
float4* C4 = reinterpret_cast<float4*>(C);
```

Assuming suitably aligned pointers, you could assign four elements per thread.

| Thread | Scalar mapping | Vectorized mapping |
|---|---|---|
| T0 | 0 | 0–3 |
| T1 | 1 | 4–7 |
| T2 | 2 | 8–11 |
| T3 | 3 | 12–15 |

However, the launcher still creates approximately \(N^2\) threads, so approximately 75% of threads would have no vector work.

You would also need to handle leftover elements when \(N^2\) is not divisible by four.

**My recommendation:** Start with the scalar 1D implementation. It naturally matches the fixed launcher, uses all available threads for full blocks, and already provides coalesced memory access.
*/
__global__ void matrix_add(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N * N){
        return;
    }

    C[idx] = A[idx] + B[idx];
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N * N + threadsPerBlock - 1) / threadsPerBlock;

    matrix_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
