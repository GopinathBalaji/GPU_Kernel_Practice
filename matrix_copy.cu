#include <cuda_runtime.h>
#include <stdint.h>

// Method 1: Simple 1D thread mapping
/*
The fixed launcher already gives you a useful starting point. It calculates `total = N * N` and launches a **1D grid** with enough threads to cover the matrix. Your kernel receives `A`, `B`, and `total`, so you can focus on assigning each thread a flattened element.

I’ll give you progressive hints without filling in the complete kernel.

## Hint 1 — Understand the operation

The challenge asks you to copy an \(N \times N\) matrix of 32-bit floats from `A` to `B`. Each element keeps its position.

\[
B_{i,j}=A_{i,j}
\]

For example,

\[
A=
\begin{bmatrix}
1 & 2 & 3\\
4 & 5 & 6\\
7 & 8 & 9
\end{bmatrix}
\qquad
B=
\begin{bmatrix}
1 & 2 & 3\\
4 & 5 & 6\\
7 & 8 & 9
\end{bmatrix}
\]

Ask yourself:

- How many input values does one output value depend on?
- Does a thread need to know what another thread is doing?
- How does this compare with your matrix addition kernel?

## Hint 2 — Use the fixed 1D launch

The provided launcher passes the total number of elements to the kernel.

```cpp
int total = N * N;
```

Think of the matrix as a flat array. For \(N=3\), the mapping looks like this.

| Matrix position | Flattened index | Assigned thread |
|---|---:|---|
| `(0, 0)` | 0 | T0 |
| `(0, 1)` | 1 | T1 |
| `(0, 2)` | 2 | T2 |
| `(1, 0)` | 3 | T3 |
| `(1, 1)` | 4 | T4 |
| `(1, 2)` | 5 | T5 |
| `(2, 0)` | 6 | T6 |
| `(2, 1)` | 7 | T7 |
| `(2, 2)` | 8 | T8 |

Recall the global index from your Leaky ReLU kernel.

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

Do you need to calculate a row and column if each thread can access its element directly by `idx`?

## Hint 3 — Handle extra threads

The launcher uses 256 threads per block. The last block can therefore contain threads whose indices are beyond the matrix.

For \(N=3\), there are only nine elements.

| Thread index | Valid element? |
|---:|---|
| 0–8 | Yes |
| 9–255 | No |

Complete the boundary check.

```cpp
if (idx >= ____) {
    return;
}
```

Try the same check for \(N=1\) and for an \(N\) where `N * N` is exactly divisible by 256.

## Hint 4 — Complete the kernel skeleton

The challenge supplies this kernel signature.

```cpp
__global__ void copy_matrix_kernel(
    const float* A,
    float* B,
    int total
) {
    int idx = ____________________;

    if (____________________) {
        return;
    }

    B[____] = A[____];
}
```

Keep `solve()` unchanged. Before testing, trace the kernel for `idx = 0`, `idx = total - 1`, and `idx = total`.

## Hint 5 — Think about memory access

For the scalar approach, a full warp starts with these accesses.

| Thread | T0 | T1 | T2 | T3 | … | T31 |
|---|---:|---:|---:|---:|---|---:|
| `A` read index | 0 | 1 | 2 | 3 | … | 31 |
| `B` write index | 0 | 1 | 2 | 3 | … | 31 |

Adjacent threads access adjacent elements. This is a good pattern for **coalesced global memory access**.

Each copied `float` involves four logical bytes read and four logical bytes written. For the entire matrix, the logical traffic is

\[
N^2 \times (4+4)=\boxed{8N^2\text{ bytes}}
\]

For sufficiently large matrices, memory throughput is likely to be an important performance limit.

Ask yourself:

- Would shared memory reduce the number of global reads or writes?
- Is there any data to reuse across threads?
- Would `__syncthreads()` help when each thread owns a separate output element?

## Hint 6 — Explore `float4` after the scalar version works

You can experiment with copying four floats per active thread, while keeping the launcher unchanged.

```cpp
const float4* A4 = reinterpret_cast<const float4*>(A);
float4* B4 = reinterpret_cast<float4*>(B);
```

Think about what each thread would own.

| Thread | Scalar version | Vector version |
|---|---|---|
| T0 | Element 0 | Elements 0–3 |
| T1 | Element 1 | Elements 4–7 |
| T2 | Element 2 | Elements 8–11 |

Before using this approach, work through these cases:

- Both pointers must be suitably aligned for `float4`. What fallback can you use if alignment is unknown?
- `total` might not be divisible by four. Which threads will copy the remaining elements?
- For `total < 4`, there are no complete vectors. Can your tail handling still copy everything?
- If a thread returns because it has no vector work, could it still have a scalar tail element to copy?

The fixed launcher creates enough threads for scalar elements, so many threads may have no vector work. Benchmark to see whether fewer vector memory instructions offset that overhead.

## Recommended progression

| Version | Approach | Learning objective |
|---|---|---|
| V1 | One scalar element per thread | Indexing and bounds checks |
| V2 | Scalar copy with careful testing | Small sizes and partial blocks |
| V3 | `float4` with alignment and tail handling | Vectorization and correctness |
| V4 | Benchmark scalar and vector versions | Measure the fixed launcher’s effect |

**Challenge question:** The scalar version already accesses consecutive memory addresses. Why might `float4` still improve performance, and why would you avoid assuming it must be four times faster?
*/
// __global__ void copy_matrix_kernel(const float* A, float* B, int total) {
//     int idx = blockIdx.x * blockDim.x + threadIdx.x;

//     if(idx >= total){
//         return;
//     }

//     B[idx] = A[idx];
// }



// Method 2: Float 4 vectorization
/*
Here’s a `float4` kernel that handles alignment and remaining elements while leaving the existing `solve()` launcher unchanged.

For `total = 11`, threads 0 and 1 copy elements 0–7 as vectors. Threads 0, 1, and 2 also copy tail elements 8–10. The vector and tail ranges do not overlap.

The kernel deliberately avoids returning after the vector check. A thread with no vector to copy may still have a tail element to handle, particularly when `total < 4`.

Benchmark this against your scalar version. The vector version transfers the same logical number of bytes and the fixed launcher still starts enough threads for the scalar version, so a speedup is possible but not guaranteed.
*/
__global__ void copy_matrix_kernel(const float* A, float* B, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Both pointers must be 16-byte aligned for float4 access.
    bool aligned =
        (reinterpret_cast<uintptr_t>(A) % alignof(float4) == 0) &&
        (reinterpret_cast<uintptr_t>(B) % alignof(float4) == 0);

    if (!aligned) {
        // Scalar fallback for unaligned pointers.
        if (idx < total) {
            B[idx] = A[idx];
        }
        return;
    }

    int num_vectors = total / 4;

    if (idx < num_vectors) {
        const float4* A4 = reinterpret_cast<const float4*>(A);
        float4* B4 = reinterpret_cast<float4*>(B);

        B4[idx] = A4[idx];
    }

    // The first few threads copy any remaining scalar elements.
    int tail_idx = num_vectors * 4 + idx;

    if (tail_idx < total) {
        B[tail_idx] = A[tail_idx];
    }
}


// A, B are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, float* B, int N) {
    int total = N * N;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total + threadsPerBlock - 1) / threadsPerBlock;
    copy_matrix_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, total);
    cudaDeviceSynchronize();
}
