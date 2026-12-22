#include <cuda_runtime.h>

// Method 1: Only require N / 2 threads
/*
For the [LeetGPU Reverse Array](https://leetgpu.com/challenges/reverse-array) problem, you can apply concepts from your **color inversion and matrix addition kernels**, with an additional challenge involving data dependencies and race conditions.

Since you cannot modify the `solve()` launcher, we'll focus entirely on the kernel implementation.

I'll give you progressive hints without revealing the complete solution.

## Hint 1 — Understand the operation

You are given an array of \(N\) 32-bit floating-point numbers and must reverse it **in-place**. [leetgpu.com](https://leetgpu.com/challenges?utm_source=chatgpt.com)

For example:

\[
[1,2,3,4,5,6,7,8]
\]

\[
\downarrow
\]

\[
[8,7,6,5,4,3,2,1]
\]

Consider the relationship between the original and reversed indices.

| Original index | Reversed index |
|---|---|
| 0 | 7 |
| 1 | 6 |
| 2 | 5 |
| 3 | 4 |
| 4 | 3 |
| 5 | 2 |
| 6 | 1 |
| 7 | 0 |

Ask yourself:

- What is the mathematical relationship between the two indices?
- What is the sum of each pair of indices?
- Can you calculate the reversed index using only `idx` and `N`?
- How many swaps are actually necessary?

## Hint 2 — Choose your thread mapping

Recall the 1D thread indexing from your previous kernels.

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

Since `solve()` is fixed, you cannot change the number of threads launched.

However, you can control which threads perform useful work.

Consider two possible approaches.

### Approach 1 — One thread per element

For \(N=8\):

| Thread | Read index | Write index |
|---|---|---|
| T0 | 0 | 7 |
| T1 | 1 | 6 |
| T2 | 2 | 5 |
| T3 | 3 | 4 |
| T4 | 4 | 3 |
| T5 | 5 | 2 |
| T6 | 6 | 1 |
| T7 | 7 | 0 |

Imagine implementing something like:

```cpp
input[reverse_idx] = input[idx];
```

Consider the following execution order.

| Step | Thread | Operation | Array |
|---|---|---|---|
| 0 | — | Initial state | `[1,2,3,4,5,6,7,8]` |
| 1 | T0 | `input[7] = input[0]` | `[1,2,3,4,5,6,7,1]` |
| 2 | T7 | `input[0] = input[7]` | `[1,2,3,4,5,6,7,1]` |

What happened to the original value `8`?

This introduces a **race condition**.

### Approach 2 — One thread per pair

Instead, consider assigning each thread ownership of two elements.

| Thread | Left index | Right index | Operation |
|---|---|---|---|
| T0 | 0 | 7 | Swap |
| T1 | 1 | 6 | Swap |
| T2 | 2 | 5 | Swap |
| T3 | 3 | 4 | Swap |
| T4 | — | — | Return |
| T5 | — | — | Return |
| T6 | — | — | Return |
| T7 | — | — | Return |

Ask yourself:

- Can two active threads access the same element?
- Does execution order matter anymore?
- What should the boundary condition be?

## Hint 3 — Calculate the mirrored index

Remember that arrays use zero-based indexing.

For an array of length \(N\):

\[
\text{First index}=0
\]

\[
\text{Last index}=N-1
\]

Suppose you move three positions from the beginning. Your corresponding element should be three positions from the end.

Complete the following expression:

```cpp
int reverse_idx = N - ____ - ____;
```

You can verify your formula using this property:

\[
\boxed{\text{idx}+\text{reverse\_idx}=N-1}
\]

Try testing it for \(N=10\).

| `idx` | `reverse_idx` |
|---|---|
| 0 | 9 |
| 1 | 8 |
| 2 | ? |
| 3 | ? |
| 4 | ? |

## Hint 4 — Determine the boundary condition

Since you cannot modify `solve()`, you need to handle unnecessary threads inside the kernel.

Recall your previous boundary checks:

```cpp
if (idx >= N) {
    return;
}
```

Is this sufficient for an in-place reversal?

Consider both even and odd array lengths.

### Even length — \(N=8\)

\[
[\underbrace{1,2,3,4}_{\text{Left half}},
\underbrace{5,6,7,8}_{\text{Right half}}]
\]

Four swaps are necessary.

### Odd length — \(N=9\)

\[
[\underbrace{1,2,3,4}_{\text{Left half}},
\boxed{5},
\underbrace{6,7,8,9}_{\text{Right half}}]
\]

Four swaps are still necessary.

The middle element remains unchanged.

| \(N\) | Required swaps | Active thread indices |
|---|---|---|
| 1 | 0 | None |
| 2 | 1 | 0 |
| 3 | 1 | 0 |
| 4 | 2 | 0–1 |
| 5 | 2 | 0–1 |
| 8 | 4 | 0–3 |
| 9 | 4 | 0–3 |
| 1024 | 512 | 0–511 |
| 1025 | 512 | 0–511 |

Remember how integer division works in C++.

```cpp
if (idx >= N / ____) {
    return;
}
```

Do you need ceiling division or floor division here?

## Hint 5 — Complete the kernel skeleton

Recall how you would swap two variables in a regular C++ program.

```cpp
float temp = a;
a = b;
b = temp;
```

Apply the same concept to GPU global memory.

```cpp
__global__ void reverse_array(float* input, int N) {

    int idx = ____________________;

    if (____________________) {
        return;
    }

    int reverse_idx = ____________________;

    float temp = ____________________;

    input[idx] = ____________________;

    input[reverse_idx] = ____________________;
}
```

Think about the following:

- Where is `temp` likely stored?
- How many global memory reads does each active thread perform?
- How many global memory writes?
- Does each thread need a loop?
- Does each thread need to communicate with another thread?

Leave `solve()` unchanged.

## Hint 6 — Do you need shared memory or synchronization?

Consider the data access patterns of your previous kernels.

| Property | Matrix multiplication | Matrix addition | Reverse array |
|---|---|---|---|
| Input reads per active thread | \(2N\) (naive) | 2 | 2 |
| Output writes per active thread | 1 | 1 | 2 |
| Data reuse across threads | Yes | No | No |
| In-place operation | No | Generally no | Yes |
| Shared memory beneficial | Yes | Generally no | Generally no |
| Synchronization required | For tiling | No | ? |
| Total work | \(O(N^3)\) | \(O(N^2)\) | \(O(N)\) |

Consider an array with 1024 elements and 256 threads per block.

| Thread | Block | Left index | Right index |
|---|---|---|---|
| T0 | 0 | 0 | 1023 |
| T1 | 0 | 1 | 1022 |
| T255 | 0 | 255 | 768 |
| T256 | 1 | 256 | 767 |
| T511 | 1 | 511 | 512 |

Notice that a thread can access global memory elements far outside the range associated with its block's thread indices.

Would that require synchronization?

Remember:

```cpp
__syncthreads();
```

Only synchronizes threads within the same block.

If every active thread owns a unique pair of elements, what would synchronization accomplish?

## Hint 7 — Analyze memory coalescing

This is where reverse array becomes particularly interesting from a GPU optimization perspective.

Consider \(N=1024\) and Warp 0.

| Memory access | T0 | T1 | T2 | T3 | ... | T31 |
|---|---|---|---|---|---|---|
| Left read | 0 | 1 | 2 | 3 | ... | 31 |
| Right read | 1023 | 1022 | 1021 | 1020 | ... | 992 |
| Left write | 0 | 1 | 2 | 3 | ... | 31 |
| Right write | 1023 | 1022 | 1021 | 1020 | ... | 992 |

The left-side accesses are clearly contiguous.

But what about the right-side accesses?

\[
1023,1022,1021,\ldots,992
\]

Although the addresses are accessed in descending order, they still occupy a contiguous memory region.

**Memory coalescing does not require addresses to increase with thread ID.**

For this aligned example, each fully active warp performs:

- 128 bytes of logical reads from the left.
- 128 bytes of logical reads from the right.
- 128 bytes of logical writes to the left.
- 128 bytes of logical writes to the right.

Total:

\[
\boxed{512\text{ bytes per active warp}}
\]

For an even-sized array, the total logical global memory traffic is:

\[
\frac{N}{2}\times(2+2)\times4
\]

\[
\boxed{8N\text{ bytes}}
\]

There are no floating-point arithmetic operations.

\[
\text{Arithmetic intensity}
=\frac{0\text{ FLOPs}}{16\text{ bytes}}
=0
\]

This is a **memory-bandwidth-bound problem** for sufficiently large arrays.

**Think about this:** What happens to memory transaction efficiency when \(N=1025\) instead of \(1024\), assuming an aligned base pointer?

## Hint 8 — Analyze warp divergence

Since you cannot modify `solve()`, suppose the launcher creates enough threads to cover all \(N\) elements.

For \(N=1024\), assuming 256 threads per block:

| Block | Thread indices | Active threads | Behavior |
|---|---|---|---|
| Block 0 | 0–255 | 256 | Swap |
| Block 1 | 256–511 | 256 | Swap |
| Block 2 | 512–767 | 0 | Return |
| Block 3 | 768–1023 | 0 | Return |

Although half the launched threads immediately return, does this necessarily cause warp divergence?

Remember that warp divergence occurs when threads **within the same warp** follow different execution paths.

Now consider \(N=1000\).

| Warp | Thread indices | Active threads |
|---|---|---|
| Warp 0 | 0–31 | 32 |
| Warp 1 | 32–63 | 32 |
| ... | ... | ... |
| Warp 14 | 448–479 | 32 |
| Warp 15 | 480–511 | 20 |
| Warp 16 | 512–543 | 0 |
| ... | ... | ... |

Ask yourself:

- How many warps actually experience divergence at the boundary?
- Is launching twice as many threads equivalent to doubling execution time?
- What overhead remains when an entire block immediately returns?

## Hint 9 — Optimize using `float4`

Recall how you used `uchar4` for color inversion and `float4` for matrix addition.

You can explore a similar vectorization technique here.

```cpp
float4* input4 = reinterpret_cast<float4*>(input);
```

Each `float4` contains four consecutive floating-point numbers.

Consider \(N=16\).

| Vector index | `.x` | `.y` | `.z` | `.w` |
|---|---|---|---|---|
| 0 | 1 | 2 | 3 | 4 |
| 1 | 5 | 6 | 7 | 8 |
| 2 | 9 | 10 | 11 | 12 |
| 3 | 13 | 14 | 15 | 16 |

Suppose thread 0 swaps vector 0 with vector 3.

You would obtain:

\[
[13,14,15,16,\ldots,1,2,3,4]
\]

Is that the correct reversed array?

You also need to reverse the **components within each vector**.

```cpp
float4 left = input4[idx];
float4 right = input4[reverse_idx];

float4 new_left;
float4 new_right;

new_left.x = right.____;
new_left.y = right.____;
new_left.z = right.____;
new_left.w = right.____;
```

Complete the corresponding assignments for `new_right`.

The thread mapping changes accordingly.

| Thread | Scalar approach | `float4` approach |
|---|---|---|
| T0 | 0 ↔ 15 | 0–3 ↔ 12–15 |
| T1 | 1 ↔ 14 | 4–7 ↔ 8–11 |
| T2 | 2 ↔ 13 | Return |
| T3 | 3 ↔ 12 | Return |
| T4 | 4 ↔ 11 | Return |
| T5 | 5 ↔ 10 | Return |
| T6 | 6 ↔ 9 | Return |
| T7 | 7 ↔ 8 | Return |

Think about four important edge cases:

- What happens when \(N\) is not divisible by four?
- What happens when \(N\) is divisible by four but not by eight?
- How would you reverse a middle `float4` vector?
- Are both vector memory accesses aligned to the required 16-byte boundary?

For your first vectorized implementation, consider using a scalar fallback when \(N\) is not divisible by eight. You can make this decision entirely inside the kernel.

## Recommended progression

| Version | Approach | Learning objective |
|---|---|---|
| V1 | Scalar pairwise swap | Thread ownership and race conditions |
| V2 | Scalar swap with two explicit temporary variables | Register usage and memory instruction scheduling |
| V3 | `float2` vectorization | Vectorized memory access |
| V4 | `float4` vectorization | Memory instruction efficiency |
| V5 | Vectorization with edge-case handling | Alignment and remainder handling |

I'd recommend implementing V1 first, testing it against odd and even array lengths, and then benchmarking the remaining versions without modifying `solve()`.

**Challenge question:** Your scalar implementation already achieves coalesced memory accesses in both directions. Vectorization reduces the number of active threads and potentially the number of memory instructions, but the total number of bytes transferred remains unchanged. Given that the launcher is fixed, could `float4` actually make your implementation slower? Why?
*/
__global__ void reverse_array(float* input, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N / 2){
        return;
    }

    int reverse_idx = N-1 - idx;

    float temp = input[idx];

    input[idx] = input[reverse_idx];

    input[reverse_idx] = temp;
}


// Other Approaches
/*
| Version | Approach | Learning objective |
|---|---|---|
| V1 | Scalar pairwise swap | Thread ownership and race conditions |
| V2 | Scalar swap with two explicit temporary variables | Register usage and memory instruction scheduling |
| V3 | `float2` vectorization | Vectorized memory access |
| V4 | `float4` vectorization | Memory instruction efficiency |
| V5 | Vectorization with edge-case handling | Alignment and remainder handling |
*/


// input is device pointer
extern "C" void solve(float* input, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    reverse_array<<<blocksPerGrid, threadsPerBlock>>>(input, N);
    cudaDeviceSynchronize();
}
