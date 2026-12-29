#include <cuda_runtime.h>

// Method 1: 1 element per thread mapping
/*
For [Value Clipping](https://leetgpu.com/challenges/value-clipping), start with a one-dimensional, one-thread-per-element kernel. Each thread reads one value, brings it inside the interval `[lo, hi]`, and writes the result at the same index.

You can modify the body of `solve()` and experiment with the launch configuration while keeping its signature unchanged.

## Hint 1 — Understand clipping

For an input value \(x\), there are three cases:

\[
\operatorname{clip}(x, lo, hi)=
\begin{cases}
lo & x < lo \\
x & lo \le x \le hi \\
hi & x > hi
\end{cases}
\]

For example, suppose:

```text
input = [-2.0, 1.5, 3.0, 4.5]
lo = 0.0
hi = 3.5
```

Try filling in the output:

```text
output = [____, ____, ____, ____]
```

Which values change, and which stay the same? The challenge guarantees `lo <= hi`. 

## Hint 2 — Map threads to elements

Assign each thread one output index:

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

Each active thread reads and writes the **same index**:

| Thread | Read | Write |
| --- | --- | --- |
| T0 | `input[0]` | `output[0]` |
| T1 | `input[1]` | `output[1]` |
| T2 | `input[2]` | `output[2]` |

The last block may contain more threads than there are remaining elements. Complete the guard:

```cpp
if (idx >= ____) {
    return;
}
```

## Hint 3 — Clip without three separate cases

You can write the three cases using two operations:

1. Make sure the value is **at least** `lo`.
2. Make sure the result is **at most** `hi`.

CUDA provides `fmaxf` and `fminf` for floating-point values. Fill in the blanks:

```cpp
float x = input[idx];
float lower_clipped = fmaxf(x, ____);
float result = fminf(lower_clipped, ____);
```

Trace those two operations for values below, inside, and above the interval. What happens when `lo == hi`?

## Hint 4 — Complete the kernel skeleton

```cpp
__global__ void clip_kernel(
    const float* input,
    float* output,
    float lo,
    float hi,
    int N
) {
    int idx = ____________________;

    if (____________________) {
        return;
    }

    float x = ____________________;
    float lower_clipped = ____________________;
    float result = ____________________;

    output[____] = result;
}
```

You can keep the two clipping operations separate while debugging, then combine them into one expression if you prefer.

## Hint 5 — Choose the launch configuration

Start with **256 threads per block**. Calculate enough blocks to cover all `N` elements, including a partially filled final block.

```cpp
int threadsPerBlock = 256;
int blocksPerGrid = ____________________;
```

For integer ceiling division, consider how you would compute \(\lceil N / \text{threadsPerBlock} \rceil\) using integer arithmetic.

Then try a few block sizes while preserving the `solve()` signature:

| Version | Threads per block | Purpose |
| --- | ---: | --- |
| V1 | 256 | Establish a baseline |
| V2 | 128 | Compare smaller blocks |
| V3 | 512 | Compare larger blocks |

Keep the bounds check in every version and measure each change.

## Hint 6 — Think about memory access

A warp running the baseline kernel reads consecutive inputs and writes consecutive outputs:

| Access | T0 | T1 | T2 | … | T31 |
| --- | --- | --- | --- | --- | --- |
| Input | `input[0]` | `input[1]` | `input[2]` | … | `input[31]` |
| Output | `output[0]` | `output[1]` | `output[2]` | … | `output[31]` |

This access pattern is favorable for coalescing. Ask yourself:

- Does one output need a value read by another thread?
- Would shared memory save an input read?
- Do threads need to synchronize before writing?

Once the baseline works, you can experiment with a grid-stride loop or multiple elements per thread. Benchmark those changes: the extra indexing work may or may not help.

## Hint 7 — Test boundaries

| Test | What to check |
| --- | --- |
| Values below, inside, and above `[lo, hi]` | All three clipping cases |
| Values exactly equal to `lo` and `hi` | Both boundaries |
| `lo == hi` | Every result equals that bound |
| `N = 1` | A mostly inactive block |
| `N = 257` with 256 threads per block | The partially filled second block |

**Challenge question:** If you round the number of blocks *down* instead of up, which element is missed when `N = 257` and there are 256 threads per block?
*/
__global__ void clip_kernel(const float* input, float* output, float lo, float hi, int N) {
    int idx  = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N){
        return;
    }

    float x = input[idx];
    float lower_clipped = fmaxf(x, lo);
    float result = fminf(lower_clipped, hi);

    output[idx] = result;
}


// Other optimization methods
/*
The best optimizations to try are **vectorized memory access**, **multiple elements per thread**, and **launch tuning**. Keep your scalar kernel as a baseline: clipping does very little arithmetic, so a more complicated kernel is not automatically faster.

A published description lists the performance test as \(N=100{,}000\). At that size, the kernel reads and writes about **800 KB** of float data, and launch overhead and caching may matter alongside memory throughput. Check the current challenge page and benchmark on its actual GPU; the best choice depends on the hardware and measurement setup. 

## 1. Make the scalar baseline efficient

Use one thread per element with consecutive threads accessing consecutive elements. For the clipping operation, compare your conditional version with a pair of floating-point min/max operations:

```cpp
float x = input[idx];
float clipped = fminf(fmaxf(x, lo), hi);
```

This is a compact way to express the operation for the challenge’s finite input values. The compiler may already produce efficient code for either form, so measure before assuming one is faster.

Consecutive accesses are important: a warp reading consecutive floats gives the hardware a favorable coalescing pattern. [docs.nvidia.com](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html?highlight=bank\&utm_source=chatgpt.com)

**Experiment:** Try block sizes of 128, 256, and 512 threads. Keep everything else unchanged.

## 2. Process several elements per thread

Instead of launching roughly \(N\) threads, let each thread process, say, four elements. A useful mapping is to give each block a tile and have threads access it in **stripes**:

```cpp
int tileStart = blockIdx.x * blockDim.x * 4;
int first = tileStart + threadIdx.x;

// This thread considers:
// first
// first + blockDim.x
// first + 2 * blockDim.x
// first + 3 * blockDim.x
```

Add a bounds check for each element. For each stripe, neighboring threads still access neighboring floats.

**Why try it?** Fewer threads and blocks may reduce some scheduling and indexing overhead, and each thread has more independent work. **Why might it lose?** Fewer active threads can reduce latency hiding, and extra registers or bounds checks can cost time.

Try 2, 4, and 8 elements per thread. For the block count, remember that each block now covers `blockDim.x * elementsPerThread` elements.

## 3. Try vectorized loads and stores

Another approach is to use `float2` or `float4`: each thread loads a contiguous group of values, clips each component, and stores the group.

For `float4`, think through this mapping:

```text
thread 0 → input[0..3]
thread 1 → input[4..7]
thread 2 → input[8..11]
```

The arithmetic still happens per float. The potential benefit is **fewer memory instructions**, rather than fewer bytes transferred. NVIDIA describes vectorized loads and stores as a way to reduce instruction count, but the improvement depends on the kernel and GPU. [NVIDIA Technical Blog](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/?utm_source=chatgpt.com)

There are two correctness details:

- Both input and output addresses used as `float4` must be **16-byte aligned**. A `float*` type alone doesn’t prove this; an offset pointer may be misaligned. Use a scalar fallback unless alignment is guaranteed or checked.
- Handle the remaining `N % 4` values without reading or writing past the end. You can do this in the same kernel; a separate tail kernel adds another launch.

**Hint:** Let `numVectors = N / 4`. What range of element indices remains after those full vectors?

## 4. Try a grid-stride loop

A grid-stride loop lets you launch a chosen number of blocks and have each thread process more elements when needed:

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
int stride = blockDim.x * gridDim.x;

for (int i = idx; i < N; i += stride) {
    // Clip input[i] into output[i].
}
```

You can experiment with capping the number of blocks instead of launching one thread for every element. Consecutive threads still access consecutive elements on each iteration.

This is primarily a **tuning option**, not a guaranteed speedup: too few blocks may leave GPU resources idle, while the loop adds overhead.

## 5. Check synchronization and timing

If the execution environment guarantees that the result is consumed in the correct stream order, an explicit `cudaDeviceSynchronize()` inside `solve()` may be unnecessary and can add overhead. Verify the challenge’s execution contract before removing it.

For comparisons:

1. Run each version multiple times and compare stable timings.
2. Change one thing at a time: block size, elements per thread, or vector width.
3. Test correctness on small and irregular sizes as well as the benchmark size.
4. If possible, inspect generated code to see whether a `float4` version actually produces vectorized memory instructions.

A good sequence is **scalar baseline → striped 4-elements-per-thread → `float4` with a safe tail → grid-size tuning**. If you share your current kernel and timing, I can suggest which of these is most promising for it.
*/


// Method 2: Process several elements per thread
/*
With this method, each block handles a **tile of four stripes**, and each thread handles one element in each stripe. Threads in the same warp access consecutive elements within a stripe, which preserves coalesced access.

For an easy example, suppose each block has **4 threads** and each thread handles **4 elements**. Each block covers \(4 \times 4 = 16\) elements:

| Block | Thread | Stripe 0 | Stripe 1 | Stripe 2 | Stripe 3 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | T0 | 0 | 4 | 8 | 12 |
| 0 | T1 | 1 | 5 | 9 | 13 |
| 0 | T2 | 2 | 6 | 10 | 14 |
| 0 | T3 | 3 | 7 | 11 | 15 |
| 1 | T0 | 16 | 20 | 24 | 28 |
| 1 | T1 | 17 | 21 | 25 | 29 |
| 1 | T2 | 18 | 22 | 26 | 30 |
| 1 | T3 | 19 | 23 | 27 | 31 |

Here is the mapping in a kernel, using 4 elements per thread:

```cpp
__global__ void clip_kernel(
    const float* input,
    float* output,
    float lo,
    float hi,
    int N
) {
    constexpr int elementsPerThread = 4;

    // First element assigned to this block.
    int tileStart = blockIdx.x * blockDim.x * elementsPerThread;

    // First element assigned to this thread.
    int first = tileStart + threadIdx.x;

    #pragma unroll
    for (int j = 0; j < elementsPerThread; ++j) {
        int idx = first + j * blockDim.x;

        if (idx < N) {
            float x = input[idx];
            output[idx] = fminf(fmaxf(x, lo), hi);
        }
    }
}
```

If you use **256 threads per block**, each block covers \(256 \times 4 = 1024\) elements. For block 0, the mapping begins:

| Thread | Stripe 0 | Stripe 1 | Stripe 2 | Stripe 3 |
| --- | ---: | ---: | ---: | ---: |
| T0 | 0 | 256 | 512 | 768 |
| T1 | 1 | 257 | 513 | 769 |
| T2 | 2 | 258 | 514 | 770 |
| … | … | … | … | … |
| T255 | 255 | 511 | 767 | 1023 |

In `solve()`, calculate the launch size from the number of **elements each block covers**:

```cpp
int threadsPerBlock = 256;
int elementsPerThread = 4;
int elementsPerBlock = threadsPerBlock * elementsPerThread;

int blocksPerGrid = (N + elementsPerBlock - 1) / elementsPerBlock;

clip_kernel<<<blocksPerGrid, threadsPerBlock>>>(
    input, output, lo, hi, N
);
```

Keep the existing `solve()` signature unchanged. The `idx < N` check handles a partially filled final tile. Benchmark this against your one-element-per-thread kernel: it launches fewer threads, but that does not guarantee a speedup.
*/
// __global__ void clip_kernel(
//     const float* input,
//     float* output,
//     float lo,
//     float hi,
//     int N
// ) {
//     constexpr int elementsPerThread = 4;

//     // First element assigned to this block.
//     int tileStart = blockIdx.x * blockDim.x * elementsPerThread;

//     // First element assigned to this thread.
//     int first = tileStart + threadIdx.x;

//     #pragma unroll
//     for (int j = 0; j < elementsPerThread; ++j) {
//         int idx = first + j * blockDim.x;

//         if (idx < N) {
//             float x = input[idx];
//             output[idx] = fminf(fmaxf(x, lo), hi);
//         }
//     }
// }

// extern "C" void solve(const float* input, float* output, float lo, float hi, int N) {
//     int threadsPerBlock = 256;
//     int elementsPerThread = 4;
//     int elementsPerBlock = threadsPerBlock * elementsPerThread;

//     int blocksPerGrid = (N + elementsPerBlock - 1) / elementsPerBlock;

//     clip_kernel<<<blocksPerGrid, threadsPerBlock>>>(
//         input, output, lo, hi, N
//     );
// }



// input, output are device pointers
extern "C" void solve(const float* input, float* output, float lo, float hi, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    clip_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, lo, hi, N);
    cudaDeviceSynchronize();
}
