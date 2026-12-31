#include <cuda_runtime.h>

// Method 1: One thread per output
/*
For [Gaussian Error Gated Linear Unit](https://leetgpu.com/challenges/gaussian-error-gated-linear-unit), you can reuse the **two-halves indexing** from SwiGLU. The key difference is that this challenge applies GELU to the **second half**, then multiplies it by the corresponding value from the first half.

The challenge page wasn’t directly readable in search, so the formula and constraints below come from a published description of the problem. [Agicy's Blog](https://blog.agicy.cn/techniques/leetgpu/challenges/easy/65_geglu.html?utm_source=chatgpt.com)

## Hint 1 — Understand the operation

Split the input into two equal halves, \(x_1\) and \(x_2\). For each pair of corresponding elements, compute:

\[
\operatorname{GEGLU}(x_1, x_2)
= x_1 \cdot \operatorname{GELU}(x_2)
\]

The erf-based GELU is:

\[
\operatorname{GELU}(x)
= \frac{x}{2}\left(1+\operatorname{erf}\left(\frac{x}{\sqrt{2}}\right)\right)
\]

For example:

```text
input = [2, -1, 1, 0.5]

first half  = [ 2,  -1]
second half = [ 1, 0.5]
```

Fill in the inputs used for each output:

\[
\text{output}[0] = \_\_\_\_ \cdot \operatorname{GELU}(\_\_\_\_)
\]

\[
\text{output}[1] = \_\_\_\_ \cdot \operatorname{GELU}(\_\_\_\_)
\]

How many outputs are there for an input of length \(N\)?

**Watch the order:** your earlier SwiGLU challenge applied SiLU to the first half. Here, GELU goes on the second half.

## Hint 2 — Map output indices to input indices

Let `halfN = N / 2`. Each output needs one value from each half.

For `N = 8`:

| Output index | First-half index | Second-half index |
| ---: | ---: | ---: |
| 0 | 0 | 4 |
| 1 | 1 | 5 |
| 2 | 2 | 6 |
| 3 | 3 | 7 |

Complete the relationship:

```cpp
float x1 = input[idx];
float x2 = input[idx + ____];
```

The published description says `N` is even, so the two halves have equal lengths. [Agicy's Blog](https://blog.agicy.cn/techniques/leetgpu/challenges/easy/65_geglu.html?utm_source=chatgpt.com)

## Hint 3 — Map threads to outputs

Start with one thread per output:

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

| Thread | First read | Second read | Write |
| --- | --- | --- | --- |
| T0 | `input[0]` | `input[halfN]` | `output[0]` |
| T1 | `input[1]` | `input[halfN + 1]` | `output[1]` |
| T2 | `input[2]` | `input[halfN + 2]` | `output[2]` |

The last block may contain extra threads. Complete the guard:

```cpp
if (idx >= ____) {
    return;
}
```

Why would checking `idx` against the original input length `N` allow too many threads to write?

## Hint 4 — Compute GELU

CUDA provides `erff` for the single-precision error function. You can use a float constant for \(1/\sqrt{2}\):

```cpp
const float invSqrt2 = 0.70710678f;
```

Build the calculation in steps:

```cpp
float erfValue = erff(____ * invSqrt2);

float geluValue = 0.5f * ____ * (1.0f + erfValue);

float result = ____ * geluValue;
```

Which blanks should contain `x1`, and which should contain `x2`?

Use the **erf-based form** for this challenge; the tanh expression is an approximation and is not the specified calculation. [Agicy's Blog](https://blog.agicy.cn/techniques/leetgpu/challenges/easy/65_geglu.html?utm_source=chatgpt.com)

## Hint 5 — Complete the kernel skeleton

```cpp
#include <cuda_runtime.h>
#include <math.h>

__global__ void geglu_kernel(
    const float* input,
    float* output,
    int halfN
) {
    int idx = ____________________;

    if (____________________) {
        return;
    }

    float x1 = ____________________;
    float x2 = ____________________;

    const float invSqrt2 = 0.70710678f;

    float erfValue = ____________________;
    float geluValue = ____________________;

    output[idx] = ____________________;
}
```

As a check, if the second-half value is zero, what should GELU—and therefore the output—be?

## Hint 6 — Check memory access

For a full warp, consecutive threads access consecutive positions in each half:

| Access | T0 | T1 | T2 | … | T31 |
| --- | --- | --- | --- | --- | --- |
| First half | 0 | 1 | 2 | … | 31 |
| Second half | `halfN` | `halfN + 1` | `halfN + 2` | … | `halfN + 31` |
| Output | 0 | 1 | 2 | … | 31 |

Each access covers a consecutive range, which is favorable for coalescing. Alignment of the second half can affect the number of memory transactions.

Ask yourself:

- Is an input value reused by another output?
- Would shared memory eliminate any reads?
- Does a thread need another thread’s result before writing?

## Hint 7 — Experiment with launch configuration

Keep the `solve()` signature unchanged. Inside it, compute `halfN` and launch enough threads for the **output length**, not the full input length.

Try these block sizes:

| Version | Threads per block | Purpose |
| --- | ---: | --- |
| V1 | 256 | Baseline |
| V2 | 128 | Compare smaller blocks |
| V3 | 512 | Compare larger blocks |

Calculate the block count with ceiling division:

```cpp
int blocksPerGrid = (halfN + threadsPerBlock - 1) / threadsPerBlock;
```

Then explore a grid-stride loop or the striped multiple-outputs-per-thread mapping you used for Value Clipping. Keep a bounds check for every output index and benchmark each change independently. Unlike clipping, this kernel also performs an error-function calculation, so the same tuning choices may not win.

## Hint 8 — Test the gate and indexing

| Input | What to check |
| --- | --- |
| `[1, 0]` | A zero gate produces zero |
| `[0, 1]` | A zero first-half value produces zero |
| `[2, -1, 1, 0.5]` | Pair across halves and apply GELU to the second half |
| `[3, 4, -1, 2]` | Negative and positive gate values |
| A length where `halfN` is just above a block boundary | The final partial block |

**Challenge question:** For input `[2, 1]`, how would the result differ if you accidentally computed `GELU(2) * 1` instead of `2 * GELU(1)`? Use that case to expose the gate-order mistake.
*/
__global__ void geglu_kernel(const float* input, float* output, int halfN) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if(idx >= halfN){
        return;
    }

    float x1 = input[idx];
    float x2 = input[idx + halfN];

    const float invSqrt2 = 0.70710678f;

    float erfValue = erff(x2 * invSqrt2);

    float geluValue = 0.5f * x2 * (1.0f + erfValue);

    float result = x1 * geluValue;

    output[idx] = result;
}


// Method 2: Striped Multiple outputs per thread approach
/*
In the **striped multiple-outputs-per-thread** approach, each thread computes several output elements. For each output index, it reads one value from each input half and applies GELU to the second-half value.

For a small mapping example, suppose a block has **4 threads** and each thread computes **4 outputs**. Block 0 covers 16 output indices:

| Thread | Stripe 0 | Stripe 1 | Stripe 2 | Stripe 3 |
| --- | ---: | ---: | ---: | ---: |
| T0 | 0 | 4 | 8 | 12 |
| T1 | 1 | 5 | 9 | 13 |
| T2 | 2 | 6 | 10 | 14 |
| T3 | 3 | 7 | 11 | 15 |

For example, when T1 computes output index `5`, it reads:

```text
first-half value:  input[5]
second-half value: input[halfN + 5]
write:             output[5]
```

Within each stripe, neighboring threads access neighboring indices in both halves and in the output.

## Kernel mapping

```cpp
#include <cuda_runtime.h>
#include <math.h>

__global__ void geglu_striped_kernel(
    const float* input,
    float* output,
    int halfN
) {
    constexpr int outputsPerThread = 4;
    constexpr float invSqrt2 = 0.70710678f;

    int tileStart = blockIdx.x * blockDim.x * outputsPerThread;
    int first = tileStart + threadIdx.x;

    #pragma unroll
    for (int stripe = 0; stripe < outputsPerThread; ++stripe) {
        int idx = first + stripe * blockDim.x;

        if (idx < halfN) {
            float x1 = input[idx];
            float x2 = input[halfN + idx];

            float gelu = 0.5f * x2 * (1.0f + erff(x2 * invSqrt2));

            output[idx] = x1 * gelu;
        }
    }
}
```

With **256 threads per block**, each block covers \(256 \times 4 = 1024\) output indices:

| Thread | Stripe 0 | Stripe 1 | Stripe 2 | Stripe 3 |
| --- | ---: | ---: | ---: | ---: |
| T0 | 0 | 256 | 512 | 768 |
| T1 | 1 | 257 | 513 | 769 |
| T2 | 2 | 258 | 514 | 770 |
| … | … | … | … | … |
| T255 | 255 | 511 | 767 | 1023 |

Block 1 starts at output index 1024. Every output index is checked against `halfN`, so the final block can safely contain a partially filled tile.

## Launch configuration

Inside `solve()`, keep the existing function signature and calculate the grid from the **number of outputs**:

```cpp
int halfN = N / 2;

constexpr int threadsPerBlock = 256;
constexpr int outputsPerThread = 4;

int outputsPerBlock = threadsPerBlock * outputsPerThread;
int blocksPerGrid = (halfN + outputsPerBlock - 1) / outputsPerBlock;

geglu_striped_kernel<<<blocksPerGrid, threadsPerBlock>>>(
    input, output, halfN
);
```

Keep `outputsPerThread` consistent between the launcher and kernel. Benchmark this against your one-output-per-thread version, then try 2 and 8 outputs per thread. More work per thread can help or hurt depending on register use and the available parallelism.
*/
// #include <cuda_runtime.h>
// #include <math.h>

// __global__ void geglu_striped_kernel(
//     const float* input,
//     float* output,
//     int halfN
// ) {
//     constexpr int outputsPerThread = 4;
//     constexpr float invSqrt2 = 0.70710678f;

//     int tileStart = blockIdx.x * blockDim.x * outputsPerThread;
//     int first = tileStart + threadIdx.x;

//     #pragma unroll
//     for (int stripe = 0; stripe < outputsPerThread; ++stripe) {
//         int idx = first + stripe * blockDim.x;

//         if (idx < halfN) {
//             float x1 = input[idx];
//             float x2 = input[halfN + idx];

//             float gelu = 0.5f * x2 * (1.0f + erff(x2 * invSqrt2));

//             output[idx] = x1 * gelu;
//         }
//     }
// }


// extern "C" void solve(const float* input, float* output, int N) {
//     int halfN = N / 2;

//     constexpr int threadsPerBlock = 256;
//     constexpr int outputsPerThread = 4;

//     int outputsPerBlock = threadsPerBlock * outputsPerThread;
//     int blocksPerGrid = (halfN + outputsPerBlock - 1) / outputsPerBlock;

//     geglu_striped_kernel<<<blocksPerGrid, threadsPerBlock>>>(
//         input, output, halfN
//     );
// }



// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int halfN = N / 2;
    int threadsPerBlock = 256;
    int blocksPerGrid = (halfN + threadsPerBlock - 1) / threadsPerBlock;

    geglu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, halfN);
    cudaDeviceSynchronize();
}
