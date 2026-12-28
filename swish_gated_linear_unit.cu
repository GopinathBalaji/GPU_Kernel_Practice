#include <cuda_runtime.h>

// Method 1: Using N/2 threads
/*
For [Swish-Gated Linear Unit](https://leetgpu.com/challenges/swish-gated-linear-unit), you can build directly on your **SiLU kernel**. The new part is mapping each output to two elements from different halves of the input.

The supplied launcher uses a 1D grid and passes `halfN = N / 2` to the kernel. You can keep that as your baseline and experiment with launch configuration later. [leetgpu.com](https://leetgpu.com/challenges/swish-gated-linear-unit?utm_source=chatgpt.com)

## Hint 1 — Understand the operation

Split the input into two equal halves, \(x_1\) and \(x_2\). Then apply SiLU to the first half and multiply it element by element with the second.

\[
\operatorname{SiLU}(x)=\frac{x}{1+e^{-x}}
\]

\[
\operatorname{SwiGLU}(x_1,x_2)
=\operatorname{SiLU}(x_1)\cdot x_2
\]

For example, with

\[
\text{input}=[1,\ 2,\ 3,\ 4]
\]

the two halves are

\[
x_1=[1,\ 2]
\qquad
x_2=[3,\ 4]
\]

Try expressing each output without calculating its value yet.

\[
\text{output}[0]=\operatorname{SiLU}(\_\_)\cdot\_\_
\]

\[
\text{output}[1]=\operatorname{SiLU}(\_\_)\cdot\_\_
\]

How many output elements are there for an input of length \(N\)?

## Hint 2 — Map output indices to input indices

Let `halfN = N / 2`. Each output index `idx` needs one value from each half.

For `N = 8`:

| Output index | First-half index | Second-half index |
|---:|---:|---:|
| 0 | 0 | 4 |
| 1 | 1 | 5 |
| 2 | 2 | 6 |
| 3 | 3 | 7 |

Complete the relationship.

```cpp
float x1 = input[idx];
float x2 = input[idx + ____];
```

The challenge specifies an even `N`, so the two halves have equal lengths. [leetgpu.com](https://leetgpu.com/challenges/swish-gated-linear-unit?utm_source=chatgpt.com)

## Hint 3 — Map threads to outputs

Start with one thread per output, using the global index from your SiLU kernel.

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

Each active thread reads two input elements and writes one output element.

| Thread | First read | Second read | Write |
|---|---|---|---|
| T0 | `input[0]` | `input[halfN]` | `output[0]` |
| T1 | `input[1]` | `input[halfN + 1]` | `output[1]` |
| T2 | `input[2]` | `input[halfN + 2]` | `output[2]` |

The supplied kernel receives `halfN`, so think about the guard:

```cpp
if (idx >= ____) {
    return;
}
```

Why would checking against the original input length allow too many threads to write output?

## Hint 4 — Reuse your stable SiLU calculation

You already implemented SiLU with separate formulas for positive and negative inputs.

For the first-half value `x1`, compute

\[
s=\operatorname{SiLU}(x_1)
\]

Then use the second-half value as the gate.

```cpp
float result = s * ____;
```

Check the order of operations. Which input goes through SiLU, and which input is multiplied afterward?

## Hint 5 — Complete the kernel skeleton

```cpp
__global__ void swiglu_kernel(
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

    float silu_value;

    if (x1 >= 0.0f) {
        silu_value = ____________________;
    } else {
        float exp_x = expf(____);
        silu_value = ____________________;
    }

    output[idx] = ____________________;
}
```

You can also move your existing SiLU calculation into a `__device__` helper and call it from this kernel.

## Hint 6 — Check memory access

For a full warp, the access pattern starts like this.

| Access | T0 | T1 | T2 | … | T31 |
|---|---:|---:|---:|---|---:|
| First half | 0 | 1 | 2 | … | 31 |
| Second half | `halfN` | `halfN+1` | `halfN+2` | … | `halfN+31` |
| Output | 0 | 1 | 2 | … | 31 |

Each access covers a consecutive range, which is favorable for coalescing. Alignment can affect how many memory transactions are needed, especially for the second half.

Ask yourself:

- Is any input value reused by another output?
- Would shared memory eliminate a global read?
- Do threads need to synchronize before writing their results?

## Hint 7 — Experiment with the launch configuration

Since you can modify the body of `solve()` while preserving its signature, benchmark the baseline with different block sizes.

| Version | Threads per block | Purpose |
|---|---:|---|
| V1 | 256 | Supplied baseline |
| V2 | 128 | Compare smaller blocks |
| V3 | 512 | Compare larger blocks |

For each version, calculate the number of blocks from the **number of outputs**, `halfN`, using ceiling division. Keep the bounds check in the kernel.

After that, you can explore a grid-stride loop or multiple outputs per thread, as you did for SiLU. Measure each change independently. The added second input load and the smaller output size can change the result relative to your SiLU benchmarks.

## Hint 8 — Test the indexing

Use small inputs where you can identify the halves easily.

| Input | What to check |
|---|---|
| `[1, 2]` | One output, using `1` for SiLU and `2` for the gate |
| `[1, 2, 3, 4]` | Pair `1` with `3`, and `2` with `4` |
| `[0, -1, 5, 6]` | Zero and negative first-half values |
| `[1, 2, 0, -3]` | Zero and negative gate values |

**Challenge question:** For `N = 8`, what output would you calculate if you paired adjacent values `(1, 2)` and `(3, 4)` instead of pairing positions across the two halves? How would a small test expose that indexing mistake?
*/
__global__ void swiglu_kernel(const float* input, float* output, int halfN) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= halfN){
        return;
    }

    float x1 = input[idx];
    float x2 = input[idx + halfN];

    float silu_value;

    if(x1 >= 0.0f){
        float sigmoid = 1.0f / (1 + expf(-x1));
        silu_value = sigmoid * x1;
    }else{
        float exp_x1 = expf(x1);
        float sigmoid = exp_x1 / (1.0f + exp_x1);
        silu_value = sigmoid * x1;
    }

    output[idx] = silu_value * x2;
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int halfN = N / 2;
    int threadsPerBlock = 256;
    int blocksPerGrid = (halfN + threadsPerBlock - 1) / threadsPerBlock;

    swiglu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, halfN);
    cudaDeviceSynchronize();
}
