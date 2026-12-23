#include <cuda_runtime.h>

// Method 1: With branch diversion
/*
For the [LeetGPU Leaky ReLU](https://leetgpu.com/challenges/leaky-relu) problem, you can apply concepts from your **color inversion, matrix addition, and reverse array kernels**, while exploring a new GPU programming concept — **warp divergence and branchless programming**.

Since you cannot modify the `solve()` launcher, we'll focus entirely on optimizations within the kernel.

I'll give you progressive hints without revealing the complete solution.

## Hint 1 — Understand the operation

Leaky ReLU (Leaky Rectified Linear Unit) is an activation function commonly used in neural networks.

The mathematical definition is:

\[
\boxed{
f(x)=
\begin{cases}
x & \text{if } x>0\\
\alpha x & \text{if } x\leq 0
\end{cases}
}
\]

For this problem, the leakage coefficient is fixed at \(\alpha=0.01\). [Agicy's Blog](https://blog.agicy.cn/techniques/leetgpu/challenges/easy/23_leaky_relu.html?utm_source=chatgpt.com)

For example:

\[
X=[-5.0,-2.0,-1.0,0.0,1.0,2.0,5.0]
\]

\[
\downarrow
\]

\[
Y=[-0.05,-0.02,-0.01,0.0,1.0,2.0,5.0]
\]

Compare standard ReLU with Leaky ReLU.

| Input | ReLU | Leaky ReLU |
|---:|---:|---:|
| -100.0 | 0.0 | -1.0 |
| -10.0 | 0.0 | -0.1 |
| -5.0 | 0.0 | -0.05 |
| -1.0 | 0.0 | -0.01 |
| 0.0 | 0.0 | 0.0 |
| 1.0 | 1.0 | 1.0 |
| 5.0 | 5.0 | 5.0 |
| 10.0 | 10.0 | 10.0 |

Ask yourself:

- How many input elements does each thread need to read?
- How many output elements does each thread need to write?
- Does each thread need a loop?
- Is there any dependency between neighboring elements?
- Does the output depend on the element's index or its value?

## Hint 2 — Choose your thread mapping

Recall the 1D thread indexing from your reverse array kernel.

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

For \(N=8\), consider the following thread mapping.

| Thread | Input index | Input value | Operation | Output value |
|---|---:|---:|---|---:|
| T0 | 0 | -4.0 | Multiply by 0.01 | -0.04 |
| T1 | 1 | 2.0 | Identity | 2.0 |
| T2 | 2 | -3.0 | Multiply by 0.01 | -0.03 |
| T3 | 3 | 5.0 | Identity | 5.0 |
| T4 | 4 | 0.0 | Multiply by 0.01 | 0.0 |
| T5 | 5 | -8.0 | Multiply by 0.01 | -0.08 |
| T6 | 6 | 7.0 | Identity | 7.0 |
| T7 | 7 | -1.0 | Multiply by 0.01 | -0.01 |

Recall your reverse array boundary condition:

```cpp
if (idx >= N / 2) {
    return;
}
```

You used `N / 2` because each thread was responsible for two elements.

For Leaky ReLU, each thread is responsible for one element.

What should your boundary condition be?

```cpp
if (idx >= ____) {
    return;
}
```

## Hint 3 — Load the input into a register

Instead of repeatedly accessing global memory, load the input value into a local variable.

```cpp
float x = input[idx];
```

The compiler will typically keep this value in a register.

Now consider implementing the mathematical function using a simple conditional.

```cpp
if (x > ____) {
    output[idx] = ____;
}
else {
    output[idx] = ____;
}
```

Remember the difference between floating-point literals in C++.

| Literal | Type | Size |
|---|---|---:|
| `0.01` | `double` | 8 bytes |
| `0.01f` | `float` | 4 bytes |
| `0.0` | `double` | 8 bytes |
| `0.0f` | `float` | 4 bytes |

Since you're working with 32-bit floating-point numbers, which literals should you use?

Why might accidentally introducing double-precision arithmetic affect GPU performance?

## Hint 4 — Complete the kernel skeleton

Try implementing the straightforward conditional approach first.

```cpp
__global__ void leaky_relu_kernel(
    const float* input,
    float* output,
    int N
) {
    int idx = ____________________;

    if (____________________) {
        return;
    }

    float x = ____________________;

    if (____________________) {
        output[idx] = ____________________;
    }
    else {
        output[idx] = ____________________;
    }
}
```

Keep your provided kernel signature and `solve()` launcher unchanged.

Test your implementation mentally against these cases.

| Input | Expected output | What it tests |
|---:|---:|---|
| `5.0f` | `5.0f` | Positive input |
| `-5.0f` | `-0.05f` | Negative input |
| `0.0f` | `0.0f` | Boundary |
| `-100.0f` | `-1.0f` | Larger negative input |
| `0.001f` | `0.001f` | Small positive input |
| `-0.001f` | `-0.00001f` | Small negative input |

## Hint 5 — Do you need shared memory?

Compare the memory access patterns of your previous kernels.

| Property | Matrix addition | Reverse array | Leaky ReLU |
|---|---|---|---|
| Input reads per active thread | 2 | 2 | 1 |
| Output writes per active thread | 1 | 2 | 1 |
| Floating-point arithmetic per thread | 1 addition | None | Up to 1 multiplication |
| Data reuse across threads | No | No | No |
| In-place operation | No | Yes | No |
| Shared memory beneficial | Generally no | Generally no | Generally no |
| Synchronization required | No | No | ? |
| Data-dependent conditional | No | No | Yes |
| Total work | \(O(N^2)\) | \(O(N)\) | \(O(N)\) |

Every thread can independently load, compute, and store its result.

Ask yourself:

- Would shared memory reduce the number of global memory reads?
- Would `__syncthreads()` provide any benefit?
- Could two threads write to the same output location?
- Is there any reason to use atomic operations?

## Hint 6 — Understand warp divergence

This is arguably the most interesting learning opportunity in this problem.

Recall that a CUDA warp consists of 32 threads.

Consider three possible input distributions.

### Scenario A — All positive numbers

| Thread | T0 | T1 | T2 | T3 | ... | T31 |
|---|---:|---:|---:|---:|---|---:|
| Input | 1 | 4 | 2 | 8 | ... | 5 |
| `x > 0` | True | True | True | True | ... | True |
| Operation | Identity | Identity | Identity | Identity | ... | Identity |

Every thread follows the same logical path.

### Scenario B — All negative numbers

| Thread | T0 | T1 | T2 | T3 | ... | T31 |
|---|---:|---:|---:|---:|---|---:|
| Input | -1 | -4 | -2 | -8 | ... | -5 |
| `x > 0` | False | False | False | False | ... | False |
| Operation | Multiply | Multiply | Multiply | Multiply | ... | Multiply |

Again, every thread follows the same logical path.

### Scenario C — Mixed positive and negative numbers

| Thread | T0 | T1 | T2 | T3 | ... | T31 |
|---|---:|---:|---:|---:|---|---:|
| Input | -1 | 4 | -2 | 8 | ... | -5 |
| `x > 0` | False | True | False | True | ... | False |
| Operation | Multiply | Identity | Multiply | Identity | ... | Multiply |

Now threads within the same warp want to execute different operations.

If the compiler generates an actual conditional branch, the warp may need to execute both paths with different active threads.

| Execution path | T0 | T1 | T2 | T3 | ... | T31 |
|---|---|---|---|---|---|---|
| Positive path | Inactive | Active | Inactive | Active | ... | Inactive |
| Negative path | Active | Inactive | Active | Inactive | ... | Active |

This is **warp divergence**.

However, CUDA compilers can convert short conditional statements into predicated instructions or conditional selects, avoiding an actual divergent branch.

Think about the following:

- Can you express Leaky ReLU without an explicit `if-else`?
- Would performing a multiplication for every thread be cheaper than executing divergent branches?
- Does writing an `if` statement necessarily generate a branch instruction?

## Hint 7 — Use the ternary operator

Recall the C++ ternary operator.

```cpp
condition ? value_if_true : value_if_false;
```

You can express your activation function using a single assignment.

```cpp
float x = input[idx];

output[idx] = (________) ? ________ : ________;
```

This gives the compiler an opportunity to generate a conditional selection instruction.

Conceptually, CUDA's PTX instruction set provides an instruction called `selp` (select predicate).

```cpp
result = predicate ? a : b;
```

The compiler may generate equivalent instructions for both your `if-else` and ternary implementations.

| Property | `if-else` | Ternary |
|---|---|---|
| Readability | Explicit | Compact |
| Conditional logic | Yes | Yes |
| May compile to conditional select | Yes | Yes |
| Guaranteed branchless | No | No |
| Global memory traffic | Same | Same |

**Challenge:** Could both implementations produce identical GPU machine code?

## Hint 8 — Derive a branchless mathematical expression

Recall the standard ReLU function:

\[
\operatorname{ReLU}(x)=\max(0,x)
\]

Leaky ReLU can also be expressed using a maximum operation.

Consider comparing \(x\) with \(\alpha x\).

For \(\alpha=0.01\):

| \(x\) | \(0.01x\) | Larger value | Expected Leaky ReLU |
|---:|---:|---:|---:|
| -100 | -1.0 | -1.0 | -1.0 |
| -10 | -0.1 | -0.1 | -0.1 |
| -5 | -0.05 | -0.05 | -0.05 |
| -1 | -0.01 | -0.01 | -0.01 |
| 0 | 0 | 0 | 0 |
| 1 | 0.01 | 1 | 1 |
| 5 | 0.05 | 5 | 5 |
| 10 | 0.1 | 10 | 10 |

Notice a pattern?

For positive numbers:

\[
x>\alpha x
\]

For negative numbers:

\[
x<\alpha x
\]

CUDA provides a single-precision maximum function:

```cpp
fmaxf(float a, float b);
```

Try completing the expression:

```cpp
float x = input[idx];

output[idx] = fmaxf(________, ________);
```

This formulation eliminates explicit conditional control flow.

Think about two questions:

- Why does this mathematical transformation work?
- Would it still work if \(\alpha=2.0\)?

## Hint 9 — Analyze memory coalescing

Consider a 1D mapping with 256 threads per block.

For Warp 0:

| Memory access | T0 | T1 | T2 | T3 | ... | T31 |
|---|---|---|---|---|---|---|
| Input read | 0 | 1 | 2 | 3 | ... | 31 |
| Output write | 0 | 1 | 2 | 3 | ... | 31 |

Both accesses are contiguous and coalesced for aligned arrays.

Each fully active warp performs:

- 128 bytes of logical global memory reads.
- 128 bytes of logical global memory writes.
- 32 floating-point comparisons or maximum operations.
- Up to 32 floating-point multiplications.

Total logical memory traffic per warp:

\[
128+128=\boxed{256\text{ bytes}}
\]

For the entire array:

\[
\boxed{\text{Memory traffic}=8N\text{ bytes}}
\]

Counting multiplications alone, the arithmetic intensity of an implementation that multiplies every input is:

\[
\frac{1\text{ FLOP}}{8\text{ bytes}}
=0.125\text{ FLOPs/byte}
\]

Compare this with your previous kernels.

| Kernel | Logical bytes per output | Arithmetic intensity |
|---|---:|---:|
| Matrix addition | 12 | 0.083 FLOPs/byte |
| Reverse array | 8 | 0 FLOPs/byte |
| Leaky ReLU | 8 | 0.125 FLOPs/byte* |

\*Counting one multiplication per element and excluding comparisons.

Leaky ReLU is generally a **memory-bandwidth-bound problem** for sufficiently large arrays.

This means reducing arithmetic instructions may have a relatively small performance impact.

## Hint 10 — Optimize using `float4`

Recall how you explored vectorization in your matrix addition and reverse array kernels.

You can apply the same technique here.

```cpp
const float4* input4 =
    reinterpret_cast<const float4*>(input);

float4* output4 =
    reinterpret_cast<float4*>(output);
```

Each `float4` contains four consecutive floating-point numbers.

| Thread | Scalar approach | `float4` approach |
|---|---|---|
| T0 | Element 0 | Elements 0–3 |
| T1 | Element 1 | Elements 4–7 |
| T2 | Element 2 | Elements 8–11 |
| T3 | Element 3 | Elements 12–15 |
| T4 | Element 4 | Elements 16–19 |

Load four elements simultaneously.

```cpp
float4 x = input4[idx];

float4 y;

y.x = fmaxf(________, ________);
y.y = fmaxf(________, ________);
y.z = fmaxf(________, ________);
y.w = fmaxf(________, ________);

output4[idx] = y;
```

Each component requires its own independent activation.

### Handling the fixed launcher

Since you cannot modify `solve()`, the launcher may still create enough threads for \(N\) scalar elements.

Suppose \(N=1024\), with 256 threads per block.

| Block | Thread indices | Scalar version | `float4` version |
|---|---|---|---|
| Block 0 | 0–255 | Active | Active |
| Block 1 | 256–511 | Active | Return |
| Block 2 | 512–767 | Active | Return |
| Block 3 | 768–1023 | Active | Return |

You need to adjust the boundary condition inside the kernel.

```cpp
int num_vectors = N / ____;

if (idx < num_vectors) {
    // Process float4
}
```

### Handling remainder elements

Consider \(N=11\).

\[
[\underbrace{0,1,2,3}_{\text{Vector 0}},
\underbrace{4,5,6,7}_{\text{Vector 1}},
\underbrace{8,9,10}_{\text{Remainder}}]
\]

| Thread | Vector work | Additional scalar work |
|---|---|---|
| T0 | Elements 0–3 | Element 8 |
| T1 | Elements 4–7 | Element 9 |
| T2 | None | Element 10 |
| T3 | None | None |

Think about how to calculate the beginning of the remainder.

```cpp
int tail_start = ____________________;

int tail_idx = tail_start + idx;

if (tail_idx < N) {
    // Process remaining scalar element
}
```

Be careful with early returns. A thread that has no vector work might still need to process a remainder element.

Also consider:

- Are `input` and `output` aligned to 16-byte boundaries?
- What happens when \(N<4\)?
- Does `float4` reduce the total number of bytes transferred?
- Does vectorization increase register pressure?
- How does the fixed launcher affect the potential speedup?

## Recommended progression

| Version | Approach | Learning objective |
|---|---|---|
| V1 | Scalar `if-else` | Activation functions and indexing |
| V2 | Scalar ternary operator | Conditional selection |
| V3 | Scalar `fmaxf()` | Branchless mathematical formulation |
| V4 | `float4` with `fmaxf()` | Vectorized memory instructions |
| V5 | `float4` with scalar remainder handling | Alignment and arbitrary input sizes |

I'd recommend implementing **V1, V2, and V3 first** and benchmarking them before attempting vectorization.

If you have control over test inputs, compare these distributions as well.

| Input distribution | What it tests |
|---|---|
| 100% positive | Uniform positive execution |
| 100% negative | Uniform negative execution |
| Alternating positive and negative | Potential divergence within every warp |
| Random positive and negative | Typical mixed workload |
| First half positive, second half negative | Mostly uniform warps despite mixed data |

Keep `solve()` unchanged throughout.

**Challenge question:** Suppose V1 (`if-else`), V2 (ternary), and V3 (`fmaxf`) all achieve nearly identical execution times, even with randomly distributed positive and negative inputs. How could compiler predication and memory bandwidth limitations independently explain this result?
*/
// __global__ void leaky_relu_kernel(const float* input, float* output, int N) {
//     int idx = blockIdx.x * blockDim.x + threadIdx.x;

//     if(idx >= N){
//         return;
//     }

//     float x = input[idx];

//     if(x > 0){
//         output[idx] = x;
//     }else{
//         output[idx] = 0.01 * x;
//     }
// }


// Method 2: Without Branch Diversion
/*
| \(x\) | \(0.01x\) | Larger value | Expected Leaky ReLU |
|---:|---:|---:|---:|
| -100 | -1.0 | -1.0 | -1.0 |
| -10 | -0.1 | -0.1 | -0.1 |
| -5 | -0.05 | -0.05 | -0.05 |
| -1 | -0.01 | -0.01 | -0.01 |
| 0 | 0 | 0 | 0 |
| 1 | 0.01 | 1 | 1 |
| 5 | 0.05 | 5 | 5 |
| 10 | 0.1 | 10 | 10 |

Notice a pattern?

For positive numbers:
\[x>\alpha x\]

For negative numbers:
\[x<\alpha x\]
*/
__global__ void leaky_relu_kernel(const float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N){
        return;
    }

    float x = input[idx];

    output[idx] = fmaxf(x, 0.01 * x);
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    leaky_relu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    cudaDeviceSynchronize();
}
    
