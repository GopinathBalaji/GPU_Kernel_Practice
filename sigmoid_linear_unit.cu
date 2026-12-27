#include <cuda_runtime.h>

// Method 1: Numerically stable SiLU
/*
For the numerically stable version, the key idea is to choose an exponential whose argument is **never positive**. That prevents the exponential from growing too large.

## Hint 1 — Split by the sign of `x`

For nonnegative inputs, the usual sigmoid expression works well:

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

If \(x \geq 0\), what range of values can \(-x\) take? Can \(e^{-x}\) overflow?

For negative inputs, use the equivalent expression from the earlier hint:

\[
\sigma(x)=\frac{e^x}{1+e^x}
\]

If \(x<0\), can \(e^x\) overflow?

## Hint 2 — Reuse the exponential

For the negative branch, calculate \(e^x\) once and store it in a local variable:

```cpp
float exp_x = expf(____);
```

Then use that value in both the numerator and denominator:

```cpp
float sigmoid = ____ / (1.0f + ____);
```

Finally, recall that SiLU is \(x \cdot \sigma(x)\).

## Hint 3 — Fill in the branches

You can keep your existing thread index, boundary check, kernel signature, and `solve()` launcher. Focus on the calculation after loading `x`:

```cpp
float x = input[idx];
float result;

if (x >= 0.0f) {
    float sigmoid = 1.0f / (1.0f + expf(____));
    result = ____;
} else {
    float exp_x = expf(____);
    float sigmoid = ____ / (1.0f + ____);
    result = ____;
}

output[idx] = result;
```

## Hint 4 — Trace the extreme cases

| Input | Branch | Exponential | Expected behavior |
|---:|---|---|---|
| `100.0f` | Nonnegative | \(e^{-100}\) | Result is close to `100.0f` |
| `0.0f` | Nonnegative | \(e^0\) | Result is `0.0f` |
| `-100.0f` | Negative | \(e^{-100}\) | Result is very close to zero, on the negative side |

At `-100.0f`, the intermediate may be a *subnormal* float. Depending on GPU settings, subnormal values may be flushed to zero, so compare against the challenge’s tolerance.

**Challenge question:** If neighboring threads in a warp have different signs, what might the `if` statement mean for execution? Does the improved numerical behavior matter for the challenge’s allowed error?
*/
__global__ void silu_kernel(const float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N){
        return;
    }

    float x = input[idx];

    float result;

    if(x >= 0.0f){
        float sigmoid = 1.0f / (1.0f + expf(-x));
        result = x * sigmoid;
    }else{
        float exp_x = expf(x);
        float sigmoid = exp_x / (1.0f + exp_x);
        result = x * sigmoid;
    }
    
    output[idx] = result;
}


// Method 2: Grid-stride loop for numerically stable SiLU
/*
Suppose the grid has 2 blocks of 256 threads, giving a stride of 512.

| Thread | First iteration | Second iteration | Third iteration |
|---|---:|---:|---:|
| Block 0, thread 0 | 0 | 512 | 1024 |
| Block 0, thread 1 | 1 | 513 | 1025 |
| Block 0, thread 2 | 2 | 514 | 1026 |
| … | … | … | … |
| Block 1, thread 255 | 511 | 1023 | 1535 |

At each iteration, adjacent threads access adjacent elements. The loop condition prevents accesses beyond N.

If blocksNeeded <= maxBlocks, the grid has enough threads to cover the input in one iteration. For larger inputs, threads can execute multiple iterations.
*/ 
// #include <cuda_runtime.h>
// #include <stdint.h>

// __device__ __forceinline__ float silu(float x) {
//     if (x >= 0.0f) {
//         return x / (1.0f + expf(-x));
//     }

//     float exp_x = expf(x);
//     return x * (exp_x / (1.0f + exp_x));
// }

// __global__ void silu_kernel(
//     const float* input,
//     float* output,
//     int N
// ) {
//     int idx = blockIdx.x * blockDim.x + threadIdx.x;
//     int stride = blockDim.x * gridDim.x;

//     for (int i = idx; i < N; i += stride) {
//         output[i] = silu(input[i]);
//     }
// }

// extern "C" void solve(const float* input, float* output, int N) {
//     int threadsPerBlock = 256;
//     int blocksNeeded = (N + threadsPerBlock - 1) / threadsPerBlock;

//     // Starting point for benchmarking, not a universally optimal cap.
//     int maxBlocks = 128;
//     int blocksPerGrid = (blocksNeeded < maxBlocks)
//         ? blocksNeeded
//         : maxBlocks;

//     silu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
//     cudaDeviceSynchronize();
// }






// Method 3: Vectorized reads using float4
/*
Here, each active vector thread loads four consecutive floats, computes four independent SiLU values, and stores the four results.

For N = 11, two complete vectors cover elements 0–7. The first three threads also handle the tail.

| Thread | Vector work | Tail work |
|---|---|---|
| T0 | Elements 0–3 | Element 8 |
| T1 | Elements 4–7 | Element 9 |
| T2 | None | Element 10 |
| T3 and above | None | None |

The vector and tail ranges do not overlap. A thread can perform both kinds of work, so the kernel does not return after the vector check.

This launcher creates enough threads for the scalar fallback. Consequently, many threads do no work when both pointers are aligned. You can later experiment with a smaller vector-oriented launch, but it must still cover the scalar fallback.
*/
// #include <cuda_runtime.h>
// #include <stdint.h>

// __device__ __forceinline__ float silu(float x) {
//     if (x >= 0.0f) {
//         return x / (1.0f + expf(-x));
//     }

//     float exp_x = expf(x);
//     return x * (exp_x / (1.0f + exp_x));
// }

// __global__ void silu_kernel(
//     const float* input,
//     float* output,
//     int N
// ) {
//     int idx = blockIdx.x * blockDim.x + threadIdx.x;

//     bool aligned =
//         (reinterpret_cast<uintptr_t>(input) % alignof(float4) == 0) &&
//         (reinterpret_cast<uintptr_t>(output) % alignof(float4) == 0);

//     if (!aligned) {
//         // Scalar fallback. The launcher provides enough threads for N elements.
//         if (idx < N) {
//             output[idx] = silu(input[idx]);
//         }
//         return;
//     }

//     int numVectors = N / 4;

//     if (idx < numVectors) {
//         const float4* input4 = reinterpret_cast<const float4*>(input);
//         float4* output4 = reinterpret_cast<float4*>(output);

//         float4 x = input4[idx];
//         float4 y;

//         y.x = silu(x.x);
//         y.y = silu(x.y);
//         y.z = silu(x.z);
//         y.w = silu(x.w);

//         output4[idx] = y;
//     }

//     // The first N % 4 threads handle the remaining elements.
//     int tailStart = numVectors * 4;
//     int tailIdx = tailStart + idx;

//     if (tailIdx < N) {
//         output[tailIdx] = silu(input[tailIdx]);
//     }
// }

// extern "C" void solve(const float* input, float* output, int N) {
//     int threadsPerBlock = 256;

//     // Launching for N scalar elements also covers the unaligned fallback.
//     int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

//     silu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
//     cudaDeviceSynchronize();
// }



// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    silu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    cudaDeviceSynchronize();
}
