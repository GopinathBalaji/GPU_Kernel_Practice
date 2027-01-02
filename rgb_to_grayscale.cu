#include <cuda_runtime.h>


// Method 1: One thread per output pixel
/*
For [RGB to Grayscale](https://leetgpu.com/challenges/rgb-to-grayscale), start with **one thread per pixel**. Each thread reads three consecutive color values and writes one grayscale value.

The input is a flattened array of `float` values in RGB order. You can modify the kernel and launch configuration while preserving the `solve()` signature. The challenge page wasn’t directly readable through search, so the layout and coefficients below come from a published description of it. [Agicy's Blog](https://blog.agicy.cn/techniques/leetgpu/challenges/easy/66_rgb_to_grayscale.html?utm_source=chatgpt.com)

## Hint 1 — Understand the operation

Each pixel has three components: red \(R\), green \(G\), and blue \(B\). The grayscale value is their weighted sum:

\[
\text{gray} = 0.299R + 0.587G + 0.114B
\]

For a pixel with:

```text
R = 100.0, G = 150.0, B = 200.0
```

try substituting each value into the formula. Which channel contributes the most?

Also consider a pixel where `R == G == B`. What should the grayscale value be, given that the three coefficients sum to 1?

## Hint 2 — Understand the input layout

The channels for each pixel are stored together:

```text
input = [R0, G0, B0, R1, G1, B1, R2, G2, B2, ...]
```

There is one output value per pixel:

```text
output = [gray0, gray1, gray2, ...]
```

| Pixel index | Red index | Green index | Blue index | Output index |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1 | 2 | 0 |
| 1 | 3 | 4 | 5 | 1 |
| 2 | 6 | 7 | 8 | 2 |
| 3 | 9 | 10 | 11 | 3 |

For pixel `p`, complete the mapping:

```cpp
int base = ____ * p;

float r = input[base + ____];
float g = input[base + ____];
float b = input[base + ____];
```

How many input floats and output floats are needed for an image with `width * height` pixels?

## Hint 3 — Map threads to pixels

Start with a 1D grid and use the global thread index as the pixel index:

```cpp
int pixel = blockIdx.x * blockDim.x + threadIdx.x;
```

| Thread | Reads | Writes |
| --- | --- | --- |
| T0 | `input[0]`, `input[1]`, `input[2]` | `output[0]` |
| T1 | `input[3]`, `input[4]`, `input[5]` | `output[1]` |
| T2 | `input[6]`, `input[7]`, `input[8]` | `output[2]` |

The total number of pixels is:

```cpp
int totalPixels = width * height;
```

Complete the guard for threads in a partially filled final block:

```cpp
if (pixel >= ____) {
    return;
}
```

The bound is expressed in **pixels**. Why would using the number of input floats as the bound lead to invalid accesses?

## Hint 4 — Complete the kernel skeleton

```cpp
__global__ void grayscale_kernel(
    const float* input,
    float* output,
    int totalPixels
) {
    int pixel = ____________________;

    if (____________________) {
        return;
    }

    int base = ____________________;

    float r = input[____________________];
    float g = input[____________________];
    float b = input[____________________];

    float gray = ____________________;

    output[____________________] = gray;
}
```

Keep the coefficients as floating-point constants, such as `0.299f`. The output is a float, so the calculation does not require converting the result to an integer.

## Hint 5 — Examine memory access

For consecutive threads, look at each channel load separately:

| Access | T0 | T1 | T2 | T3 | … |
| --- | ---: | ---: | ---: | ---: | --- |
| Red index | 0 | 3 | 6 | 9 | … |
| Green index | 1 | 4 | 7 | 10 | … |
| Blue index | 2 | 5 | 8 | 11 | … |
| Output index | 0 | 1 | 2 | 3 | … |

Each individual channel load has a stride of three floats across threads; the output stores are consecutive. The three channel loads also touch overlapping cache regions, so the total memory cost cannot be determined from the stride alone.

Ask yourself:

- Does any output need a neighboring pixel?
- Would shared memory avoid a repeated pixel read?
- Do threads need to synchronize?

A `float3` can make the code look like it loads one pixel at a time, but it does **not** guarantee a single wide memory instruction. Measure and inspect generated code before assuming it improves performance.

## Hint 6 — Experiment with the launch configuration

Keep the `solve()` signature unchanged, but calculate blocks from the **number of pixels**. Start with 256 threads per block and use ceiling division.

| Version | Threads per block | Purpose |
| --- | ---: | --- |
| V1 | 256 | Establish a baseline |
| V2 | 128 | Compare smaller blocks |
| V3 | 512 | Compare larger blocks |

For each version, keep the bounds check and benchmark the result.

The published description lists a performance test at `width = 2048`, `height = 2048`. That is enough work for memory access and throughput to matter, though the best configuration depends on the GPU. [Agicy's Blog](https://blog.agicy.cn/techniques/leetgpu/challenges/easy/66_rgb_to_grayscale.html?utm_source=chatgpt.com)

## Hint 7 — Try several pixels per thread

You can reuse the striped mapping from GEGLU. For four pixels per thread:

```cpp
int tileStart = blockIdx.x * blockDim.x * 4;
int first = tileStart + threadIdx.x;

// Pixel indices for this thread:
// first
// first + blockDim.x
// first + 2 * blockDim.x
// first + 3 * blockDim.x
```

For a small block of four threads:

| Thread | Stripe 0 | Stripe 1 | Stripe 2 | Stripe 3 |
| --- | ---: | ---: | ---: | ---: |
| T0 | 0 | 4 | 8 | 12 |
| T1 | 1 | 5 | 9 | 13 |
| T2 | 2 | 6 | 10 | 14 |
| T3 | 3 | 7 | 11 | 15 |

For each valid pixel index, calculate its RGB base independently. Check each index against `totalPixels`, and calculate the block count from `threadsPerBlock * pixelsPerThread`.

Compare 1, 2, and 4 pixels per thread. Fewer blocks may help, but fewer active threads can also reduce parallelism.

## Hint 8 — Test the layout

| Input pixels | What to check |
| --- | --- |
| `(0, 0, 0)` | Black produces zero |
| `(255, 255, 255)` | White produces approximately 255 |
| `(255, 0, 0)` | Only the red coefficient contributes |
| `(0, 255, 0)` and `(0, 0, 255)` | Green and blue coefficients aren’t swapped |
| `(100, 150, 200)` | All three channels contribute |
| An image with 257 pixels | The last partial block is processed |

**Challenge question:** If the input starts `[255, 0, 0, 0, 255, 0]`, what goes wrong if the second thread uses `base = pixel` instead of `base = 3 * pixel`?
*/
__global__ void rgb_to_grayscale_kernel(const float* input, float* output, int width, int height) {
    int pixel = blockIdx.x * blockDim.x + threadIdx.x;

    int totalPixels = width * height;

    if(pixel >= totalPixels){
        return;
    }

    int base = 3 * pixel;

    float r = input[base + 0];
    float g = input[base + 1];
    float b = input[base + 2];

    float gray = 0.299 * r + 0.587 * g + 0.114 * b;

    output[pixel] = gray; 
}



// input, output are device pointers
extern "C" void solve(const float* input, float* output, int width, int height) {
    int total_pixels = width * height;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total_pixels + threadsPerBlock - 1) / threadsPerBlock;

    rgb_to_grayscale_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, width, height);
    cudaDeviceSynchronize();
}
