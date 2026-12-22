#include <cuda_runtime.h>

// Method 1: One thread per output element
/*
:codex-annotation{index="1" id="acdd8cd8-f549-4788-96c8-aa9f6cbcc119"}

## 1. Thread mapping

This kernel uses **one thread per output element**, where each thread computes a dot product between an input window and the entire convolution kernel.

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

Suppose we have:

```cpp
input       = [1, 2, 3, 4, 5, 6, 7, 8];
kernel      = [1, 2, 3];

input_size  = 8;
kernel_size = 3;
output_size = 8 - 3 + 1 = 6;
```

### Thread-to-memory mapping

| Thread | `idx` | Input indices | Kernel indices | Output index |
|---|---:|---|---|---|
| T0 | 0 | 0, 1, 2 | 0, 1, 2 | 0 |
| T1 | 1 | 1, 2, 3 | 0, 1, 2 | 1 |
| T2 | 2 | 2, 3, 4 | 0, 1, 2 | 2 |
| T3 | 3 | 3, 4, 5 | 0, 1, 2 | 3 |
| T4 | 4 | 4, 5, 6 | 0, 1, 2 | 4 |
| T5 | 5 | 5, 6, 7 | 0, 1, 2 | 5 |
| T6–T255 | ≥ 6 | — | — | Return |

## 2. Visualizing the sliding window

Each cell below shows the multiplication performed by a thread at that input position.

| Thread | `input[0]` | `input[1]` | `input[2]` | `input[3]` | `input[4]` | `input[5]` | `input[6]` | `input[7]` | Result |
|---|---|---|---|---|---|---|---|---|---:|
| **T0** | 1×1 | 2×2 | 3×3 | | | | | | **14** |
| **T1** | | 2×1 | 3×2 | 4×3 | | | | | **20** |
| **T2** | | | 3×1 | 4×2 | 5×3 | | | | **26** |
| **T3** | | | | 4×1 | 5×2 | 6×3 | | | **32** |
| **T4** | | | | | 5×1 | 6×2 | 7×3 | | **38** |
| **T5** | | | | | | 6×1 | 7×2 | 8×3 | **44** |

Notice that every successive thread shifts its input window by one element while using the same kernel coefficients.

## 3. Execution across threads at each loop iteration

Consider this portion of your kernel:

```cpp
for (int j = 0; j < kernel_size; j++) {
    sum += input[idx + j] * kernel[j];
}
```

### Iteration 0 — `j = 0`

```cpp
sum += input[idx + 0] * kernel[0];
```

| | T0 | T1 | T2 | T3 | T4 | T5 |
|---|---:|---:|---:|---:|---:|---:|
| Input index | 0 | 1 | 2 | 3 | 4 | 5 |
| Input value | 1 | 2 | 3 | 4 | 5 | 6 |
| Kernel value | 1 | 1 | 1 | 1 | 1 | 1 |
| **Running sum** | **1** | **2** | **3** | **4** | **5** | **6** |

### Iteration 1 — `j = 1`

```cpp
sum += input[idx + 1] * kernel[1];
```

| | T0 | T1 | T2 | T3 | T4 | T5 |
|---|---:|---:|---:|---:|---:|---:|
| Input index | 1 | 2 | 3 | 4 | 5 | 6 |
| Input value | 2 | 3 | 4 | 5 | 6 | 7 |
| Kernel value | 2 | 2 | 2 | 2 | 2 | 2 |
| Previous sum | 1 | 2 | 3 | 4 | 5 | 6 |
| **Running sum** | **5** | **8** | **11** | **14** | **17** | **20** |

### Iteration 2 — `j = 2`

```cpp
sum += input[idx + 2] * kernel[2];
```

| | T0 | T1 | T2 | T3 | T4 | T5 |
|---|---:|---:|---:|---:|---:|---:|
| Input index | 2 | 3 | 4 | 5 | 6 | 7 |
| Input value | 3 | 4 | 5 | 6 | 7 | 8 |
| Kernel value | 3 | 3 | 3 | 3 | 3 | 3 |
| Previous sum | 5 | 8 | 11 | 14 | 17 | 20 |
| **Running sum** | **14** | **20** | **26** | **32** | **38** | **44** |

### Final write

```cpp
output[idx] = sum;
```

| | T0 | T1 | T2 | T3 | T4 | T5 |
|---|---:|---:|---:|---:|---:|---:|
| Output index | 0 | 1 | 2 | 3 | 4 | 5 |
| Output value | 14 | 20 | 26 | 32 | 38 | 44 |

## 4. Grid and block mapping for a larger input

Using your fixed launcher, suppose:

```cpp
input_size      = 1024;
kernel_size     = 5;
threadsPerBlock = 256;
```

\[
output\_size=1024-5+1=1020
\]

\[
blocksPerGrid=\left\lceil\frac{1020}{256}\right\rceil=4
\]

| Block | Global thread indices | Input indices required | Output indices |
|---|---|---|---|
| Block 0 | 0–255 | 0–259 | 0–255 |
| Block 1 | 256–511 | 256–515 | 256–511 |
| Block 2 | 512–767 | 512–771 | 512–767 |
| Block 3 | 768–1023 | 768–1023 | 768–1019 |

### Mapping individual threads across block boundaries

| `blockIdx.x` | `threadIdx.x` | `idx` | Input indices | Output |
|---:|---:|---:|---|---|
| 0 | 0 | 0 | 0–4 | `output[0]` |
| 0 | 1 | 1 | 1–5 | `output[1]` |
| 0 | 254 | 254 | 254–258 | `output[254]` |
| 0 | 255 | 255 | 255–259 | `output[255]` |
| 1 | 0 | 256 | 256–260 | `output[256]` |
| 1 | 1 | 257 | 257–261 | `output[257]` |
| 1 | 255 | 511 | 511–515 | `output[511]` |
| 2 | 0 | 512 | 512–516 | `output[512]` |
| 3 | 251 | 1019 | 1019–1023 | `output[1019]` |
| 3 | 252 | 1020 | — | Return |
| 3 | 253 | 1021 | — | Return |
| 3 | 254 | 1022 | — | Return |
| 3 | 255 | 1023 | — | Return |

Notice that Block 0 and Block 1 both require input elements **256–259**. This overlapping region is commonly called the **halo**.

## 5. Warp-level memory access and coalescing

Consider Warp 0 of Block 0 with `kernel_size = 5`.

### Input reads — `input[idx + j]`

| Iteration | T0 | T1 | T2 | T3 | T4 | ... | T30 | T31 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `j = 0` | 0 | 1 | 2 | 3 | 4 | ... | 30 | 31 |
| `j = 1` | 1 | 2 | 3 | 4 | 5 | ... | 31 | 32 |
| `j = 2` | 2 | 3 | 4 | 5 | 6 | ... | 32 | 33 |
| `j = 3` | 3 | 4 | 5 | 6 | 7 | ... | 33 | 34 |
| `j = 4` | 4 | 5 | 6 | 7 | 8 | ... | 34 | 35 |

- **Horizontally:** Consecutive addresses across threads.
- **Vertically:** Consecutive addresses within a thread.
- **Diagonally:** Repeated input elements across threads and iterations.

### Kernel reads — `kernel[j]`

| Iteration | T0 | T1 | T2 | T3 | T4 | ... | T30 | T31 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `j = 0` | 0 | 0 | 0 | 0 | 0 | ... | 0 | 0 |
| `j = 1` | 1 | 1 | 1 | 1 | 1 | ... | 1 | 1 |
| `j = 2` | 2 | 2 | 2 | 2 | 2 | ... | 2 | 2 |
| `j = 3` | 3 | 3 | 3 | 3 | 3 | ... | 3 | 3 |
| `j = 4` | 4 | 4 | 4 | 4 | 4 | ... | 4 | 4 |

All threads access the same kernel address at each iteration.

## 6. Summary

| Property | Input | Kernel | Output |
|---|---|---|---|
| Index expression | `idx + j` | `j` | `idx` |
| Stride across neighboring threads | 1 | 0 | 1 |
| Stride across loop iterations | 1 | 1 | — |
| Access pattern | Contiguous | Same address | Contiguous |
| Data reuse across threads | Yes | Yes | No |
| Accesses per active thread | K reads | K reads | 1 write |

**The key observation for optimization** is that although input reads are coalesced, neighboring threads repeatedly access overlapping input elements. This creates an opportunity to use shared memory to explicitly reuse input data.
*/
__global__ void convolution_1d_kernel(const float* input, const float* kernel, float* output,
                                      int input_size, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int output_size = input_size - kernel_size + 1;

    if(idx >= output_size){
        return;
    }        

    float sum = 0.0f;

    for(int j = 0; j < kernel_size; j++){
        sum += input[idx + j] * kernel[j];
    }

    output[idx] = sum;
}


// Other Approaches
/*
| Version | Approach | Learning objective |
|---|---|---|
| V1 | Naive global memory | Sliding window indexing |
| V2 | Shared memory input | Cooperative loading and halos |
| V3 | Shared input and filter | Data reuse |
| V4 | Multiple accumulators and loop unrolling | Instruction-level parallelism |
*/




// input, kernel, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, const float* kernel, float* output, int input_size,
                      int kernel_size) {
    int output_size = input_size - kernel_size + 1;
    int threadsPerBlock = 256;
    int blocksPerGrid = (output_size + threadsPerBlock - 1) / threadsPerBlock;

    convolution_1d_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, kernel, output, input_size,
                                                              kernel_size);
    cudaDeviceSynchronize();
}
