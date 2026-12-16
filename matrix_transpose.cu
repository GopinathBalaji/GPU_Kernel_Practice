#include <cuda_runtime.h>

// Method 1: Grid-stride method (VERY SLOW)
/*
The key to understanding grid-stride mapping for matrix transpose is separating **which element a thread processes** from **where it writes that element**.

Let's walk through an example.

## 1. Input and output matrices

Suppose `rows = 3` and `cols = 4`.

\[
\text{Input} =
\begin{bmatrix}
1 & 2 & 3 & 4\\
5 & 6 & 7 & 8\\
9 & 10 & 11 & 12
\end{bmatrix}
\]

\[
\text{Output} =
\begin{bmatrix}
1 & 5 & 9\\
2 & 6 & 10\\
3 & 7 & 11\\
4 & 8 & 12
\end{bmatrix}
\]

Both matrices contain 12 elements.

## 2. Launch configuration

For simplicity, let's launch only four threads.

```cpp
int threadsPerBlock = 2;
int blocksPerGrid = 2;
```

Inside the kernel:

```cpp
int tid = blockIdx.x * blockDim.x + threadIdx.x;
int stride = blockDim.x * gridDim.x;
```

| blockIdx.x | threadIdx.x | tid | stride |
|---|---|---|---|
| 0 | 0 | 0 | 4 |
| 0 | 1 | 1 | 4 |
| 1 | 0 | 2 | 4 |
| 1 | 1 | 3 | 4 |

## 3. Map threads to input elements

Using your familiar grid-stride loop:

```cpp
for (int i = tid; i < rows * cols; i += stride)
```

Each thread processes the following input indices.

| Thread | Iteration 1 | Iteration 2 | Iteration 3 |
|---|---|---|---|
| 🔴 T0 | 0 | 4 | 8 |
| 🟢 T1 | 1 | 5 | 9 |
| 🔵 T2 | 2 | 6 | 10 |
| 🟠 T3 | 3 | 7 | 11 |

Visualizing thread ownership on the **input matrix**:

| | Col 0 | Col 1 | Col 2 | Col 3 |
|---|---|---|---|---|
| Row 0 | 🔴 1 | 🟢 2 | 🔵 3 | 🟠 4 |
| Row 1 | 🔴 5 | 🟢 6 | 🔵 7 | 🟠 8 |
| Row 2 | 🔴 9 | 🟢 10 | 🔵 11 | 🟠 12 |

Each thread happens to process an entire column here because `stride == cols`. This won't always be the case.

## 4. Convert the input index into coordinates

For every iteration, calculate:

```cpp
int row = i / cols;
int col = i % cols;
```

Let's follow 🟢 **Thread 1** throughout its execution.

| Iteration | `i` | `row = i / 4` | `col = i % 4` | Value |
|---|---|---|---|---|
| 1 | 1 | 0 | 1 | 2 |
| 2 | 5 | 1 | 1 | 6 |
| 3 | 9 | 2 | 1 | 10 |

## 5. Map coordinates to the output matrix

The transpose operation swaps row and column coordinates.

```cpp
int input_idx  = row * cols + col;
int output_idx = col * rows + row;
```

Notice that we multiply by `rows` in the output because the transposed matrix has `rows` columns.

Following Thread 1 again:

| Input index | Input coordinate | Output coordinate | Output index | Value |
|---|---|---|---|---|
| 1 | (0, 1) | (1, 0) | 3 | 2 |
| 5 | (1, 1) | (1, 1) | 4 | 6 |
| 9 | (2, 1) | (1, 2) | 5 | 10 |

## 6. Complete thread mapping

Here's how all four threads read and write during execution.

| Thread | Input indices | Output indices |
|---|---|---|
| 🔴 T0 | 0, 4, 8 | 0, 1, 2 |
| 🟢 T1 | 1, 5, 9 | 3, 4, 5 |
| 🔵 T2 | 2, 6, 10 | 6, 7, 8 |
| 🟠 T3 | 3, 7, 11 | 9, 10, 11 |

Visualizing thread ownership on the **output matrix**:

| | Col 0 | Col 1 | Col 2 |
|---|---|---|---|
| Row 0 | 🔴 1 | 🔴 5 | 🔴 9 |
| Row 1 | 🟢 2 | 🟢 6 | 🟢 10 |
| Row 2 | 🔵 3 | 🔵 7 | 🔵 11 |
| Row 3 | 🟠 4 | 🟠 8 | 🟠 12 |

## 7. Putting it together

```cpp
int tid = blockIdx.x * blockDim.x + threadIdx.x;
int stride = blockDim.x * gridDim.x;

for (int i = tid; i < rows * cols; i += stride) {

    // Convert 1D index to 2D coordinates
    int row = i / cols;
    int col = i % cols;

    // Convert transposed coordinates to 1D index
    int output_idx = col * rows + row;

    output[output_idx] = input[i];
}
```

## 8. Where is the performance bottleneck?

Look at what neighboring threads do during the first iteration.

| Thread | Read index | Write index |
|---|---|---|
| T0 | 0 | 0 |
| T1 | 1 | 3 |
| T2 | 2 | 6 |
| T3 | 3 | 9 |

- **Reads:** Consecutive memory addresses → coalesced access.
- **Writes:** Strided memory addresses → potentially inefficient memory access.

For a `1024 × 1024` matrix, neighboring threads within an input row would write 1024 floats (4096 bytes) apart.

This is why **shared memory tiling** becomes particularly useful for matrix transpose. It allows neighboring threads to perform consecutive global memory reads and consecutive global memory writes.

# ############################################################################################
Consider a 1024 × 1024 matrix.

Your current implementation does this:
int row = i / cols;
int col = i % cols;

output[col * rows + row] = input[i];

Look at how neighboring threads within a warp access global memory.
Thread	Read index	Write index
T0	0	0
T1	1	1024
T2	2	2048
T3	3	3072
T4	4	4096


- 🟢 Reads are coalesced. Neighboring threads access consecutive addresses.
- 🔴 Writes are uncoalesced. Neighboring threads write 4,096 bytes apart.
This results in many more memory transactions. Additionally, integer division and modulo introduce computational overhead.
*/
// __global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
//     int tid = blockIdx.x * blockDim.x + threadIdx.x;
//     int stride = blockDim.x * gridDim.x;

//     int numElements = rows * cols;

//     for(int i = tid; i < numElements; i += stride){
//         int row = i / cols;
//         int col = i % cols;

//         int output_idx = col * rows + row;

//         output[output_idx] = input[i];
//     }
// }


// Other Optimizations
/*
| Approach | Concept to learn |
|---|---|
| 1D grid-stride | Flattened matrix indexing |
| 2D thread blocks | Native 2D indexing with `threadIdx.x` and `threadIdx.y` |
| Shared memory tiling | Coalesced reads and writes, bank conflicts |
*/

// Method 2: 2D Shared Memory Tiling
/*
With your current launch configuration, you can implement **shared memory tiling using a `16 × 16` tile** without changing your `solve()` function.

Unlike the previous `32 × 8` configuration, each thread will handle exactly one element of a full tile, so you don't need a loop.

## Hint 1 — Understand your thread configuration

```cpp
dim3 threadsPerBlock(16, 16);
```

This gives you:

- 256 threads per block.
- 256 elements per tile.
- One element per thread.
- One block per tile.

For example, a `32 × 32` matrix would be divided into four tiles.

| | Columns 0–15 | Columns 16–31 |
|---|---|---|
| **Rows 0–15** | Block (0,0) | Block (1,0) |
| **Rows 16–31** | Block (0,1) | Block (1,1) |

## Hint 2 — Declare shared memory

```cpp
__shared__ float tile[16][17];
```

The extra column provides padding to reduce shared memory bank conflicts. You still process only `16 × 16` elements.

## Hint 3 — Calculate global input coordinates

You're now working with two dimensions.

```cpp
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;
```

Remember:

- `x` represents the column.
- `y` represents the row.
- `threadIdx.x` represents the local column within the tile.
- `threadIdx.y` represents the local row within the tile.

## Hint 4 — Load input into shared memory

Use the global coordinates to access the input and local coordinates to access shared memory.

```cpp
if (x < cols && y < rows) {
    tile[threadIdx.y][threadIdx.x] = input[____];
}
```

Recall the row-major indexing formula:

\[
\text{index} = \text{row} \times \text{width} + \text{column}
\]

## Hint 5 — Synchronize threads

```cpp
__syncthreads();
```

This ensures every thread has finished loading its element before other threads attempt to read it.

**Important:** Place this outside the `if` condition so every thread in the block reaches it.

## Hint 6 — Transpose the block coordinates

There are two levels of transposition happening:

1. Transpose the positions of the tiles.
2. Transpose the elements within each tile.

For the first level, imagine a larger matrix divided into tiles.

\[
\text{Input} =
\begin{bmatrix}
A & B & C\\
D & E & F
\end{bmatrix}
\quad\longrightarrow\quad
\text{Output} =
\begin{bmatrix}
A^T & D^T\\
B^T & E^T\\
C^T & F^T
\end{bmatrix}
\]

To accomplish this, swap the block indices.

```cpp
int out_x = blockIdx.__ * blockDim.x + threadIdx.x;
int out_y = blockIdx.__ * blockDim.y + threadIdx.y;
```

Keep the thread indices unchanged here.

## Hint 7 — Transpose the elements within the tile

You originally loaded shared memory using:

```cpp
tile[threadIdx.y][threadIdx.x]
```

How would you access the transposed element?

```cpp
tile[threadIdx.__][threadIdx.__]
```

Think about swapping rows and columns.

## Hint 8 — Complete your kernel

Here's your kernel with the important parts left for you to complete.

```cpp
__global__ void matrix_transpose_kernel(
    const float* input, float* output, int rows, int cols) {

    __shared__ float tile[16][17];

    // Step 1: Calculate input coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Step 2: Load into shared memory
    if (x < cols && y < rows) {
        tile[threadIdx.y][threadIdx.x] = input[____];
    }

    // Step 3: Synchronize
    __syncthreads();

    // Step 4: Transpose block coordinates
    int out_x = blockIdx.__ * blockDim.x + threadIdx.x;
    int out_y = blockIdx.__ * blockDim.y + threadIdx.y;

    // Step 5: Write transposed tile to global memory
    if (out_x < ____ && out_y < ____) {
        output[____] = tile[threadIdx.__][threadIdx.__];
    }
}
```

## Hint 9 — Remember the output dimensions

Use this table to figure out your remaining blanks.

| Property | Input | Output |
|---|---|---|
| Width | `cols` | `rows` |
| Height | `rows` | `cols` |
| Column coordinate | `x` | `out_x` |
| Row coordinate | `y` | `out_y` |
| Block X coordinate | `blockIdx.x` | `blockIdx.y` |
| Block Y coordinate | `blockIdx.y` | `blockIdx.x` |

**The most important concept to understand** is why we swap the block indices when calculating global output coordinates, but swap the thread indices when reading shared memory. Both swaps are necessary to transpose the entire matrix while maintaining efficient global memory access.
*/
__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    __shared__ float tile[16][17];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < cols && y < rows){
        tile[threadIdx.y][threadIdx.x] = input[y * cols + x];
    }

    __syncthreads();

    int out_x = blockIdx.y * blockDim.x + threadIdx.x;
    int out_y = blockIdx.x * blockDim.y + threadIdx.y;

    if(out_x < rows && out_y < cols){
        output[out_y * rows + out_x] = tile[threadIdx.x][threadIdx.y];
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
