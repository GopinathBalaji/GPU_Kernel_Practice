#include <cuda_runtime.h>

// Method 1: Simple Kernel
/*
Let's walk through the thread mapping of your **corrected matrix multiplication kernel** using a concrete example.

```cpp
__global__ void matrix_multiplication_kernel(
    const float* A, const float* B, float* C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= K) {
        return;
    }

    float sum = 0.0f;

    for (int p = 0; p < N; p++) {
        sum += A[row * N + p] * B[p * K + col];
    }

    C[row * K + col] = sum;
}
```

# 1. Grid and block organization

Suppose:

```cpp
M = 32;
N = 64;
K = 48;
```

| Matrix | Dimensions | Elements |
|---|---|---:|
| A | 32 × 64 | 2,048 |
| B | 64 × 48 | 3,072 |
| C | 32 × 48 | 1,536 |

Your launch configuration:

```cpp
dim3 threadsPerBlock(16, 16);

dim3 blocksPerGrid(
    (K + 15) / 16,
    (M + 15) / 16
);
```

This produces:

| Property | Value |
|---|---:|
| Grid dimensions | 3 × 2 |
| Block dimensions | 16 × 16 |
| Threads per block | 256 |
| Warps per block | 8 |
| Total blocks | 6 |
| Total threads | 1,536 |

# 2. Block mapping to the output matrix

Each block is responsible for computing a **16 × 16 tile of C**.

| Output matrix C | Columns 0–15 | Columns 16–31 | Columns 32–47 |
|---|---|---|---|
| **Rows 0–15** | Block (0,0) | Block (1,0) | Block (2,0) |
| **Rows 16–31** | Block (0,1) | Block (1,1) | Block (2,1) |

For example:

- Block `(0,0)` computes the top-left tile.
- Block `(2,0)` computes the top-right tile.
- Block `(1,1)` computes the bottom-middle tile.

Each block independently computes 256 output elements.

# 3. Thread mapping inside a block

```cpp
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
```

Mathematically:

\[
\boxed{row=16b_y+t_y}
\]

\[
\boxed{col=16b_x+t_x}
\]

Consider **Block (1,0)**.

Its starting coordinates are:

- Starting row = \(0\times16=0\)
- Starting column = \(1\times16=16\)

The following table shows the output elements assigned to individual threads.

| `threadIdx.y` ↓ / `threadIdx.x` → | 0 | 1 | 2 | ... | 15 |
|---:|---|---|---|---|---|
| **0** | C[0,16] | C[0,17] | C[0,18] | ... | C[0,31] |
| **1** | C[1,16] | C[1,17] | C[1,18] | ... | C[1,31] |
| **2** | C[2,16] | C[2,17] | C[2,18] | ... | C[2,31] |
| **3** | C[3,16] | C[3,17] | C[3,18] | ... | C[3,31] |
| **...** | ... | ... | ... | ... | ... |
| **15** | C[15,16] | C[15,17] | C[15,18] | ... | C[15,31] |

Every thread has a unique output coordinate.

# 4. Follow a single thread through execution

Suppose we select the following thread:

```cpp
blockIdx.x = 1;
blockIdx.y = 1;

threadIdx.x = 3;
threadIdx.y = 5;
```

### Step 1 — Calculate global coordinates

```cpp
row = 1 * 16 + 5;  // 21
col = 1 * 16 + 3;  // 19
```

This thread is responsible for computing:

\[
C[21][19]
\]

### Step 2 — Identify the required input elements

The thread needs:

- The entire 21st zero-indexed row of A.
- The entire 19th zero-indexed column of B.

```mermaid
flowchart LR
    A["A row 21<br/>64 elements"] --> D["Thread (3,5)<br/>Dot product"]
    B["B column 19<br/>64 elements"] --> D
    D --> C["C[21][19]"]
```

### Step 3 — Compute the dot product

```cpp
for (int p = 0; p < 64; p++) {
    sum += A[21 * 64 + p] * B[p * 48 + 19];
}
```

| `p` | A element | A flat index | B element | B flat index |
|---:|---|---:|---|---:|
| 0 | A[21,0] | 1344 | B[0,19] | 19 |
| 1 | A[21,1] | 1345 | B[1,19] | 67 |
| 2 | A[21,2] | 1346 | B[2,19] | 115 |
| 3 | A[21,3] | 1347 | B[3,19] | 163 |
| 4 | A[21,4] | 1348 | B[4,19] | 211 |
| ... | ... | ... | ... | ... |
| 63 | A[21,63] | 1407 | B[63,19] | 3043 |

Notice the memory access strides within this thread:

- A increases by **1**.
- B increases by **48** (`K`).
- `sum` is accumulated locally.

### Step 4 — Write the result

```cpp
C[21 * 48 + 19] = sum;
```

Which is:

```cpp
C[1027] = sum;
```

This thread completes 64 multiplications and accumulations and writes one output element.

# 5. Visualizing multiple threads together

Let's use smaller matrices to visualize the computation.

Suppose:

```cpp
M = 4;
N = 4;
K = 4;
```

With a `4 × 4` thread block for illustration:

\[
A=
\begin{bmatrix}
a_{00}&a_{01}&a_{02}&a_{03}\\
a_{10}&a_{11}&a_{12}&a_{13}\\
a_{20}&a_{21}&a_{22}&a_{23}\\
a_{30}&a_{31}&a_{32}&a_{33}
\end{bmatrix}
\]

\[
B=
\begin{bmatrix}
b_{00}&b_{01}&b_{02}&b_{03}\\
b_{10}&b_{11}&b_{12}&b_{13}\\
b_{20}&b_{21}&b_{22}&b_{23}\\
b_{30}&b_{31}&b_{32}&b_{33}
\end{bmatrix}
\]

Each output element is assigned to a thread. Here, \(T_{rc}\) denotes the thread responsible for output row \(r\), column \(c\).

\[
C=
\begin{bmatrix}
T_{00}&T_{01}&T_{02}&T_{03}\\
T_{10}&T_{11}&T_{12}&T_{13}\\
T_{20}&T_{21}&T_{22}&T_{23}\\
T_{30}&T_{31}&T_{32}&T_{33}
\end{bmatrix}
\]

## Iteration `p = 0`

Every thread reads from column 0 of A and row 0 of B.

\[
A=
\begin{bmatrix}
\mathbf{a_{00}}&a_{01}&a_{02}&a_{03}\\
\mathbf{a_{10}}&a_{11}&a_{12}&a_{13}\\
\mathbf{a_{20}}&a_{21}&a_{22}&a_{23}\\
\mathbf{a_{30}}&a_{31}&a_{32}&a_{33}
\end{bmatrix}
\]

\[
B=
\begin{bmatrix}
\mathbf{b_{00}}&\mathbf{b_{01}}&\mathbf{b_{02}}&\mathbf{b_{03}}\\
b_{10}&b_{11}&b_{12}&b_{13}\\
b_{20}&b_{21}&b_{22}&b_{23}\\
b_{30}&b_{31}&b_{32}&b_{33}
\end{bmatrix}
\]

The threads perform the following multiplications simultaneously within a warp:

| | T col 0 | T col 1 | T col 2 | T col 3 |
|---|---|---|---|---|
| **T row 0** | \(a_{00}b_{00}\) | \(a_{00}b_{01}\) | \(a_{00}b_{02}\) | \(a_{00}b_{03}\) |
| **T row 1** | \(a_{10}b_{00}\) | \(a_{10}b_{01}\) | \(a_{10}b_{02}\) | \(a_{10}b_{03}\) |
| **T row 2** | \(a_{20}b_{00}\) | \(a_{20}b_{01}\) | \(a_{20}b_{02}\) | \(a_{20}b_{03}\) |
| **T row 3** | \(a_{30}b_{00}\) | \(a_{30}b_{01}\) | \(a_{30}b_{02}\) | \(a_{30}b_{03}\) |

## Iteration `p = 1`

Every thread moves to column 1 of A and row 1 of B.

| | T col 0 | T col 1 | T col 2 | T col 3 |
|---|---|---|---|---|
| **T row 0** | \(a_{01}b_{10}\) | \(a_{01}b_{11}\) | \(a_{01}b_{12}\) | \(a_{01}b_{13}\) |
| **T row 1** | \(a_{11}b_{10}\) | \(a_{11}b_{11}\) | \(a_{11}b_{12}\) | \(a_{11}b_{13}\) |
| **T row 2** | \(a_{21}b_{10}\) | \(a_{21}b_{11}\) | \(a_{21}b_{12}\) | \(a_{21}b_{13}\) |
| **T row 3** | \(a_{31}b_{10}\) | \(a_{31}b_{11}\) | \(a_{31}b_{12}\) | \(a_{31}b_{13}\) |

Each thread adds the result to its own running sum.

This continues until `p = 3`.

Notice that **the thread's output coordinates never change throughout the loop. Only the input coordinates change.**

# 6. Warp mapping inside a 16 × 16 block

CUDA linearizes threads within your block using:

```cpp
int linear_tid = threadIdx.y * blockDim.x + threadIdx.x;

int warp_id = linear_tid / 32;
int lane_id = linear_tid % 32;
```

Since your block width is 16, each warp covers exactly two rows.

| Warp | Linear thread IDs | `threadIdx.y` | `threadIdx.x` |
|---|---|---|---|
| Warp 0 | 0–31 | 0, 1 | 0–15 |
| Warp 1 | 32–63 | 2, 3 | 0–15 |
| Warp 2 | 64–95 | 4, 5 | 0–15 |
| Warp 3 | 96–127 | 6, 7 | 0–15 |
| Warp 4 | 128–159 | 8, 9 | 0–15 |
| Warp 5 | 160–191 | 10, 11 | 0–15 |
| Warp 6 | 192–223 | 12, 13 | 0–15 |
| Warp 7 | 224–255 | 14, 15 | 0–15 |

For warp 0:

| Lane | `threadIdx.x` | `threadIdx.y` |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 1 | 0 |
| 2 | 2 | 0 |
| ... | ... | ... |
| 15 | 15 | 0 |
| 16 | 0 | 1 |
| 17 | 1 | 1 |
| ... | ... | ... |
| 31 | 15 | 1 |

This is particularly important for understanding memory coalescing.

# 7. Memory access patterns within a warp

Consider warp 0 of Block `(0,0)` with our original dimensions:

```cpp
M = 32;
N = 64;
K = 48;
```

During iteration `p = 0`:

```cpp
sum += A[row * N + p] * B[p * K + col];
```

| Lane | Row | Col | A index | B index | C index |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 1 | 0 | 1 | 1 |
| 2 | 0 | 2 | 0 | 2 | 2 |
| 3 | 0 | 3 | 0 | 3 | 3 |
| ... | ... | ... | ... | ... | ... |
| 15 | 0 | 15 | 0 | 15 | 15 |
| 16 | 1 | 0 | 64 | 0 | 48 |
| 17 | 1 | 1 | 64 | 1 | 49 |
| 18 | 1 | 2 | 64 | 2 | 50 |
| ... | ... | ... | ... | ... | ... |
| 31 | 1 | 15 | 64 | 15 | 63 |

### Access pattern for A

```cpp
A[row * N + p]
```

- Lanes 0–15 read `A[0]`.
- Lanes 16–31 read `A[64]`.

Only **two unique floats** are requested by the entire warp.

### Access pattern for B

```cpp
B[p * K + col]
```

- Lanes 0–15 read `B[0]` through `B[15]`.
- Lanes 16–31 read `B[0]` through `B[15]` again.

There are **16 unique consecutive floats**, allowing coalesced accesses.

### Access pattern for C

```cpp
C[row * K + col] = sum;
```

- Lanes 0–15 write `C[0]` through `C[15]`.
- Lanes 16–31 write `C[48]` through `C[63]`.

The warp writes two contiguous groups of 16 floats.

# 8. Where is the redundant computation and memory access?

Consider a single `16 × 16` block during one iteration of `p`.

| Property | A | B |
|---|---:|---:|
| Logical memory reads | 256 | 256 |
| Unique elements requested | 16 | 16 |
| Reuse factor | 16× | 16× |

Across all 64 iterations:

| Property | Value |
|---|---:|
| Logical A reads | 16,384 |
| Logical B reads | 16,384 |
| Total logical input reads | 32,768 |
| Unique A elements | 1,024 |
| Unique B elements | 1,024 |
| Total unique input elements | 2,048 |
| Output writes | 256 |

The GPU's caches and memory coalescing can already reduce physical memory traffic. Shared memory tiling lets you explicitly manage this reuse.

# 9. How thread mapping changes with shared memory tiling

With tiling, each thread takes on two responsibilities:

1. Load one element of A and one element of B into shared memory per tile.
2. Compute one output element using the shared data.

```cpp
__shared__ float tileA[16][16];
__shared__ float tileB[16][16];
```

For `N = 64`, you would process four tiles.

| Tile iteration | A columns | B rows | Dot product terms |
|---:|---|---|---:|
| 0 | 0–15 | 0–15 | 16 |
| 1 | 16–31 | 16–31 | 16 |
| 2 | 32–47 | 32–47 | 16 |
| 3 | 48–63 | 48–63 | 16 |

The output thread mapping stays exactly the same.

The input loading strategy changes to enable cooperative data reuse.

---

## Summary

| Component | Responsibility |
|---|---|
| `blockIdx.x` | Select output column tile |
| `blockIdx.y` | Select output row tile |
| `threadIdx.x` | Select column within tile |
| `threadIdx.y` | Select row within tile |
| `row` | Select row of A and C |
| `col` | Select column of B and C |
| `p` | Traverse columns of A and rows of B |
| Thread | Compute one output element |
| Block | Compute a 16 × 16 output tile |
| Grid | Compute the entire output matrix |

**The fundamental mapping is that M and K are parallelized across threads, while N is traversed sequentially within each thread.** This is the central concept behind your naive CUDA matrix multiplication kernel.
*/
__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N,
                                             int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if(row >= M || col >= K){
        return;
    }

    float sum = 0.0f;

    for(int p = 0; p < N; p++){
        sum += A[row * N + p] * B[p * K + col];
    }

    C[row * K + col] = sum;
}




// Method 2: Shared Memory Tiling Approach
/*
Let's break down the **thread mapping of tiled matrix multiplication** into three stages:

1. Global memory → Shared memory (cooperative loading).
2. Shared memory → Registers (dot product computation).
3. Registers → Global memory (output storage).

The interesting part is that each thread has a different responsibility during loading and computation.

# 1. Grid and block organization

Let's continue with the same example:

```cpp
M = 32;
N = 64;
K = 48;
TILE_SIZE = 16;
```

| Matrix | Dimensions |
|---|---|
| A | 32 × 64 |
| B | 64 × 48 |
| C | 32 × 48 |

```cpp
dim3 threadsPerBlock(16, 16);
dim3 blocksPerGrid(3, 2);
```

| Property | Value |
|---|---:|
| Threads per block | 256 |
| Warps per block | 8 |
| Total blocks | 6 |
| Total threads | 1,536 |
| Tile iterations per block | 4 |
| Shared memory per block | 2 KiB |

Each block computes a 16 × 16 output tile.

### Output matrix C

| | Columns 0–15 | Columns 16–31 | Columns 32–47 |
|---|---|---|---|
| **Rows 0–15** | Block (0,0) | Block (1,0) | Block (2,0) |
| **Rows 16–31** | Block (0,1) | Block (1,1) | Block (2,1) |

# 2. Understanding tile movement

Let's focus on **Block (1,0)**, which computes rows 0–15 and columns 16–31 of C.

We divide A and B into 16 × 16 tiles.

## Iteration `t = 0`

| Matrix A | Col 0–15 | Col 16–31 | Col 32–47 | Col 48–63 |
|---|---|---|---|---|
| Row 0–15 | 🟩 A₀₀ | A₀₁ | A₀₂ | A₀₃ |
| Row 16–31 | A₁₀ | A₁₁ | A₁₂ | A₁₃ |

| Matrix B | Col 0–15 | Col 16–31 | Col 32–47 |
|---|---|---|---|
| Row 0–15 | B₀₀ | 🟦 B₀₁ | B₀₂ |
| Row 16–31 | B₁₀ | B₁₁ | B₁₂ |
| Row 32–47 | B₂₀ | B₂₁ | B₂₂ |
| Row 48–63 | B₃₀ | B₃₁ | B₃₂ |

## Iteration `t = 1`

| Matrix A | Col 0–15 | Col 16–31 | Col 32–47 | Col 48–63 |
|---|---|---|---|---|
| Row 0–15 | A₀₀ | 🟩 A₀₁ | A₀₂ | A₀₃ |
| Row 16–31 | A₁₀ | A₁₁ | A₁₂ | A₁₃ |

| Matrix B | Col 0–15 | Col 16–31 | Col 32–47 |
|---|---|---|---|
| Row 0–15 | B₀₀ | B₀₁ | B₀₂ |
| Row 16–31 | B₁₀ | 🟦 B₁₁ | B₁₂ |
| Row 32–47 | B₂₀ | B₂₁ | B₂₂ |
| Row 48–63 | B₃₀ | B₃₁ | B₃₂ |

## Iteration `t = 2`

| Matrix A | Col 0–15 | Col 16–31 | Col 32–47 | Col 48–63 |
|---|---|---|---|---|
| Row 0–15 | A₀₀ | A₀₁ | 🟩 A₀₂ | A₀₃ |
| Row 16–31 | A₁₀ | A₁₁ | A₁₂ | A₁₃ |

| Matrix B | Col 0–15 | Col 16–31 | Col 32–47 |
|---|---|---|---|
| Row 0–15 | B₀₀ | B₀₁ | B₀₂ |
| Row 16–31 | B₁₀ | B₁₁ | B₁₂ |
| Row 32–47 | B₂₀ | 🟦 B₂₁ | B₂₂ |
| Row 48–63 | B₃₀ | B₃₁ | B₃₂ |

## Iteration `t = 3`

| Matrix A | Col 0–15 | Col 16–31 | Col 32–47 | Col 48–63 |
|---|---|---|---|---|
| Row 0–15 | A₀₀ | A₀₁ | A₀₂ | 🟩 A₀₃ |
| Row 16–31 | A₁₀ | A₁₁ | A₁₂ | A₁₃ |

| Matrix B | Col 0–15 | Col 16–31 | Col 32–47 |
|---|---|---|---|
| Row 0–15 | B₀₀ | B₀₁ | B₀₂ |
| Row 16–31 | B₁₀ | B₁₁ | B₁₂ |
| Row 32–47 | B₂₀ | B₂₁ | B₂₂ |
| Row 48–63 | B₃₀ | 🟦 B₃₁ | B₃₂ |

## Final output

| Matrix C | Col 0–15 | Col 16–31 | Col 32–47 |
|---|---|---|---|
| Row 0–15 | C₀₀ | 🟨 C₀₁ | C₀₂ |
| Row 16–31 | C₁₀ | C₁₁ | C₁₂ |

The entire block collectively computes:

\[
\boxed{C_{01}=\sum_{t=0}^{3} A_{0t}B_{t1}}
\]

# 3. Thread mapping during global memory loading

Consider this section of the kernel:

```cpp
int tx = threadIdx.x;
int ty = threadIdx.y;

int row = blockIdx.y * TILE_SIZE + ty;
int col = blockIdx.x * TILE_SIZE + tx;

tileA[ty][tx] = A[row * N + t * TILE_SIZE + tx];

tileB[ty][tx] = B[(t * TILE_SIZE + ty) * K + col];
```

For Block `(1,0)`:

```cpp
row = ty;
col = 16 + tx;
```

The mapping becomes:

\[
\text{tileA}[ty][tx]\leftarrow A[ty][16t+tx]
\]

\[
\text{tileB}[ty][tx]\leftarrow B[16t+ty][16+tx]
\]

## Iteration `t = 0`

Here, thread coordinates are represented as `T(tx,ty)`.

| Thread | Global A read | Global B read | Shared A write | Shared B write |
|---|---|---|---|---|
| T(0,0) | A[0,0] | B[0,16] | tileA[0,0] | tileB[0,0] |
| T(1,0) | A[0,1] | B[0,17] | tileA[0,1] | tileB[0,1] |
| T(2,0) | A[0,2] | B[0,18] | tileA[0,2] | tileB[0,2] |
| T(15,0) | A[0,15] | B[0,31] | tileA[0,15] | tileB[0,15] |
| T(0,1) | A[1,0] | B[1,16] | tileA[1,0] | tileB[1,0] |
| T(1,1) | A[1,1] | B[1,17] | tileA[1,1] | tileB[1,1] |
| T(3,5) | A[5,3] | B[5,19] | tileA[5,3] | tileB[5,3] |
| T(15,15) | A[15,15] | B[15,31] | tileA[15,15] | tileB[15,15] |

## Iteration `t = 1`

| Thread | Global A read | Global B read | Shared A write | Shared B write |
|---|---|---|---|---|
| T(0,0) | A[0,16] | B[16,16] | tileA[0,0] | tileB[0,0] |
| T(1,0) | A[0,17] | B[16,17] | tileA[0,1] | tileB[0,1] |
| T(2,0) | A[0,18] | B[16,18] | tileA[0,2] | tileB[0,2] |
| T(15,0) | A[0,31] | B[16,31] | tileA[0,15] | tileB[0,15] |
| T(0,1) | A[1,16] | B[17,16] | tileA[1,0] | tileB[1,0] |
| T(1,1) | A[1,17] | B[17,17] | tileA[1,1] | tileB[1,1] |
| T(3,5) | A[5,19] | B[21,19] | tileA[5,3] | tileB[5,3] |
| T(15,15) | A[15,31] | B[31,31] | tileA[15,15] | tileB[15,15] |

Notice that the shared memory coordinates remain constant while global memory coordinates change.

# 4. Visualizing cooperative loading

Let's simplify to a `4 × 4` thread block so we can see every thread.

```cpp
TILE_SIZE = 4;
```

### Threads in the block

| | tx = 0 | tx = 1 | tx = 2 | tx = 3 |
|---|---|---|---|---|
| **ty = 0** | T(0,0) | T(1,0) | T(2,0) | T(3,0) |
| **ty = 1** | T(0,1) | T(1,1) | T(2,1) | T(3,1) |
| **ty = 2** | T(0,2) | T(1,2) | T(2,2) | T(3,2) |
| **ty = 3** | T(0,3) | T(1,3) | T(2,3) | T(3,3) |

Each thread loads one element from A and one from B.

### Shared memory tileA — loading thread

| | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **0** | T(0,0) | T(1,0) | T(2,0) | T(3,0) |
| **1** | T(0,1) | T(1,1) | **T(2,1)** | T(3,1) |
| **2** | T(0,2) | T(1,2) | T(2,2) | T(3,2) |
| **3** | T(0,3) | T(1,3) | T(2,3) | T(3,3) |

### Shared memory tileB — loading thread

| | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **0** | T(0,0) | T(1,0) | T(2,0) | T(3,0) |
| **1** | T(0,1) | T(1,1) | **T(2,1)** | T(3,1) |
| **2** | T(0,2) | T(1,2) | T(2,2) | T(3,2) |
| **3** | T(0,3) | T(1,3) | T(2,3) | T(3,3) |

The highlighted thread writes:

```cpp
tileA[1][2] = ...;
tileB[1][2] = ...;
```

After loading, all threads synchronize.

```cpp
__syncthreads();
```

Now every thread can access every element of both shared memory tiles.

# 5. Thread mapping during computation

```cpp
for (int p = 0; p < TILE_SIZE; p++) {
    sum += tileA[ty][p] * tileB[p][tx];
}
```

Let's follow the same thread `T(2,1)`.

```cpp
tx = 2;
ty = 1;
```

It computes:

```cpp
for (int p = 0; p < 4; p++) {
    sum += tileA[1][p] * tileB[p][2];
}
```

### Elements read from tileA

| | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **0** | a00 | a01 | a02 | a03 |
| **1** | 🟩 a10 | 🟩 a11 | 🟩 a12 | 🟩 a13 |
| **2** | a20 | a21 | a22 | a23 |
| **3** | a30 | a31 | a32 | a33 |

### Elements read from tileB

| | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **0** | b00 | b01 | 🟦 b02 | b03 |
| **1** | b10 | b11 | 🟦 b12 | b13 |
| **2** | b20 | b21 | 🟦 b22 | b23 |
| **3** | b30 | b31 | 🟦 b32 | b33 |

### Output element

| | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **0** | c00 | c01 | c02 | c03 |
| **1** | c10 | c11 | 🟨 c12 | c13 |
| **2** | c20 | c21 | c22 | c23 |
| **3** | c30 | c31 | c32 | c33 |

## Which threads provided the data?

This is the most important part of cooperative loading.

| `p` | A element | Loaded by | B element | Loaded by |
|---:|---|---|---|---|
| 0 | tileA[1][0] | T(0,1) | tileB[0][2] | T(2,0) |
| 1 | tileA[1][1] | T(1,1) | tileB[1][2] | **T(2,1)** |
| 2 | tileA[1][2] | **T(2,1)** | tileB[2][2] | T(2,2) |
| 3 | tileA[1][3] | T(3,1) | tileB[3][2] | T(2,3) |

Thread `T(2,1)` performs eight shared memory reads but only loaded two of these elements from global memory itself.

The other six were provided by neighboring threads.

For your actual `16 × 16` block, each thread consumes 32 shared memory elements per iteration, of which 30 were loaded by other threads.

# 6. How an individual element is reused

Consider the element:

```cpp
tileA[5][3]
```

It is loaded by:

```cpp
T(3,5)
```

During `p = 3`, every thread with `ty = 5` reads it.

```cpp
sum += tileA[5][3] * tileB[3][tx];
```

Similarly, `tileB[5][3]` is reused by all threads with `tx = 3` during `p = 5`.

| Shared element | Loading thread | Consuming threads | Reuse |
|---|---|---|---:|
| `tileA[5][3]` | T(3,5) | T(0,5) through T(15,5) | 16× |
| `tileB[5][3]` | T(3,5) | T(3,0) through T(3,15) | 16× |

**A elements are shared horizontally, and B elements are shared vertically.**

# 7. Warp-level mapping and memory coalescing

Your 16 × 16 block contains 8 warps.

```cpp
int linear_tid = ty * 16 + tx;
int warp_id = linear_tid / 32;
int lane_id = linear_tid % 32;
```

| Warp | Thread IDs | Local rows |
|---|---|---|
| 0 | 0–31 | 0, 1 |
| 1 | 32–63 | 2, 3 |
| 2 | 64–95 | 4, 5 |
| 3 | 96–127 | 6, 7 |
| 4 | 128–159 | 8, 9 |
| 5 | 160–191 | 10, 11 |
| 6 | 192–223 | 12, 13 |
| 7 | 224–255 | 14, 15 |

Consider Warp 0 of Block `(1,0)` during `t = 0`.

## Global memory loading

| Lane | tx | ty | A flat index | B flat index | Shared flat index |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 16 | 0 |
| 1 | 1 | 0 | 1 | 17 | 1 |
| 2 | 2 | 0 | 2 | 18 | 2 |
| 3 | 3 | 0 | 3 | 19 | 3 |
| ... | ... | ... | ... | ... | ... |
| 15 | 15 | 0 | 15 | 31 | 15 |
| 16 | 0 | 1 | 64 | 64 | 16 |
| 17 | 1 | 1 | 65 | 65 | 17 |
| 18 | 2 | 1 | 66 | 66 | 18 |
| ... | ... | ... | ... | ... | ... |
| 31 | 15 | 1 | 79 | 79 | 31 |

Both A and B have coalesced global memory reads.

Each warp writes 32 consecutive floats into each shared memory array.

## Shared memory computation

Consider `p = 0`.

```cpp
sum += tileA[ty][0] * tileB[0][tx];
```

| Lane | Shared A index | Shared B index |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 0 | 1 |
| 2 | 0 | 2 |
| 3 | 0 | 3 |
| ... | ... | ... |
| 15 | 0 | 15 |
| 16 | 16 | 0 |
| 17 | 16 | 1 |
| 18 | 16 | 2 |
| ... | ... | ... |
| 31 | 16 | 15 |

### Are there shared memory bank conflicts?

For standard 32-bank shared memory with 32-bit floats:

\[
bank=(row\times16+col)\bmod32
\]

- `tileA[ty][p]` uses two distinct banks per warp, each broadcasting to 16 threads.
- `tileB[p][tx]` uses 16 distinct banks, each serving two threads requesting the same address.
- Shared memory writes use 32 distinct banks per warp.

This access pattern is bank-conflict-free.

# 8. Complete execution lifecycle of a block

```mermaid
flowchart TD
    A["256 threads in a block"] --> B["Calculate output row and column"]
    B --> C["Initialize 256 private accumulators"]
    C --> D["Load 256 elements of A and 256 elements of B"]
    D --> E["Synchronize all 256 threads"]
    E --> F["Each thread computes 16 multiply-accumulates"]
    F --> G["Synchronize all 256 threads"]
    G --> H{"All four tiles processed?"}
    H -->|No| D
    H -->|Yes| I["Write 256 output elements"]
```

# 9. Naive vs. tiled thread mapping

For `N = 64` and `TILE_SIZE = 16`:

| Property | Naive kernel | Tiled kernel |
|---|---|---|
| Output elements per thread | 1 | 1 |
| Output elements per block | 256 | 256 |
| Global A reads per thread | 64 | 4 |
| Global B reads per thread | 64 | 4 |
| Shared A reads per thread | 0 | 64 |
| Shared B reads per thread | 0 | 64 |
| Multiply-accumulates per thread | 64 | 64 |
| Global input reads per block | 32,768 | 2,048 |
| Shared memory per block | 0 | 2 KiB |
| Block-wide barriers | 0 | 8 |

The arithmetic workload remains identical. The tiled kernel moves much of the memory access workload into shared memory.

# 10. The indexing cheat sheet

These are the five expressions worth remembering.

```cpp
// 1. Global output coordinates
row = blockIdx.y * TILE_SIZE + ty;
col = blockIdx.x * TILE_SIZE + tx;

// 2. Cooperative loading of A
tileA[ty][tx] = A[row * N + t * TILE_SIZE + tx];

// 3. Cooperative loading of B
tileB[ty][tx] = B[(t * TILE_SIZE + ty) * K + col];

// 4. Shared memory computation
sum += tileA[ty][p] * tileB[p][tx];

// 5. Global output write
C[row * K + col] = sum;
```

| Variable | What it controls |
|---|---|
| `blockIdx.x` | Output tile column |
| `blockIdx.y` | Output tile row |
| `tx` | Local thread column |
| `ty` | Local thread row |
| `t` | Current input tile pair |
| `p` | Current dot product position within a tile |
| `row` | Global output row |
| `col` | Global output column |

The fundamental idea is that **during loading, each thread owns one element of each input tile. During computation, each thread uses an entire row of tileA and an entire column of tileB.**
*/
// #define TILE_SIZE 16

// __global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N,
//                                              int K) {
//     __shared__ float tileA[TILE_SIZE][TILE_SIZE];
//     __shared__ float tileB[TILE_SIZE][TILE_SIZE];

//     int tx = threadIdx.x;
//     int ty = threadIdx.y;

//     int row = blockIdx.y * TILE_SIZE + ty;
//     int col = blockIdx.x * TILE_SIZE + tx;

//     float sum = 0.0f;

//     // Iterate over tiles along the N dimension
//     for (int t = 0; t < (N + TILE_SIZE - 1) / TILE_SIZE; t++) {

//         // Load one element of A into shared memory
//         if (row < M && t * TILE_SIZE + tx < N) {
//             tileA[ty][tx] = A[row * N + t * TILE_SIZE + tx];
//         } else {
//             tileA[ty][tx] = 0.0f;
//         }

//         // Load one element of B into shared memory
//         if (t * TILE_SIZE + ty < N && col < K) {
//             tileB[ty][tx] = B[(t * TILE_SIZE + ty) * K + col];
//         } else {
//             tileB[ty][tx] = 0.0f;
//         }

//         __syncthreads();

//         // Compute partial dot product
//         #pragma unroll
//         for (int p = 0; p < TILE_SIZE; p++) {
//             sum += tileA[ty][p] * tileB[p][tx];
//         }

//         __syncthreads();
//     }

//     // Write final result
//     if (row < M && col < K) {
//         C[row * K + col] = sum;
//     }
// }



// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((K + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
