#include <cuda_runtime.h>

// Method 1: One thread per pixel
/*

*/
__global__ void invert_kernel(unsigned char* image, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= width * height){
        return;
    }

    int offset = idx * 4;

    image[offset + 0] = 255 - image[offset + 0];
    image[offset + 1] = 255 - image[offset + 1];
    image[offset + 2] = 255 - image[offset + 2];
}


// Method 2: Optimize memory coalescing using uchar4
/*
The `uchar4` approach allows each thread to load and store an entire RGBA pixel using a 32-bit vectorized memory access.

Your thread mapping remains **one thread per pixel**. The difference is how each thread accesses global memory.

This assumes `image` is aligned to a four-byte boundary, as is normally the case for a base pointer returned by `cudaMalloc`.

# 2. Understanding `uchar4`

CUDA provides built-in vector types that group multiple scalar elements together.

| Type | Components | Total size |
|---|---:|---:|
| `unsigned char` | 1 | 1 byte |
| `uchar2` | 2 | 2 bytes |
| `uchar4` | 4 | 4 bytes |
| `float2` | 2 | 8 bytes |
| `float4` | 4 | 16 bytes |

Conceptually, `uchar4` behaves like the following structure:

```cpp
struct alignas(4) uchar4 {
    unsigned char x;
    unsigned char y;
    unsigned char z;
    unsigned char w;
};
```

For an RGBA image:

| Component | Channel | Operation |
|---|---|---|
| `pixel.x` | Red | `255 - pixel.x` |
| `pixel.y` | Green | `255 - pixel.y` |
| `pixel.z` | Blue | `255 - pixel.z` |
| `pixel.w` | Alpha | Unchanged |

The entire pixel occupies 32 bits.

# 3. What does `reinterpret_cast` do?

```cpp
uchar4* pixels = reinterpret_cast<uchar4*>(image);
```

Suppose your original image contains four pixels.

| Byte index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Value | R0 | G0 | B0 | A0 | R1 | G1 | B1 | A1 |

| Byte index | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|
| Value | R2 | G2 | B2 | A2 | R3 | G3 | B3 | A3 |

### Before casting

```cpp
unsigned char* image;
```

Every index advances by one byte.

```cpp
image[0]  // R0
image[1]  // G0
image[2]  // B0
image[3]  // A0
image[4]  // R1
```

### After casting

```cpp
uchar4* pixels;
```

Every index advances by four bytes.

```cpp
pixels[0]  // {R0, G0, B0, A0}
pixels[1]  // {R1, G1, B1, A1}
pixels[2]  // {R2, G2, B2, A2}
pixels[3]  // {R3, G3, B3, A3}
```

| Expression | Equivalent byte access |
|---|---|
| `pixels[idx].x` | `image[idx * 4 + 0]` |
| `pixels[idx].y` | `image[idx * 4 + 1]` |
| `pixels[idx].z` | `image[idx * 4 + 2]` |
| `pixels[idx].w` | `image[idx * 4 + 3]` |

**There is no memory allocation, copying, or data conversion during the cast.** You are changing how the pointer interprets the existing memory.

# 4. Grid and block mapping

Suppose:

```cpp
width = 1024;
height = 1024;
threadsPerBlock = 256;
```

| Property | Value |
|---|---:|
| Total pixels | 1,048,576 |
| Total image bytes | 4,194,304 |
| Image size | 4 MiB |
| Threads per block | 256 |
| Warps per block | 8 |
| Total blocks | 4,096 |
| Total threads | 1,048,576 |
| Pixels per thread | 1 |
| Pixels per block | 256 |

Each block processes 256 consecutive pixels.

| Block | Pixel indices | Byte indices |
|---:|---|---|
| 0 | 0–255 | 0–1023 |
| 1 | 256–511 | 1024–2047 |
| 2 | 512–767 | 2048–3071 |
| 3 | 768–1023 | 3072–4095 |
| 4 | 1024–1279 | 4096–5119 |
| ... | ... | ... |
| 4095 | 1048320–1048575 | 4193280–4194303 |

Since the image width is 1,024, each image row is processed by four blocks.

| Image | Columns 0–255 | Columns 256–511 | Columns 512–767 | Columns 768–1023 |
|---|---|---|---|---|
| Row 0 | Block 0 | Block 1 | Block 2 | Block 3 |
| Row 1 | Block 4 | Block 5 | Block 6 | Block 7 |
| Row 2 | Block 8 | Block 9 | Block 10 | Block 11 |
| Row 3 | Block 12 | Block 13 | Block 14 | Block 15 |
| ... | ... | ... | ... | ... |

# 5. Thread mapping inside a block

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

For Block 0:

| Thread | `idx` | Vector access | Byte range | Channels |
|---|---:|---|---|---|
| T0 | 0 | `pixels[0]` | 0–3 | R0 G0 B0 A0 |
| T1 | 1 | `pixels[1]` | 4–7 | R1 G1 B1 A1 |
| T2 | 2 | `pixels[2]` | 8–11 | R2 G2 B2 A2 |
| T3 | 3 | `pixels[3]` | 12–15 | R3 G3 B3 A3 |
| T4 | 4 | `pixels[4]` | 16–19 | R4 G4 B4 A4 |
| ... | ... | ... | ... | ... |
| T31 | 31 | `pixels[31]` | 124–127 | R31 G31 B31 A31 |
| T32 | 32 | `pixels[32]` | 128–131 | R32 G32 B32 A32 |
| ... | ... | ... | ... | ... |
| T255 | 255 | `pixels[255]` | 1020–1023 | R255 G255 B255 A255 |

Each thread accesses four consecutive bytes, and neighboring threads access consecutive four-byte words.

# 6. Follow a single thread through execution

Consider:

```cpp
blockIdx.x = 2;
blockDim.x = 256;
threadIdx.x = 5;
```

### Step 1 — Calculate global thread index

```cpp
idx = 2 * 256 + 5;
```

\[
idx=517
\]

This thread is responsible for pixel 517.

### Step 2 — Calculate the underlying memory address

The pointer arithmetic automatically accounts for the size of `uchar4`.

\[
\text{Byte offset}=517\times4=2068
\]

```cpp
uchar4 pixel = pixels[517];
```

This loads:

| Component | Byte index | Example value |
|---|---:|---:|
| `pixel.x` | 2068 | 100 |
| `pixel.y` | 2069 | 150 |
| `pixel.z` | 2070 | 200 |
| `pixel.w` | 2071 | 128 |

### Step 3 — Perform arithmetic locally

```cpp
pixel.x = 255 - pixel.x;
pixel.y = 255 - pixel.y;
pixel.z = 255 - pixel.z;
```

| Component | Before | After |
|---|---:|---:|
| Red | 100 | 155 |
| Green | 150 | 105 |
| Blue | 200 | 55 |
| Alpha | 128 | 128 |

### Step 4 — Write back to global memory

```cpp
pixels[517] = pixel;
```

The thread writes the four-byte result back to byte indices 2068–2071.

```mermaid
flowchart TD
    A["Thread 517"] --> B["Load 4 bytes from global memory"]
    B --> C["uchar4 pixel<br/>100, 150, 200, 128"]
    C --> D["Invert RGB locally"]
    D --> E["uchar4 pixel<br/>155, 105, 55, 128"]
    E --> F["Store 4 bytes to global memory"]
```

# 7. Warp-level memory coalescing

This is the main motivation for using `uchar4`.

## Original scalar implementation

```cpp
image[offset + 0] = 255 - image[offset + 0];
image[offset + 1] = 255 - image[offset + 1];
image[offset + 2] = 255 - image[offset + 2];
```

Consider Warp 0 with threads 0–31.

### Red channel load

| T0 | T1 | T2 | T3 | T4 | ... | T30 | T31 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 8 | 12 | 16 | ... | 120 | 124 |

### Green channel load

| T0 | T1 | T2 | T3 | T4 | ... | T30 | T31 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 9 | 13 | 17 | ... | 121 | 125 |

### Blue channel load

| T0 | T1 | T2 | T3 | T4 | ... | T30 | T31 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 6 | 10 | 14 | 18 | ... | 122 | 126 |

Each scalar channel load requests 32 bytes distributed across a 128-byte address range.

Assuming aligned memory and separate scalar instructions:

- Four 32-byte memory sectors are accessed per load instruction.
- Only 32 bytes are requested per instruction.
- Sector utilization per instruction is 25%.

## Vectorized `uchar4` implementation

```cpp
uchar4 pixel = pixels[idx];
```

| T0 | T1 | T2 | T3 | T4 | ... | T30 | T31 |
|---|---|---|---|---|---|---|---|
| 0–3 | 4–7 | 8–11 | 12–15 | 16–19 | ... | 120–123 | 124–127 |

A warp requests:

\[
32\text{ threads}\times4\text{ bytes}=128\text{ bytes}
\]

All 128 consecutive bytes are requested by a single vectorized load instruction when compiled as expected.

| Memory sector | Threads | Bytes accessed |
|---|---|---|
| Sector 0 | T0–T7 | 0–31 |
| Sector 1 | T8–T15 | 32–63 |
| Sector 2 | T16–T23 | 64–95 |
| Sector 3 | T24–T31 | 96–127 |

This achieves 100% sector utilization per instruction for aligned memory.

# 8. Performance comparison

Assuming the compiler emits separate scalar accesses for the original implementation and 32-bit accesses for the vectorized implementation:

| Metric | Scalar | `uchar4` |
|---|---:|---:|
| Pixels per thread | 1 | 1 |
| Load instructions per thread | 3 | 1 |
| Store instructions per thread | 3 | 1 |
| Bytes per load instruction per thread | 1 | 4 |
| Sector requests per warp for loads | 12 | 4 |
| Sector requests per warp for stores | 12 | 4 |
| Sector utilization per instruction | 25% | 100% |
| Logical bytes read per pixel | 3 | 4 |
| Logical bytes written per pixel | 3 | 4 |
| Shared memory | 0 | 0 |
| Synchronization barriers | 0 | 0 |

The vectorized implementation can reduce memory instruction count by approximately 3×.

This does not guarantee a 3× runtime improvement. Cache reuse, compiler optimizations, and actual DRAM traffic affect the measured performance.

# 9. Can we optimize further?

Since an RGBA pixel occupies exactly 32 bits, you can also interpret it as an `unsigned int`.

```cpp
unsigned int* pixels = reinterpret_cast<unsigned int*>(image);
```

On CUDA's little-endian architecture, the packed value has the following layout:

| Bits | 31–24 | 23–16 | 15–8 | 7–0 |
|---|---|---|---|---|
| Channel | Alpha | Blue | Green | Red |
| XOR mask | `00` | `FF` | `FF` | `FF` |

Because inverting an 8-bit unsigned integer is equivalent to XOR with `0xFF`, you can perform all three channel inversions with a single XOR.

```cpp
__global__ void invert_kernel(
    unsigned char* image,
    int width,
    int height
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= width * height) {
        return;
    }

    unsigned int* pixels =
        reinterpret_cast<unsigned int*>(image);

    pixels[idx] ^= 0x00FFFFFFu;
}
```

The thread mapping remains identical to the `uchar4` implementation.

| Operation | `uchar4` | Packed XOR |
|---|---|---|
| Global load | One 32-bit load | One 32-bit load |
| Arithmetic | Three channel inversions | One bitwise XOR |
| Global store | One 32-bit store | One 32-bit store |
| Alpha preserved | Yes | Yes |

The packed XOR approach is worth benchmarking alongside `uchar4`.

**Key takeaway:** Vectorization changes the amount of data accessed by each thread per memory instruction while preserving the one-thread-per-pixel mapping.
*/
// __global__ void invert_kernel(
//     unsigned char* image,
//     int width,
//     int height
// ) {
//     int idx = blockIdx.x * blockDim.x + threadIdx.x;

//     if (idx >= width * height) {
//         return;
//     }

//     // Interpret the image as an array of RGBA pixels
//     uchar4* pixels = reinterpret_cast<uchar4*>(image);

//     // Load an entire pixel
//     uchar4 pixel = pixels[idx];

//     // Invert RGB channels
//     pixel.x = 255 - pixel.x;
//     pixel.y = 255 - pixel.y;
//     pixel.z = 255 - pixel.z;

//     // Write the entire pixel back
//     pixels[idx] = pixel;
// }

// extern "C" void solve(
//     unsigned char* image,
//     int width,
//     int height
// ) {
//     int threadsPerBlock = 256;

//     int blocksPerGrid = (width * height + threadsPerBlock - 1)
//                         / threadsPerBlock;

//     invert_kernel<<<blocksPerGrid, threadsPerBlock>>>(
//         image, width, height
//     );

//     cudaDeviceSynchronize();
// }


// image is a device pointer (i.e. pointer to memory on the GPU)
extern "C" void solve(unsigned char* image, int width, int height) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (width * height + threadsPerBlock - 1) / threadsPerBlock;

    invert_kernel<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);
    cudaDeviceSynchronize();
}
