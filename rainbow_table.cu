#include <cuda_runtime.h>

// Method 1: One thread per element
/*
I need to correct my earlier answer. I assumed the challenge involved recovering inputs from cryptographic hashes based on its title. The description asks you to **apply a provided integer hash repeatedly** to each array element. [Agicy's Blog](https://blog.agicy.cn/techniques/leetgpu/challenges/easy/24_rainbow_table.html?utm_source=chatgpt.com)

You can approach this much like your Leaky ReLU kernel. The new part is that each element goes through several dependent rounds. Keep the supplied `solve()` launcher unchanged.

## Hint 1 — Understand the rounds

For each input element, apply the provided hash function \(R\) times. The result of one round becomes the input to the next.

For an element \(x\) and \(R=3\),

\[
x \rightarrow h(x) \rightarrow h(h(x)) \rightarrow h(h(h(x)))
\]

Ask yourself:

- Can you calculate round 2 before round 1 finishes?
- Does the calculation for `input[0]` depend on `input[1]`?
- Which dimension of this work can you distribute across GPU threads?

## Hint 2 — Map threads to elements

As in your Leaky ReLU kernel, start with a global thread index.

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

Consider one thread per input element.

| Thread | Reads | Performs | Writes |
|---|---|---|---|
| T0 | `input[0]` | \(R\) rounds | `output[0]` |
| T1 | `input[1]` | \(R\) rounds | `output[1]` |
| T2 | `input[2]` | \(R\) rounds | `output[2]` |

The launcher may create extra threads in its final block. What condition should prevent those threads from accessing the arrays?

```cpp
if (idx >= ____) {
    return;
}
```

## Hint 3 — Keep the intermediate value local

Each round needs the result of the preceding round. Think about using a local variable for that running value.

```cpp
unsigned int value = input[idx];

for (int round = 0; round < ____; ++round) {
    value = ____________________;
}

output[idx] = value;
```

Use the exact hash operation specified by the challenge for the blank. A local variable gives the compiler an opportunity to keep the intermediate value in a register.

What would happen if you accidentally hashed `input[idx]` on every iteration instead of updating `value`?

## Hint 4 — Pay attention to integer types

The challenge uses **32-bit unsigned integers**, and its hash includes shifts, XORs, and multiplication.

Consider these questions when transcribing the provided function:

- Does a right shift of an unsigned value behave as expected when its highest bit is set?
- What happens when a 32-bit unsigned multiplication produces a result larger than \(2^{32}-1\)?
- Could a result after one round be larger than the maximum allowed *input* value?

Keep the intermediate value and constants consistent with the challenge’s unsigned arithmetic. Avoid converting the running value to `float` or signed `int`.

## Hint 5 — Complete the kernel skeleton

Use the kernel name and parameter list expected by your supplied launcher.

```cpp
__global__ void your_kernel( supplied parameters ) {
    int idx = ____________________;

    if (____________________) {
        return;
    }

    unsigned int value = ____________________;

    for (int round = 0; round < ____; ++round) {
        value = ____________________;
    }

    output[idx] = ____________________;
}
```

Try a small example with `R = 1` first, then `R = 2`. For the second test, check that the second round receives the **first round’s result**.

## Hint 6 — Think about performance

| Question | What to examine |
|---|---|
| Memory access | Do adjacent threads read and write adjacent elements? |
| Global memory traffic | Can each thread read once and write once? |
| Synchronization | Do different threads share intermediate values? |
| Computation | How does increasing \(R\) affect the work per element? |

Unlike Leaky ReLU, the amount of arithmetic per element grows with \(R\). For large \(R\), the repeated calculations and their dependency chain may matter more to performance. Benchmark before deciding which optimization helps.

**Challenge question:** If each thread keeps its running value locally, why does increasing \(R\) increase computation without requiring an additional global memory read and write for every round?
*/
__device__ unsigned int fnv1a_hash(unsigned int input) {
    const unsigned int FNV_PRIME = 16777619;
    const unsigned int OFFSET_BASIS = 2166136261;

    unsigned int hash = OFFSET_BASIS;

    for (int byte_pos = 0; byte_pos < 4; byte_pos++) {
        unsigned char byte = (input >> (byte_pos * 8)) & 0xFFu;
        hash = (hash ^ byte) * FNV_PRIME;
    }

    return hash;
}

__global__ void fnv1a_hash_kernel(const int* input, unsigned int* output, int N, int R) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N){
        return;
    }

    unsigned int value = input[idx];

    for(int round = 0; round < R; round++){
        value = fnv1a_hash(value);
    }

    output[idx] = value;
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, unsigned int* output, int N, int R) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    fnv1a_hash_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N, R);
    cudaDeviceSynchronize();
}
