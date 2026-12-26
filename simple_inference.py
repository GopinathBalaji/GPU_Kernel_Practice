import torch
import torch.nn as nn


# Method 1:
'''
[Simple Inference](https://leetgpu.com/challenges/simple-inference) uses **PyTorch**. You’re given a trained `torch.nn.Linear` model, an input tensor, and an output tensor. The goal is to run the model’s forward pass and put the result in the supplied output tensor.

I’ll give you progressive hints without revealing the complete solution.

## Hint 1 — Understand the operation

A linear layer computes

\[
Y=XW^T+b
\]

The shapes are

| Tensor | Shape |
|---|---|
| Input \(X\) | `[batch_size, input_size]` |
| Weight \(W\) | `[output_size, input_size]` |
| Bias \(b\) | `[output_size]` |
| Output \(Y\) | `[batch_size, output_size]` |

Ask yourself:

- Why is the weight matrix transposed in the formula?
- What does each row of the output represent?
- How does the bias apply when there are multiple input rows?

## Hint 2 — Work through one output

Consider one input row and two output features.

\[
X=\begin{bmatrix}1 & 2\end{bmatrix},
\quad
W=\begin{bmatrix}0.5 & 1.0\\1.5 & 0.5\end{bmatrix},
\quad
b=\begin{bmatrix}0.1 & 0.2\end{bmatrix}
\]

The first output element is

\[
1(0.5)+2(1.0)+0.1=2.6
\]

For the second output element, which row of `weight` and which element of `bias` should you use?

## Hint 3 — Let the model perform its forward pass

The supplied `model` is already a `torch.nn.Linear` layer. A PyTorch module can be called with an input tensor.

```python
result = model(____)
```

Think about what this call already knows:

- Where are the layer’s weights and bias stored?
- Does the model call apply the bias?
- The input and model are already on the GPU. Do you need to move them to the CPU?

## Hint 4 — Write into the supplied output tensor

The challenge requires the result to be stored in the existing `output` tensor.

Consider the difference between these operations.

```python
output = result
```

```python
output.copy_(result)
```

The first reassigns the local Python name `output`. The second copies values into the tensor supplied by the caller.

Which behavior does the challenge require?

## Hint 5 — Complete the skeleton

Keep the provided function signature and fill in its body.

```python
def solve(input: torch.Tensor, model: nn.Module, output: torch.Tensor):
    result = ____________________
    output.____________________
```

For inference, you can also consider whether gradient tracking is needed. PyTorch provides a `torch.no_grad()` context for computations where you don’t need to record gradients.

## Hint 6 — Check your result

Test both a single input and a batch.

| Case | Input shape | What it checks |
|---|---|---|
| One input | `[1, input_size]` | A single forward pass |
| Multiple inputs | `[batch_size, input_size]` | Applying the model to every row |
| One output feature | `[batch_size, 1]` | Output shape and bias |
| Different input and output sizes | `[batch_size, input_size]` | Weight orientation |

**Challenge question:** If `model(input)` returns the correct values, why can assigning `output = model(input)` still fail a checker that inspects the original `output` tensor?
'''

# input, model, and output are on the GPU
def solve(input: torch.Tensor, model: nn.Module, output: torch.Tensor):
    result = model(input)
    output.copy_(result)
