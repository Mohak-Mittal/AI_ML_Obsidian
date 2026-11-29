---
title: "Tensors"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Tensors

## 1. What is it?

A **tensor** is a multi-dimensional array of numbers: a generalization of scalars (order 0), vectors (order 1) and matrices (order 2) to **order** $N$ (number of axes, "modes" or "ways"). A tensor $\mathcal{X}\in\mathbb{R}^{I_1\times I_2\times\dots\times I_N}$ has entries $x_{i_1i_2\dots i_N}$. In ML, "tensor" usually just means such an array (a PyTorch/TensorFlow tensor). Mathematically, a tensor is a multilinear map that transforms predictably under changes of basis; the array is its coordinate representation.

Examples: an RGB image is a $H\times W\times3$ tensor; a batch of images is $B\times H\times W\times C$; a video adds time; attention scores form $B\times\text{heads}\times T\times T$.

## 2. Why does it exist?

Modern deep learning is tensor computation. Understanding shapes, axes, broadcasting, reshaping and contraction is the practical core of writing correct models. Higher-order structure (multi-way data) motivates tensor decompositions for compression, analysis of multi-relational data and efficient layers.

## 3. When should I use it?

- Representing batches, images, sequences, attention, embeddings, convolution kernels.
- Multi-way data (user $\times$ item $\times$ time).
- Parameter tensors in compressed layers (tensor-train, Tucker).
- Physics, signal processing and graph data with several indices.

## 4. How does it work?

**Terminology**: *order/ndim* (number of axes), *shape* (size per axis), *fibers* (vectors obtained by fixing all indices but one), *slices* (matrices from fixing all but two), *mode-$n$ unfolding* (matricization) $X_{(n)}\in\mathbb{R}^{I_n\times\prod_{m\ne n}I_m}$.

**Example**: a $3\times4\times5$ tensor has 60 entries, 12 mode-3 fibers of length 5, and slices of size $4\times5$ along the first axis.

**Memory layout**: NumPy is row-major (C order): last axis varies fastest; strides tell how many bytes to jump per axis. Transposes and slices are often views.

## 5. Syntax, rules and mathematics

- Number of entries $=\prod I_n$ (curse of dimensionality: exponential in order).
- Rank-1 tensor: $\mathbf{a}^{(1)}\circ\mathbf{a}^{(2)}\circ\dots\circ\mathbf{a}^{(N)}$ (outer product).
- Inner product: $\langle\mathcal{X},\mathcal{Y}\rangle=\sum x_{i\dots}y_{i\dots}$; norm $\|\mathcal{X}\|_F=\sqrt{\langle\mathcal{X},\mathcal{X}\rangle}$.
- Unfolding: $X_{(n)}$; vectorization $\operatorname{vec}(\mathcal{X})$.
- Broadcasting aligns trailing axes: sizes must be equal or 1.

**NumPy**: `np.ndarray`, `.shape`, `.ndim`, `.reshape`, `.transpose`, `np.moveaxis`, `np.einsum`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Key attributes: `shape`, `ndim`, `size`, `dtype`, `strides`. Operations: `reshape(-1)`, `transpose(axes)`, `np.moveaxis`, `np.stack`, `np.concatenate`, `np.take`, `np.expand_dims`. PyTorch: `tensor.permute`, `.view`, `.contiguous()`.

## 7. My practical examples

```python
import numpy as np

X = np.arange(60).reshape(3, 4, 5)
print("order:", X.ndim, "| shape:", X.shape, "| size:", X.size, "| strides (bytes):", X.strides)
print("fiber (mode-3):", X[1, 2, :], "| slice:\n", X[0])

def unfold(T, mode):
    return np.moveaxis(T, mode, 0).reshape(T.shape[mode], -1)
def fold(M, mode, shape):
    full = [shape[mode]] + [s for i, s in enumerate(shape) if i != mode]
    return np.moveaxis(M.reshape(full), 0, mode)
for m in range(3):
    U = unfold(X, m); print(f"mode-{m + 1} unfolding shape:", U.shape, "| fold back ok:", np.array_equal(fold(U, m, X.shape), X))

# rank-1 tensor from three vectors
a, b, c = np.array([1.0, 2.0, 3.0]), np.array([1.0, -1.0]), np.array([2.0, 0.0, 1.0, 1.0])
R1 = np.einsum('i,j,k->ijk', a, b, c)
print("rank-1 tensor shape:", R1.shape, "| entry (2,1,3):", R1[2, 1, 3], "= a2*b1*c3 =", a[2] * b[1] * c[3])
print("every unfolding has matrix rank 1:", all(np.linalg.matrix_rank(unfold(R1, m)) == 1 for m in range(3)))

# inner product and Frobenius norm
Y = np.random.default_rng(0).normal(size=X.shape)
print("<X,Y> =", np.sum(X * Y).round(3), "| ||X||_F =", np.linalg.norm(X).round(3), "= sqrt(sum x^2):", np.sqrt((X.astype(float) ** 2).sum()).round(3))

# broadcasting: add a bias per channel to a batch of images
imgs = np.zeros((2, 4, 4, 3)); bias = np.array([1.0, 2.0, 3.0])
print("broadcast shape:", (imgs + bias).shape, "| channel means:", (imgs + bias).mean(axis=(0, 1, 2)))

# views vs copies
V = X.transpose(2, 0, 1); print("transpose is a view:", np.shares_memory(V, X), "| reshape of non-contiguous copies:", not np.shares_memory(V.reshape(-1), X))

# curse of dimensionality
for order in (2, 5, 10): print(f"order {order}, size 10 per mode -> {10 ** order:,} entries")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Confusing tensor *order* (number of axes) with matrix *rank*.
- Wrong axis in sums/means (`axis=` mistakes), especially with batch axes.
- Silent broadcasting producing unintended shapes.
- Reshaping with the wrong memory order (row- vs column-major) when interoperating with MATLAB/Fortran.
- Assuming `reshape` always returns a view.

## 9. Edge cases

- Order-0 tensors are scalars; order-1 vectors; order-2 matrices.
- Singleton axes (size 1) broadcast; zero-size axes give empty arrays.
- Non-contiguous tensors (after transpose) may be slow or copy on reshape.
- Tensor rank (CP rank) is NP-hard to compute in general, unlike matrix rank.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/85 - Tensor Operations|Tensor Operations]] — operations on tensors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/86 - Einstein Summation|Einstein Summation]] — Einstein summation notation
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/87 - Tensor Decompositions|Tensor Decompositions]] — decompositions of tensors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/41 - Outer Product|Outer Product]] — outer products build rank-1 tensors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/43 - Kronecker Product|Kronecker Product]] — Kronecker product relates to tensor products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/11 - Matrices|Matrices]] — matrices are order-2 tensors

## 11. My personal notes


## 12. Mastery checklist

- [ ] I understand the concept.
- [ ] I can explain it in my own words.
- [ ] I can write code without copying.
- [ ] I understand its edge cases.
- [ ] I can debug mistakes.
- [ ] I can apply it in a practical problem.

---

## Navigation

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/83 - Krylov Subspace Methods|Krylov Subspace Methods]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/85 - Tensor Operations|Tensor Operations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
