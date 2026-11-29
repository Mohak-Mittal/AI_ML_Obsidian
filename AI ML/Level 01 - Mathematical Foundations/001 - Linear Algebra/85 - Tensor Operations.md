---
title: "Tensor Operations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Tensor Operations

## 1. What is it?

**Tensor operations** are the basic manipulations of multi-dimensional arrays: elementwise arithmetic (with broadcasting), reductions (sum/mean/max over axes), reshaping and permuting axes, concatenating/stacking, indexing/slicing, and above all **contractions**: sums over shared indices, which generalize dot products and matrix multiplication. Related products: outer (tensor) product, **mode-$n$ product** $\mathcal{X}\times_nU$ (multiply every mode-$n$ fiber by a matrix), Kronecker, Khatri-Rao and Hadamard products.

Intuition: almost every neural-network layer is "reshape, contract, add bias, apply elementwise nonlinearity".

## 2. Why does it exist?

Efficient tensor code relies on knowing which operation is cheap (views, elementwise) and which is expensive (contractions, copies). Batched matrix multiplication, attention, convolution, embedding lookups and normalization are all compositions of the operations here. Misusing axes is the most common source of bugs in deep learning code.

## 3. When should I use it?

- Batched linear layers and attention: `matmul`, `einsum`, `tensordot`.
- Reductions for losses/statistics over batch and spatial axes.
- Mode products for Tucker models and multi-way transformations.
- Reshaping/permuting between layouts (NCHW vs NHWC).

## 4. How does it work?

**Mode-$n$ product**: $(\mathcal{X}\times_nU)_{i_1..j..i_N}=\sum_{i_n}x_{i_1..i_n..i_N}u_{j i_n}$; equivalently $Y_{(n)}=UX_{(n)}$. Products in different modes commute: $\mathcal{X}\times_mA\times_nB=\mathcal{X}\times_nB\times_mA$ ($m\ne n$); same mode: $\times_nA\times_nB=\times_n(BA)$.

**Contraction**: `tensordot(A, B, axes=([2],[0]))` sums the last axis of $A$ with the first of $B$. Matrix multiply is the contraction of one axis; dot product contracts all.

**Broadcasting rule**: align shapes from the right; each pair of sizes must be equal or one of them 1.

**Khatri-Rao** (column-wise Kronecker): used in CP-ALS.

## 5. Syntax, rules and mathematics

- Contraction cost: product of all index sizes involved (free + summed).
- $\|\mathcal{X}\times_nU\|$ with orthonormal $U$ preserves the Frobenius norm.
- $(\mathcal{X}\times_nA)_{(n)}=AX_{(n)}$.
- Elementwise ops: $O(\text{size})$; reductions: $O(\text{size})$; matmul: $O(mkn)$.
- `matmul` broadcasts batch dims; `einsum` handles arbitrary patterns.
- Reshape: free if contiguous.

**NumPy**: `np.tensordot`, `np.einsum`, `np.matmul`, `np.kron`, `np.stack`, `np.concatenate`, `np.moveaxis`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.tensordot(a, b, axes=2 | ([i],[j]))`; `np.einsum(subscripts, *ops, optimize=True)` picks a good contraction order; `np.matmul` for `(..., m, k) @ (..., k, n)`.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)

# batched matmul and its einsum / tensordot equivalents
A, B = rng.normal(size=(8, 3, 4)), rng.normal(size=(8, 4, 5))
C = A @ B
print("batched matmul shape:", C.shape, "| einsum equal:", np.allclose(C, np.einsum('bij,bjk->bik', A, B)))
print("tensordot (no batch):", np.tensordot(A[0], B[0], axes=([1], [0])).shape)

# mode-n product via unfolding
def mode_product(X, U, mode):
    Xn = np.moveaxis(X, mode, 0); shape = Xn.shape
    Y = (U @ Xn.reshape(shape[0], -1)).reshape((U.shape[0],) + shape[1:])
    return np.moveaxis(Y, 0, mode)
X = rng.normal(size=(3, 4, 5)); U = rng.normal(size=(2, 4)); V = rng.normal(size=(6, 5))
Y = mode_product(X, U, 1)
print("mode-2 product shape:", Y.shape, "| einsum check:", np.allclose(Y, np.einsum('ijk,aj->iak', X, U)))
print("different modes commute:", np.allclose(mode_product(mode_product(X, U, 1), V, 2), mode_product(mode_product(X, V, 2), U, 1)))
W1, W2 = rng.normal(size=(5, 4)), rng.normal(size=(3, 5))
print("same mode composes as (W2 W1):", np.allclose(mode_product(mode_product(X, W1, 1), W2, 1), mode_product(X, W2 @ W1, 1)))

# orthonormal mode product preserves the norm
Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
print("norm preserved:", np.isclose(np.linalg.norm(mode_product(X, Q, 1)), np.linalg.norm(X)))

# reductions and broadcasting: layer-norm-like standardization over the last axis
H = rng.normal(size=(2, 5, 8)) * 3 + 1
Hn = (H - H.mean(-1, keepdims=True)) / H.std(-1, keepdims=True)
print("per-token mean ≈ 0:", np.allclose(Hn.mean(-1), 0), "| std ≈ 1:", np.allclose(Hn.std(-1), 1))

# attention in tensor operations: (B, heads, T, d)
q, k, v = (rng.normal(size=(2, 4, 6, 16)) for _ in range(3))
scores = q @ k.transpose(0, 1, 3, 2) / 4.0
w = np.exp(scores - scores.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
out = w @ v
print("attention output shape:", out.shape, "| rows sum to 1:", np.allclose(w.sum(-1), 1))

# choosing contraction order matters
a, b, c = rng.normal(size=(200, 10)), rng.normal(size=(10, 200)), rng.normal(size=(200,))
print("same result:", np.allclose((a @ b) @ c, a @ (b @ c)), "| cost (a@b)@c ~", 200 * 10 * 200 + 200 * 200, "vs a@(b@c) ~", 10 * 200 + 200 * 10)

# Khatri-Rao product
def khatri_rao(A, B): return np.einsum('ir,jr->ijr', A, B).reshape(-1, A.shape[1])
print("Khatri-Rao shape:", khatri_rao(rng.normal(size=(3, 4)), rng.normal(size=(5, 4))).shape)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Reducing/contracting the wrong axis.
- Forgetting `keepdims=True` and broadcasting incorrectly afterward.
- Using `np.dot` on N-D arrays (semantics differ from `matmul`).
- Ignoring contraction order (huge intermediate tensors).
- Making silent copies through repeated `transpose` + `reshape`.

## 9. Edge cases

- Batch dimensions broadcast in `matmul` but contraction dims must match exactly.
- Reductions over empty axes return identities (sum 0, prod 1) or errors (max).
- Mixed dtypes upcast (int + float $\to$ float).
- Memory blow-up in outer products and Khatri-Rao products.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/84 - Tensors|Tensors]] — what tensors are
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/86 - Einstein Summation|Einstein Summation]] — Einstein summation expresses these operations compactly
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/87 - Tensor Decompositions|Tensor Decompositions]] — decompositions use mode products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/43 - Kronecker Product|Kronecker Product]] — Kronecker and Khatri-Rao products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]] — matrix multiplication as a contraction
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/42 - Hadamard Product|Hadamard Product]] — Hadamard product is the elementwise case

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/84 - Tensors|Tensors]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/86 - Einstein Summation|Einstein Summation]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
