---
title: "Einstein Summation"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Einstein Summation

## 1. What is it?

**Einstein summation** (einsum) is a compact notation for tensor contractions: any index that appears twice in a product is summed over, and the output indices are listed explicitly. For example, matrix multiplication $C_{ik}=\sum_jA_{ij}B_{jk}$ is written `'ij,jk->ik'`. NumPy, PyTorch, TensorFlow and JAX implement it as `einsum`, covering dot products, matrix products, traces, transposes, outer products, batched operations and attention in one function.

Intuition: write the index pattern you want; repeated indices are summed, indices kept in the output stay free.

## 2. Why does it exist?

It replaces error-prone chains of `transpose`/`reshape`/`matmul` with a single readable line, makes shapes self-documenting, and lets the library choose an efficient contraction order. Most transformer and tensor-network code is written with einsum (e.g. multi-head attention).

## 3. When should I use it?

- Batched matrix products, attention scores, bilinear forms.
- Traces, diagonals, transposes, outer products.
- Tensor decompositions (Tucker, CP reconstruction), tensor networks.
- Custom layers where index bookkeeping is complicated.

## 4. How does it work?

**Rules**: (1) indices repeated across operands are summed unless they appear after `->`; (2) indices in the output appear in the order written; (3) without `->` the output is the alphabetically sorted indices that appear once; (4) an index repeated within one operand takes the diagonal (`'ii->i'`) or trace (`'ii->'`).

**Cheat sheet**
- dot product: `'i,i->'`; outer: `'i,j->ij'`; matvec: `'ij,j->i'`; matmul: `'ij,jk->ik'`
- transpose: `'ij->ji'`; trace: `'ii->'`; diagonal: `'ii->i'`; sum: `'ij->'`; row sums: `'ij->i'`
- Hadamard: `'ij,ij->ij'`; Frobenius inner product: `'ij,ij->'`
- batched matmul: `'bij,bjk->bik'`; bilinear: `'i,ij,j->'`
- attention scores: `'bhqd,bhkd->bhqk'`

## 5. Syntax, rules and mathematics

- Cost of a contraction: product of the sizes of all distinct indices.
- `optimize=True` (or `np.einsum_path`) finds a better pairwise order (like matrix-chain ordering).
- Ellipsis `...` broadcasts leading batch axes: `'...ij,...jk->...ik'`.
- Equivalent to `tensordot`/`matmul` but more general.
- Output shape must be unambiguous; every output index must occur in some input.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.einsum(subscripts, *operands, optimize=False|True|'greedy'|'optimal', out=None)`. `np.einsum_path(...)` returns the contraction path and estimated FLOPs. `torch.einsum` has the same syntax.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
a, b = rng.normal(size=4), rng.normal(size=4)
A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 5)); S = rng.normal(size=(4, 4))

print("dot       :", np.isclose(np.einsum('i,i->', a, b), a @ b))
print("outer     :", np.allclose(np.einsum('i,j->ij', a, b), np.outer(a, b)))
print("matvec    :", np.allclose(np.einsum('ij,j->i', A, a), A @ a))
print("matmul    :", np.allclose(np.einsum('ij,jk->ik', A, B), A @ B))
print("transpose :", np.allclose(np.einsum('ij->ji', A), A.T))
print("trace/diag:", np.isclose(np.einsum('ii->', S), np.trace(S)), np.allclose(np.einsum('ii->i', S), np.diag(S)))
print("row sums  :", np.allclose(np.einsum('ij->i', A), A.sum(1)), "| total:", np.isclose(np.einsum('ij->', A), A.sum()))
print("Frobenius :", np.isclose(np.einsum('ij,ij->', A, A), np.linalg.norm(A) ** 2))
print("bilinear x^T S y:", np.isclose(np.einsum('i,ij,j->', a, S, b), a @ S @ b))

# batched quadratic forms for many vectors at once
X = rng.normal(size=(100, 4)); q = np.einsum('ni,ij,nj->n', X, S, X)
print("batched quadratic forms:", np.allclose(q, [x @ S @ x for x in X]))

# multi-head attention scores
Q = rng.normal(size=(2, 4, 6, 8)); K = rng.normal(size=(2, 4, 6, 8))
print("attention scores:", np.einsum('bhqd,bhkd->bhqk', Q, K).shape, "| matches matmul:", np.allclose(np.einsum('bhqd,bhkd->bhqk', Q, K), Q @ K.transpose(0, 1, 3, 2)))

# ellipsis for arbitrary batch dims
T1, T2 = rng.normal(size=(5, 2, 3, 4)), rng.normal(size=(5, 2, 4, 7))
print("ellipsis:", np.einsum('...ij,...jk->...ik', T1, T2).shape)

# contraction order and np.einsum_path
M1, M2, M3 = rng.normal(size=(60, 60)), rng.normal(size=(60, 60)), rng.normal(size=(60, 60))
path, info = np.einsum_path('ij,jk,kl->il', M1, M2, M3, optimize='optimal')
print(info.splitlines()[0:6])
print("optimized result equal:", np.allclose(np.einsum('ij,jk,kl->il', M1, M2, M3, optimize=True), M1 @ M2 @ M3))

# Levi-Civita cross product
eps = np.zeros((3, 3, 3)); eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1; eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
u, v = rng.normal(size=3), rng.normal(size=3)
print("cross via einsum:", np.allclose(np.einsum('ijk,j,k->i', eps, u, v), np.cross(u, v)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Output index not present in any input (error) or accidentally dropped (silent sum).
- Reusing letters inconsistently across operands.
- Forgetting that unlisted repeated indices are summed.
- Ignoring `optimize` for multi-operand contractions (huge intermediates).
- Confusing `'ii->i'` (diagonal) with `'ij->i'` (row sums).

## 9. Edge cases

- Scalars (`'->'`) and zero-dimensional outputs are allowed.
- Broadcast dimensions of size 1 can be combined with size-$n$ indices.
- `einsum` may be slower than BLAS `matmul` for simple matrix products if not optimized.
- Mixed dtypes upcast following NumPy rules.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/85 - Tensor Operations|Tensor Operations]] — tensor operations expressed compactly
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/84 - Tensors|Tensors]] — tensors are the objects
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]] — matrix multiplication as `'ij,jk->ik'`
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]] — dot products as `'i,i->'`
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/40 - Cross Product|Cross Product]] — the cross product via the Levi-Civita tensor
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/41 - Outer Product|Outer Product]] — outer products as `'i,j->ij'`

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/85 - Tensor Operations|Tensor Operations]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/87 - Tensor Decompositions|Tensor Decompositions]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
