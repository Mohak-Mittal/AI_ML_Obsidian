---
title: "Sparse Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Sparse Matrix

## 1. What is it?

A **sparse matrix** is one in which most entries are zero. Instead of storing all $mn$ entries, sparse formats store only the nonzero values and their positions. The **sparsity** (or density $=\text{nnz}/(mn)$) determines the benefit.

Intuition: do not store or multiply by zeros. If only 0.1% of entries are nonzero, you can use $\sim1000\times$ less memory and time.

## 2. Why does it exist?

Real data is often sparse: bag-of-words/TF-IDF, one-hot encodings, user-item interactions, graphs (adjacency), finite-element systems, pruned neural networks. Dense storage would be impossible for large problems (a $10^6\times10^6$ dense matrix has $10^{12}$ entries), yet sparse algebra handles them easily.

## 3. When should I use it?

- Text features (TF-IDF, count vectors) with huge vocabularies.
- Graph adjacency/Laplacian in graph ML.
- Recommender systems (ratings matrices).
- Large linear systems (PDEs), pruning/sparsity in networks.

## 4. How does it work?

Common formats (SciPy `scipy.sparse`):
- **COO** (coordinate): lists of (row, col, value); easy to build.
- **CSR** (compressed sparse row): fast row slicing and matrix-vector products.
- **CSC** (compressed sparse column): fast column slicing.
- **LIL/DOK**: flexible for incremental construction.
- **DIA**: banded/diagonal matrices.

Typical workflow: build in COO/LIL, convert to CSR/CSC for arithmetic.

Cost: $A\mathbf{x}$ in CSR is $O(\text{nnz})$ instead of $O(mn)$. Fill-in: operations like LU can turn zeros into nonzeros; reordering (e.g. AMD, RCM) reduces fill.

## 5. Syntax, rules and mathematics

- Density $=\text{nnz}/(mn)$; memory CSR $\approx\text{nnz}(\text{value}+\text{index})+m$.
- Sparse + sparse stays sparse; sparse $\times$ dense vector is dense; sparse $\times$ sparse may fill in.
- Elementwise multiplication preserves sparsity; adding a scalar destroys it.
- $A^\top$ of CSR is CSC (cheap).
- Eigenvalues of large sparse matrices via iterative methods (`eigsh`, Lanczos/Arnoldi).

**SciPy**: `csr_matrix`, `coo_matrix`, `sparse.random`, `sparse.linalg.spsolve`, `eigsh`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.sparse.random(m, n, density, format='csr', random_state)`. `A.nnz`, `A.toarray()` (dense copy - beware memory), `A.data`, `A.indices`, `A.indptr` (CSR internals). Use `A @ x` (not `np.dot`).

## 7. My practical examples

```python
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, eigsh
import time

rng = np.random.default_rng(0)
A = sparse.random(2000, 2000, density=0.001, format='csr', random_state=0)
print("nnz:", A.nnz, "| density:", A.nnz / 2000**2, "| bytes ~", A.data.nbytes + A.indices.nbytes + A.indptr.nbytes, "vs dense", 2000**2 * 8)

x = rng.normal(size=2000)
t = time.time(); y1 = A @ x; ts = time.time() - t
D = A.toarray(); t = time.time(); y2 = D @ x; td = time.time() - t
print("same result:", np.allclose(y1, y2), "| sparse is faster:", ts < td)

# build from triplets (COO) then convert
rows, cols, vals = [0, 1, 2, 2], [0, 2, 0, 1], [4.0, 5.0, 6.0, 7.0]
C = sparse.coo_matrix((vals, (rows, cols)), shape=(3, 3)).tocsr()
print(C.toarray(), "| CSR internals:", C.data, C.indices, C.indptr)

# sparse linear system and eigenvalues (tridiagonal Laplacian)
n = 200
L = sparse.diags([-1, 2, -1], [-1, 0, 1], shape=(n, n), format='csc')
b = np.ones(n)
sol = spsolve(L, b)
print("residual:", np.linalg.norm(L @ sol - b).round(10))
print("largest eigenvalues (Lanczos):", eigsh(L, k=2, which='LA', return_eigenvectors=False).round(4))

# TF-IDF-like sparse text matrix
from sklearn.feature_extraction.text import TfidfVectorizer
docs = ["the cat sat", "the dog sat on the log", "cats and dogs"]
X = TfidfVectorizer().fit_transform(docs)
print("TF-IDF type/shape/nnz:", type(X).__name__, X.shape, X.nnz)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Calling `.toarray()` on a huge sparse matrix (out-of-memory).
- Doing arithmetic on LIL/DOK formats (slow) instead of CSR/CSC.
- Using `A * B` on `scipy.sparse` matrices expecting elementwise (it is matmul for sparse matrices; use `.multiply`).
- Adding a scalar to a sparse matrix (makes it dense).
- Inserting entries one by one into CSR (each insert is expensive).
- Ignoring fill-in during factorization.

## 9. Edge cases

- All-zero matrices have `nnz=0`.
- Explicit zeros may be stored; call `eliminate_zeros()`.
- Duplicate COO entries are summed when converting.
- A matrix with density above ~10-20% is usually faster dense.
- Inverse of a sparse matrix is generally dense; avoid computing it.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/17 - Diagonal Matrix|Diagonal Matrix]] — diagonal matrices are the sparsest nontrivial case
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/25 - Banded and Toeplitz Matrices|Banded and Toeplitz Matrices]] — banded matrices are structured sparse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/81 - Iterative Solvers|Iterative Solvers]] — iterative solvers exploit sparse matrix-vector products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/83 - Krylov Subspace Methods|Krylov Subspace Methods]] — Krylov methods work with sparse operators
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/23 - Permutation Matrix|Permutation Matrix]] — permutation matrices are sparse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/11 - Matrices|Matrices]] — what a matrix is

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/23 - Permutation Matrix|Permutation Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/25 - Banded and Toeplitz Matrices|Banded and Toeplitz Matrices]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
