---
title: "Permutation Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Permutation Matrix

## 1. What is it?

A **permutation matrix** $P$ has exactly one $1$ in each row and each column and zeros elsewhere. Multiplying by $P$ reorders rows or columns: $P\mathbf{x}$ shuffles the entries of $\mathbf{x}$; $PA$ reorders the rows of $A$; $AP$ reorders the columns. It is the identity matrix with rows (or columns) rearranged.

## 2. Why does it exist?

They encode pivoting in LU ($PA=LU$) for numerical stability, graph isomorphism and relabeling, sorting networks, shuffling, tokens reordering, and permutation-equivariance/invariance arguments (graph neural networks, set functions). They are the simplest orthogonal matrices.

## 3. When should I use it?

- Row pivoting in Gaussian elimination.
- Relabeling nodes of a graph: $A'=PAP^\top$.
- Describing shuffles, sorting and index maps as matrices.
- Reasoning about permutation symmetry of neural-network weights (hidden-unit permutations).

## 4. How does it work?

For permutation $\pi=(2,3,1)$, $P=\begin{pmatrix}0&1&0\\0&0&1\\1&0&0\end{pmatrix}$ and $P(a,b,c)^\top=(b,c,a)^\top$.

**Algebra**: product of permutation matrices is a permutation matrix (symmetric group $S_n$). $P^{-1}=P^\top$. $\det P=\pm1$ (sign of the permutation). Cycle structure determines eigenvalues: roots of unity.

**Conjugation**: $PAP^\top$ relabels both rows and columns, leaving eigenvalues unchanged.

## 5. Syntax, rules and mathematics

- $P^\top P=I$ (orthogonal); $\det P=\operatorname{sgn}(\pi)$; $P^{-1}=P^\top$.
- $(P\mathbf{x})_i=x_{\pi(i)}$ for the matrix with $P_{i,\pi(i)}=1$.
- $\|P\mathbf{x}\|=\|\mathbf{x}\|$; $\operatorname{tr}P=$ number of fixed points.
- Sparse: $n$ nonzeros.
- $n!$ distinct permutation matrices.

**NumPy**: `np.eye(n)[perm]`, `A[perm]`, `A[:, perm]`, `np.argsort`, `np.random.permutation`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Use fancy indexing instead of forming $P$: `A[perm, :]` equals `P @ A` with `P = np.eye(n)[perm]`; `A[:, perm]` equals `A @ P.T`. `scipy.linalg.lu` returns `P` such that `A = P @ L @ U`.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import lu

perm = np.array([1, 2, 0])
P = np.eye(3)[perm]
x = np.array([10, 20, 30.0])
print("Px:", P @ x, "| x[perm]:", x[perm])

A = np.arange(9.0).reshape(3, 3)
print("PA reorders rows   :", np.allclose(P @ A, A[perm]))
print("AP^T reorders cols :", np.allclose(A @ P.T, A[:, perm]))
print("P^T P = I:", np.allclose(P.T @ P, np.eye(3)), "| det:", np.linalg.det(P).round(6))

# relabeling a graph keeps the spectrum
G = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
print("eig same:", np.allclose(np.sort(np.linalg.eigvalsh(G)), np.sort(np.linalg.eigvalsh(P @ G @ P.T))))

# pivoting in LU: A = P L U
M = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [2.0, 0.0, 3.0]])
Pm, L, U = lu(M)
print("A = P L U:", np.allclose(M, Pm @ L @ U))

# eigenvalues of a cyclic permutation are roots of unity
C = np.roll(np.eye(4), 1, axis=0)
print("eigs |.|:", np.abs(np.linalg.eigvals(C)).round(6))

# shuffling a dataset as a permutation
rng = np.random.default_rng(0)
idx = rng.permutation(5); X = np.arange(10).reshape(5, 2)
print("shuffled rows:", X[idx].tolist())
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Building a dense $P$ (cost $O(n^2)$) when indexing is $O(n)$.
- Mixing up $P$ vs $P^\top$ (which direction the shuffle goes).
- Applying $P$ on the wrong side (rows vs columns).
- Shuffling features and labels with different permutations.
- Confusing "inverse permutation" (`np.argsort(perm)`) with the permutation itself.

## 9. Edge cases

- The identity is a permutation matrix.
- Odd permutations have $\det=-1$.
- Fixed points show up as diagonal ones.
- Permutation matrices are doubly stochastic; convex combinations (Birkhoff polytope) give all doubly stochastic matrices.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/16 - Identity Matrix|Identity Matrix]] — permutations are rearranged identities
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — permutation matrices are orthogonal
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/64 - LU Decomposition|LU Decomposition]] — LU uses pivoting permutations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/37 - Gaussian Elimination|Gaussian Elimination]] — row swaps during elimination
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/24 - Sparse Matrix|Sparse Matrix]] — permutations are sparse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinant sign comes from permutation parity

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/22 - Unitary and Hermitian Matrices|Unitary and Hermitian Matrices]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/24 - Sparse Matrix|Sparse Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
