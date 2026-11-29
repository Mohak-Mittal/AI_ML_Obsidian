---
title: "Column Space and Row Space"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Column Space and Row Space

## 1. What is it?

For $A\in\mathbb{R}^{m\times n}$:

- The **column space** $\mathcal{C}(A)=\{A\mathbf{x}:\mathbf{x}\in\mathbb{R}^n\}\subseteq\mathbb{R}^m$ is the span of the columns: every output the matrix can produce.
- The **row space** $\mathcal{C}(A^\top)=\mathcal{R}(A)\subseteq\mathbb{R}^n$ is the span of the rows.

Both have dimension $\operatorname{rank}A$. Together with the null space and left null space they form the **four fundamental subspaces** of Gilbert Strang.

Intuition: the column space is the set of "reachable outputs"; the row space is the set of input directions that the matrix actually "listens to" (everything orthogonal to the row space is ignored).

## 2. Why does it exist?

$A\mathbf{x}=\mathbf{b}$ is solvable iff $\mathbf{b}\in\mathcal{C}(A)$. Least squares projects $\mathbf{b}$ onto $\mathcal{C}(A)$. PCA finds the best low-dimensional subspace of the data matrix's column/row space. A model's expressiveness is limited to the column space of its feature matrix.

## 3. When should I use it?

- Solvability of linear systems.
- Least squares (projection onto $\mathcal{C}(X)$).
- Understanding what linear layers can output.
- Feature/data redundancy and dimensionality analysis.

## 4. How does it work?

**Finding bases**
- Column space: the **pivot columns of the original $A$** (found via row reduction).
- Row space: the nonzero rows of the echelon form of $A$.
- Or use SVD: first $r$ left singular vectors span $\mathcal{C}(A)$, first $r$ right singular vectors span $\mathcal{R}(A)$.

**Example**: $A=\begin{pmatrix}1&2&3\\2&4&6\\1&0&1\end{pmatrix}$. Rank 2. Pivot columns 1 and 3 (or 1,2) give a basis of the column space (a plane in $\mathbb{R}^3$). Rows 1 and 3 span the row space.

Row operations **do not change the row space** but **do change the column space**.

## 5. Syntax, rules and mathematics

- $\dim\mathcal{C}(A)=\dim\mathcal{R}(A)=r$.
- $\mathcal{C}(A)^\perp=\mathcal{N}(A^\top)$ and $\mathcal{R}(A)^\perp=\mathcal{N}(A)$.
- $\mathcal{C}(A)\oplus\mathcal{N}(A^\top)=\mathbb{R}^m$; $\mathcal{R}(A)\oplus\mathcal{N}(A)=\mathbb{R}^n$.
- $\mathcal{C}(AB)\subseteq\mathcal{C}(A)$; $\mathcal{C}(A^\top A)=\mathcal{C}(A^\top)$.
- Projection onto $\mathcal{C}(A)$ (full column rank): $P=A(A^\top A)^{-1}A^\top$.

**SciPy**: `scipy.linalg.orth(A)` for column space; `orth(A.T)` for row space.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`orth(A, rcond=None)` returns orthonormal columns spanning $\mathcal{C}(A)$ with `rank` columns. `sympy.Matrix(A).columnspace()` and `.rowspace()` give exact bases.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import orth, null_space
import sympy as sp

A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])
r = np.linalg.matrix_rank(A)
print("rank:", r)

Ucol, Urow = orth(A), orth(A.T)
print("dim col space:", Ucol.shape[1], "| dim row space:", Urow.shape[1])

# orthogonality of the four subspaces
Nn, Nl = null_space(A), null_space(A.T)
print("row space ⟂ null space:", np.allclose(Urow.T @ Nn, 0))
print("col space ⟂ left null space:", np.allclose(Ucol.T @ Nl, 0))
print("dims add up:", Ucol.shape[1] + Nl.shape[1], "=", A.shape[0], "|", Urow.shape[1] + Nn.shape[1], "=", A.shape[1])

# solvability
b_in = A @ np.array([1.0, 1.0, 1.0]); b_out = np.array([1.0, 0.0, 0.0])
def solvable(A, b): return np.linalg.matrix_rank(A) == np.linalg.matrix_rank(np.column_stack([A, b]))
print("b_in solvable:", solvable(A, b_in), "| b_out solvable:", solvable(A, b_out))

# projection onto the column space (full column rank case)
X = np.random.default_rng(0).normal(size=(6, 2))
P = X @ np.linalg.inv(X.T @ X) @ X.T
print("P idempotent & symmetric:", np.allclose(P @ P, P), np.allclose(P, P.T), "| trace = rank:", np.trace(P).round(6))

# row ops change the column space but not the row space
M = sp.Matrix([[1, 2, 3], [2, 4, 6], [1, 0, 1]])
print("pivot columns:", M.rref()[1], "| rowspace:", [list(v) for v in M.rowspace()])
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Taking pivot columns from the **echelon** form instead of the **original** matrix.
- Believing row operations preserve the column space (they preserve the row space).
- Confusing which space lives where: $\mathcal{C}(A)\subseteq\mathbb{R}^m$, $\mathcal{R}(A)\subseteq\mathbb{R}^n$.
- Forgetting the orthogonal complement relations.
- Using the column space of $X$ and the column space of $X^\top$ interchangeably.

## 9. Edge cases

- Zero matrix: both spaces are $\{\mathbf{0}\}$.
- Full column rank: column space has dimension $n$ (columns independent).
- Square invertible: both spaces are all of $\mathbb{R}^n$.
- Numerically, dimension depends on a tolerance.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/07 - Span|Span]] — column space is a span
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]] — their common dimension is the rank
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]] — null space is the orthogonal complement of the row space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/35 - Rank-Nullity Theorem|Rank-Nullity Theorem]] — rank-nullity connects the four subspaces
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]] — least squares projects onto the column space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD gives orthonormal bases for all four subspaces
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — solvability of systems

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
