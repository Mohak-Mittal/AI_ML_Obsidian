---
title: "LU Decomposition"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# LU Decomposition

## 1. What is it?

The **LU decomposition** factors a square matrix as $A=LU$ with $L$ unit lower triangular and $U$ upper triangular. With row pivoting (needed in general): $PA=LU$ with a permutation matrix $P$. It is Gaussian elimination recorded as matrices: $U$ is the echelon form and $L$ stores the multipliers.

Intuition: split one hard solve into two easy triangular solves: $A\mathbf{x}=\mathbf{b}\Rightarrow L\mathbf{y}=P\mathbf{b}$ (forward substitution), then $U\mathbf{x}=\mathbf{y}$ (back substitution).

## 2. Why does it exist?

It is the default dense solver (`np.linalg.solve`, `inv`, `det` use LAPACK's LU). Factor once in $O(n^3)$, then solve for many right-hand sides in $O(n^2)$ each. It also gives determinants and inverses efficiently.

## 3. When should I use it?

- Solving $A\mathbf{x}=\mathbf{b}$ repeatedly with different $\mathbf{b}$.
- Computing determinants: $\det A=\pm\prod u_{ii}$.
- Computing inverses and condition estimates.
- Implicit in many solvers (Newton steps, ODE integrators, circuit simulation).

## 4. How does it work?

$A=\begin{pmatrix}2&1\\4&5\end{pmatrix}$: multiplier $\ell_{21}=4/2=2$, so $L=\begin{pmatrix}1&0\\2&1\end{pmatrix}$, $U=\begin{pmatrix}2&1\\0&3\end{pmatrix}$ and $LU=A$.

**Pivoting**: swap rows so the largest entry in the column is the pivot. Without pivoting, $A=\begin{pmatrix}0&1\\1&1\end{pmatrix}$ fails; with tiny pivots the multipliers explode.

**Existence**: LU without pivoting exists iff all leading principal minors are nonzero; $PA=LU$ always exists for square nonsingular matrices.

## 5. Syntax, rules and mathematics

- Cost $\tfrac23n^3$ flops; each solve $2n^2$.
- $\det A=(-1)^{\#\text{swaps}}\prod u_{ii}$.
- Partial pivoting: $|\ell_{ij}|\le1$.
- Cholesky ($A=LL^\top$) is the symmetric positive definite special case (half the cost).
- $LDU$ and $LDL^\top$ variants.
- Banded matrices: LU preserves the band (no pivoting) so cost drops to $O(nb^2)$.

**SciPy**: `lu_factor(A)` then `lu_solve`, `lu(A)` returns `P, L, U` with `A = P @ L @ U`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.linalg.lu(A, permute_l=False)` returns `(P, L, U)`. `lu_factor` returns a compact `(lu, piv)` for repeated solves. Note: SciPy's `P` satisfies $A=PLU$ (i.e. $P^\top A=LU$).

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import lu, lu_factor, lu_solve, solve_triangular

A = np.array([[2.0, 1.0, 1.0], [4.0, 3.0, 3.0], [8.0, 7.0, 9.0]])
P, L, U = lu(A)
print("A = P L U:", np.allclose(A, P @ L @ U))
print("L:\n", L.round(3), "\nU:\n", U.round(3))

# solve via two triangular systems
b = np.array([1.0, 2.0, 3.0])
y = solve_triangular(L, P.T @ b, lower=True, unit_diagonal=True)
x = solve_triangular(U, y)
print("solution matches:", np.allclose(x, np.linalg.solve(A, b)))

# determinant from the factorization
sign = np.linalg.det(P)
print("det:", sign * np.prod(np.diag(U)), "| numpy:", np.linalg.det(A))

# factor once, solve many right-hand sides
rng = np.random.default_rng(0)
M = rng.normal(size=(500, 500)) + 500 * np.eye(500)
lu_piv = lu_factor(M)
B = rng.normal(size=(500, 20))
X = lu_solve(lu_piv, B)
print("many RHS ok:", np.allclose(M @ X, B))

# pivoting matters
tiny = np.array([[1e-18, 1.0], [1.0, 1.0]])
P2, L2, U2 = lu(tiny)
print("multiplier with pivoting:", L2[1, 0], "| without pivoting would be", 1 / 1e-18)

# leading minors condition: this matrix needs pivoting
Z = np.array([[0.0, 1.0], [1.0, 0.0]])
print("pivot permutation:", lu(Z)[0])

# inverse via LU
print("inverse ok:", np.allclose(lu_solve(lu_factor(A), np.eye(3)), np.linalg.inv(A)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting the permutation matrix (SciPy: $A=PLU$; textbooks: $PA=LU$).
- Assuming LU without pivoting always exists/is stable.
- Re-factorizing for every new right-hand side.
- Using LU for symmetric positive definite matrices where Cholesky is twice as fast.
- Computing `inv(A) @ b` instead of `lu_solve`.

## 9. Edge cases

- Singular matrices produce a zero pivot: $U$ has a zero on the diagonal.
- Growth factor can be large in contrived cases; partial pivoting is stable in practice.
- Sparse LU (`splu`) needs fill-reducing ordering.
- Complete pivoting is more stable but more expensive.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/37 - Gaussian Elimination|Gaussian Elimination]] — Gaussian elimination is the algorithm
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — solving systems efficiently
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/66 - Cholesky Decomposition|Cholesky Decomposition]] — Cholesky for symmetric positive definite matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — QR as the more stable alternative
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/23 - Permutation Matrix|Permutation Matrix]] — pivoting permutation matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/20 - Triangular Matrix|Triangular Matrix]] — triangular factors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinant from $U$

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/63 - Truncated SVD|Truncated SVD]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
