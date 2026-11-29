---
title: "Triangular Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Triangular Matrix

## 1. What is it?

A **triangular matrix** has zeros on one side of the main diagonal. **Upper triangular** $U$: $u_{ij}=0$ for $i>j$. **Lower triangular** $L$: $l_{ij}=0$ for $i<j$. A **unit** triangular matrix has ones on the diagonal.

Intuition: triangular systems can be solved one variable at a time by substitution, so they are the "easy" matrices that decompositions (LU, QR, Cholesky, Schur) aim for.

## 2. Why does it exist?

Triangular structure makes solving $A\mathbf{x}=\mathbf{b}$ cheap ($O(n^2)$ by substitution), makes determinants trivial ($\prod$ of diagonal), and exposes eigenvalues (the diagonal). Gaussian elimination turns $A$ into a triangular form, and most direct solvers rely on triangular solves.

## 3. When should I use it?

- Back/forward substitution in LU, Cholesky and QR solvers.
- Reading off eigenvalues of a triangular matrix.
- Autoregressive masks (causal attention uses a lower-triangular mask).
- Parameterizing positive definite matrices via Cholesky factors ($\Sigma=LL^\top$).

## 4. How does it work?

Upper triangular solve $U\mathbf{x}=\mathbf{b}$ by **back-substitution**: $x_n=b_n/u_{nn}$, then $x_i=\bigl(b_i-\sum_{j>i}u_{ij}x_j\bigr)/u_{ii}$ for $i=n-1,\dots,1$. Lower triangular uses **forward substitution** from the top.

Example: $\begin{pmatrix}2&1\\0&4\end{pmatrix}\mathbf{x}=\begin{pmatrix}5\\8\end{pmatrix}\Rightarrow x_2=2,\ x_1=(5-2)/2=1.5$.

## 5. Syntax, rules and mathematics

- Product of two upper (lower) triangular matrices is upper (lower) triangular; inverse (if exists) too.
- $\det T=\prod t_{ii}$; eigenvalues $=t_{ii}$; invertible iff all $t_{ii}\neq0$.
- Transpose swaps upper and lower.
- Cost of solve: $\approx n^2$ flops.
- Nilpotent strictly triangular: $N^n=0$.

**SciPy**: `scipy.linalg.solve_triangular(T, b, lower=False)`, `np.triu`, `np.tril`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.triu(A, k=0)` keeps entries on/above the $k$-th diagonal; `np.tril(A, k)` below. `solve_triangular(a, b, lower=False, trans=0, unit_diagonal=False)` avoids the generic LU.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import solve_triangular

A = np.array([[2.0, 1.0, -1.0], [4.0, 5.0, 3.0], [-2.0, 7.0, 8.0]])
U, L = np.triu(A), np.tril(A)
print("U:\n", U, "\nL:\n", L)

b = np.array([1.0, 2.0, 3.0])
x = solve_triangular(U, b, lower=False)
print("back-substitution:", x, "| check:", np.allclose(U @ x, b))

# manual back-substitution
def back_sub(U, b):
    n = len(b); x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x
print("manual matches:", np.allclose(back_sub(U, b), x))

print("det = prod diag:", np.isclose(np.linalg.det(U), np.prod(np.diag(U))))
print("eigenvalues = diagonal:", np.allclose(np.sort(np.linalg.eigvals(U)), np.sort(np.diag(U))))
print("product of uppers upper?:", np.allclose(np.tril(U @ U, -1), 0))

# causal attention mask
T = 5
mask = np.tril(np.ones((T, T)))
scores = np.random.default_rng(0).normal(size=(T, T))
masked = np.where(mask == 1, scores, -np.inf)
w = np.exp(masked - masked.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
print("row 0 only attends to itself:", w[0].round(3))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Solving triangular systems with general `solve` (slower) or forgetting `lower=True`.
- Dividing by a zero diagonal entry.
- Mixing up `np.triu` and `np.tril`, or the `k` offset.
- Assuming the product of an upper and a lower triangular matrix is triangular (it is not).
- Forgetting unit-diagonal conventions in LU outputs.

## 9. Edge cases

- Strictly triangular matrices have zero diagonal and are nilpotent.
- Tiny diagonal entries amplify errors in back-substitution.
- Block triangular matrices have eigenvalues from diagonal blocks.
- Triangular matrices are not necessarily normal, so eigenvector sensitivity can be large.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/37 - Gaussian Elimination|Gaussian Elimination]] — Gaussian elimination produces triangular forms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/64 - LU Decomposition|LU Decomposition]] — LU decomposition
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — QR decomposition (R is upper triangular)
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/66 - Cholesky Decomposition|Cholesky Decomposition]] — Cholesky decomposition
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/67 - Schur Decomposition|Schur Decomposition]] — Schur decomposition
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinants of triangular matrices are trivial
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — solving systems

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/19 - Skew-Symmetric Matrix|Skew-Symmetric Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
