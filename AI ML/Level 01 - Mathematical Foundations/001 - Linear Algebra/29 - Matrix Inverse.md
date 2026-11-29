---
title: "Matrix Inverse"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Matrix Inverse

## 1. What is it?

The **inverse** of a square matrix $A$ is the matrix $A^{-1}$ with $AA^{-1}=A^{-1}A=I$. It exists iff $A$ is **nonsingular**: $\det A\neq0$, rank $=n$, columns independent, $A\mathbf{x}=\mathbf{0}$ only for $\mathbf{x}=\mathbf{0}$. It "undoes" the transformation $A$.

Intuition: if $A$ stretches/rotates/shears space, $A^{-1}$ puts it back. A matrix that squashes some direction to zero (singular) loses information and cannot be undone.

## 2. Why does it exist?

Inverse formalizes "solving": $A\mathbf{x}=\mathbf{b}\Rightarrow\mathbf{x}=A^{-1}\mathbf{b}$. It appears in normal equations, Gaussian densities (precision matrix $\Sigma^{-1}$), Kalman filters, Newton's method and change of basis. But in practice you almost never form $A^{-1}$ explicitly; you solve linear systems with factorizations because it is faster and more accurate.

## 3. When should I use it?

- Theory: change of basis, closed-form estimators ($\hat w=(X^\top X)^{-1}X^\top y$).
- Gaussians: precision $=\Sigma^{-1}$.
- Updating inverses cheaply via Sherman-Morrison/Woodbury.
- Understanding when problems are ill-posed (singular/ill-conditioned).

## 4. How does it work?

$2\times2$: $\begin{pmatrix}a&b\\c&d\end{pmatrix}^{-1}=\dfrac1{ad-bc}\begin{pmatrix}d&-b\\-c&a\end{pmatrix}$.

**Computation**: Gauss-Jordan on $[A\,|\,I]$, or LU: solve $AX=I$. Cost $O(n^3)$; for a single right-hand side use `solve`.

**Special cases**: diagonal $\to\operatorname{diag}(1/d_i)$; orthogonal $\to Q^\top$; triangular $\to$ triangular; block-diagonal $\to$ blockwise; PD $\to$ via Cholesky.

**Sherman-Morrison**: $(A+\mathbf{u}\mathbf{v}^\top)^{-1}=A^{-1}-\dfrac{A^{-1}\mathbf{u}\mathbf{v}^\top A^{-1}}{1+\mathbf{v}^\top A^{-1}\mathbf{u}}$.

## 5. Syntax, rules and mathematics

- $(A^{-1})^{-1}=A$; $(AB)^{-1}=B^{-1}A^{-1}$; $(A^\top)^{-1}=(A^{-1})^\top$; $(cA)^{-1}=c^{-1}A^{-1}$.
- $\det A^{-1}=1/\det A$.
- Eigenvalues of $A^{-1}$ are $1/\lambda_i$.
- $A^{-1}=\operatorname{adj}(A)/\det A$.
- Woodbury: $(A+UCV)^{-1}=A^{-1}-A^{-1}U(C^{-1}+VA^{-1}U)^{-1}VA^{-1}$.
- Sensitivity governed by $\kappa(A)=\|A\|\|A^{-1}\|$.

**NumPy**: `np.linalg.inv`, `np.linalg.solve`, `scipy.linalg.lu_factor/lu_solve`, `np.linalg.pinv` for non-invertible.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.solve(A, B)` solves $AX=B$ without forming the inverse. `np.linalg.inv(A)` raises `LinAlgError: Singular matrix` for exactly singular matrices but may silently return garbage for ill-conditioned ones: check `np.linalg.cond(A)`.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import lu_factor, lu_solve

A = np.array([[4.0, 7.0], [2.0, 6.0]])
Ai = np.linalg.inv(A)
print("A^-1:\n", Ai, "\nA A^-1:\n", (A @ Ai).round(12))
print("formula 2x2:", np.allclose(Ai, np.array([[6, -7], [-2, 4]]) / (4 * 6 - 7 * 2)))

b = np.array([1.0, 2.0])
print("solve vs inv:", np.allclose(np.linalg.solve(A, b), Ai @ b))

# properties
B = np.array([[1.0, 2.0], [0.0, 1.0]])
print("(AB)^-1 = B^-1 A^-1:", np.allclose(np.linalg.inv(A @ B), np.linalg.inv(B) @ Ai))
print("eig(A^-1) = 1/eig(A):", np.allclose(np.sort(np.linalg.eigvals(Ai)), np.sort(1 / np.linalg.eigvals(A))))

# singular matrix
S = np.array([[1.0, 2.0], [2.0, 4.0]])
try: np.linalg.inv(S)
except np.linalg.LinAlgError as e: print("singular:", e)

# ill-conditioned: Hilbert matrix
from scipy.linalg import hilbert
H = hilbert(10)
print("cond(H):", f"{np.linalg.cond(H):.2e}", "| error in H H^-1 - I:", np.abs(H @ np.linalg.inv(H) - np.eye(10)).max())

# Sherman-Morrison rank-1 update
rng = np.random.default_rng(0)
M = rng.normal(size=(5, 5)) + 5 * np.eye(5); u, v = rng.normal(size=5), rng.normal(size=5)
Mi = np.linalg.inv(M)
sm = Mi - np.outer(Mi @ u, v @ Mi) / (1 + v @ Mi @ u)
print("Sherman-Morrison ok:", np.allclose(sm, np.linalg.inv(M + np.outer(u, v))))

# reuse a factorization for many right-hand sides
lu, piv = lu_factor(M)
print("lu_solve ok:", np.allclose(M @ lu_solve((lu, piv), np.ones(5)), np.ones(5)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Computing `inv(A) @ b` instead of `solve(A, b)`.
- Inverting nearly singular matrices without checking `cond`.
- Believing $\det\approx0$ numerically is a good singularity test (scale dependent); use rank/cond.
- Assuming $(A+B)^{-1}=A^{-1}+B^{-1}$.
- Forgetting that only square matrices have two-sided inverses.
- Inverting a covariance matrix to get "precision" without regularizing.

## 9. Edge cases

- Singular matrices (det 0) have no inverse; use pseudoinverse/regularization.
- A matrix can be invertible but numerically useless ($\kappa\sim10^{16}$).
- Left/right inverses exist for tall/wide full-rank matrices.
- Inverse of a sparse matrix is usually dense.
- Scaling rows/columns changes conditioning dramatically.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/16 - Identity Matrix|Identity Matrix]] — identity defines the inverse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinant nonzero iff invertible
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]] — full rank means invertible (square)
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — solving $A\mathbf{x}=\mathbf{b}$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/64 - LU Decomposition|LU Decomposition]] — LU decomposition for solving
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/69 - Pseudoinverse|Pseudoinverse]] — pseudoinverse generalizes the inverse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — condition number measures how safe inversion is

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/28 - Positive Semidefinite Matrix|Positive Semidefinite Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
