---
title: "QR Decomposition"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# QR Decomposition

## 1. What is it?

The **QR decomposition** factors $A\in\mathbb{R}^{m\times n}$ ($m\ge n$) as $A=QR$, where $Q\in\mathbb{R}^{m\times m}$ is orthogonal and $R\in\mathbb{R}^{m\times n}$ is upper triangular. The **reduced (economy)** form uses $Q\in\mathbb{R}^{m\times n}$ with orthonormal columns and $R\in\mathbb{R}^{n\times n}$.

Intuition: express the columns of $A$ in a new orthonormal basis (the columns of $Q$) built from the columns of $A$ in order; $R$ holds the coordinates, and its triangular shape reflects that column $k$ depends only on the first $k$ basis vectors.

## 2. Why does it exist?

QR is the numerically stable way to solve least squares (avoiding the squared condition number of normal equations), compute orthonormal bases, and run the QR algorithm for eigenvalues. It is the engine behind regression solvers (`lstsq`), Krylov methods and orthogonalization in deep-learning optimizers.

## 3. When should I use it?

- Linear least squares: $\min\|A\mathbf{x}-\mathbf{b}\|$ via $R\mathbf{x}=Q^\top\mathbf{b}$.
- Orthonormal basis construction.
- Eigenvalue algorithms (QR iteration).
- Rank-revealing factorization with column pivoting.

## 4. How does it work?

Compute by Householder reflections (stable), Givens rotations (sparse/updating) or Gram-Schmidt (educational).

**Least squares**: $\|A\mathbf{x}-\mathbf{b}\|^2=\|R\mathbf{x}-Q^\top\mathbf{b}\|^2$ (orthogonal $Q$ preserves norms) so solve $R_1\mathbf{x}=(Q^\top\mathbf{b})_{1:n}$ by back-substitution; the residual norm is the norm of the remaining part.

**Column-pivoted QR**: $AP=QR$ with decreasing $|r_{kk}|$; reveals numerical rank.

**QR algorithm**: iterate $A_k=Q_kR_k$, $A_{k+1}=R_kQ_k$; converges to the Schur form, giving eigenvalues.

## 5. Syntax, rules and mathematics

- Unique for full column rank if $r_{kk}>0$.
- $\operatorname{rank}A=\operatorname{rank}R$; $|\det A|=\prod|r_{ii}|$ for square $A$.
- Normal equations: $A^\top A=R^\top R$ (Cholesky factor of the Gram matrix is $R$).
- Condition number: $\kappa(R)=\kappa(A)$, vs $\kappa(A^\top A)=\kappa(A)^2$.
- Cost $2mn^2-\tfrac23n^3$ flops.

**SciPy**: `scipy.linalg.qr(A, mode='economic', pivoting=True)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.qr(a, mode='reduced'|'complete'|'r')`. `scipy.linalg.qr(a, pivoting=True)` returns `Q, R, P` with `A[:, P] = Q @ R`.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import qr, solve_triangular

rng = np.random.default_rng(0)
A = rng.normal(size=(8, 3)); b = rng.normal(size=8)
Q, R = np.linalg.qr(A)
print("shapes:", Q.shape, R.shape, "| A = QR:", np.allclose(Q @ R, A), "| Q^TQ=I:", np.allclose(Q.T @ Q, np.eye(3)))

# least squares via QR
x = solve_triangular(R, Q.T @ b)
print("matches lstsq:", np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0]))

# stability vs normal equations on an ill-conditioned problem (Vandermonde)
t = np.linspace(0, 1, 40); V = np.vander(t, 12, increasing=True); coef = np.ones(12); y = V @ coef
x_ne = np.linalg.solve(V.T @ V, V.T @ y)
Qv, Rv = np.linalg.qr(V); x_qr = solve_triangular(Rv, Qv.T @ y)
print("cond(V) =", f"{np.linalg.cond(V):.1e}", "| error normal eq:", np.linalg.norm(x_ne - coef).round(6), "| error QR:", np.linalg.norm(x_qr - coef).round(10))

# pivoted QR reveals rank
Ar = rng.normal(size=(10, 2)) @ rng.normal(size=(2, 5))
Qp, Rp, P = qr(Ar, pivoting=True)
print("|diag R|:", np.abs(np.diag(Rp)).round(6), "-> numerical rank", (np.abs(np.diag(Rp)) > 1e-10).sum())
print("A[:,P] = QR:", np.allclose(Ar[:, P], Qp @ Rp))

# QR algorithm for eigenvalues (symmetric, unshifted)
S = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]); Ak = S.copy()
for _ in range(200):
    Qk, Rk = np.linalg.qr(Ak); Ak = Rk @ Qk
print("diag after iteration:", np.sort(np.diag(Ak)).round(6), "| eigvalsh:", np.linalg.eigvalsh(S).round(6))

# R is the Cholesky factor of the Gram matrix (up to signs)
G = A.T @ A
print("R^T R = A^T A:", np.allclose(R.T @ R, G))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forming the normal equations $A^\top A$ and squaring the condition number.
- Forgetting the sign ambiguity of $Q,R$ between libraries.
- Using `mode='complete'` on tall matrices unnecessarily.
- Ignoring rank deficiency (use pivoting or SVD).
- Using classical Gram-Schmidt instead of Householder QR.

## 9. Edge cases

- Rank-deficient $A$: $R$ has zero (or tiny) diagonal entries.
- Wide matrices ($m<n$): $A=QR$ with $R$ trapezoidal; use LQ/min-norm instead.
- Complex matrices: $Q$ unitary.
- Unshifted QR iteration converges slowly; practical algorithms use shifts and Hessenberg reduction.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/54 - Gram-Schmidt Process|Gram-Schmidt Process]] — Gram-Schmidt derives QR
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/55 - Householder Reflections|Householder Reflections]] — Householder reflections compute it stably
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/56 - Givens Rotations|Givens Rotations]] — Givens rotations update it
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/70 - Least Squares Solution|Least Squares Solution]] — least squares via QR
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/71 - Normal Equations|Normal Equations]] — normal equations are the less stable alternative
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — the QR algorithm finds eigenvalues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/64 - LU Decomposition|LU Decomposition]] — LU is the other main factorization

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/64 - LU Decomposition|LU Decomposition]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/66 - Cholesky Decomposition|Cholesky Decomposition]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
