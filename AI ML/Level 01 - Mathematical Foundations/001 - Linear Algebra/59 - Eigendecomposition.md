---
title: "Eigendecomposition"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Eigendecomposition

## 1. What is it?

The **eigendecomposition** of a diagonalizable square matrix is $A=V\Lambda V^{-1}$, where the columns of $V$ are eigenvectors and $\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_n)$ holds eigenvalues. For real symmetric $A$ it becomes $A=Q\Lambda Q^\top$ with orthogonal $Q$.

Intuition: it factors the transformation into three steps: change to the eigenbasis ($V^{-1}$), scale each axis independently ($\Lambda$), and change back ($V$).

## 2. Why does it exist?

It makes matrix functions trivial ($A^k=V\Lambda^kV^{-1}$, $e^A=Ve^\Lambda V^{-1}$, $A^{-1}$, $A^{1/2}$), reveals structure (rank, definiteness, conditioning), and underlies PCA, whitening, spectral clustering, Gaussian processes, linear dynamical systems, and analyses of gradient descent convergence along eigendirections of the Hessian.

## 3. When should I use it?

- PCA: eigendecomposition of the covariance matrix.
- Whitening: $\Sigma^{-1/2}=Q\Lambda^{-1/2}Q^\top$.
- Fast matrix powers/exponentials and solving linear ODEs $\dot{\mathbf{x}}=A\mathbf{x}$.
- Spectral graph methods (Laplacian eigenvectors).

## 4. How does it work?

$A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$, $\Lambda=\operatorname{diag}(3,1)$, $Q=\tfrac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$. Then $A^{10}=Q\operatorname{diag}(3^{10},1)Q^\top$.

**Matrix functions**: $f(A)=Vf(\Lambda)V^{-1}$. Examples: $A^{-1}$ (invert eigenvalues), $A^{1/2}$ (PSD only), $e^{tA}$ (solves $\dot{\mathbf{x}}=A\mathbf{x}$: $\mathbf{x}(t)=e^{tA}\mathbf{x}_0$).

**Gradient descent on a quadratic** $\tfrac12\mathbf{x}^\top A\mathbf{x}$: each eigen-direction contracts by $(1-\eta\lambda_i)$ per step, so the slowest direction (smallest $\lambda$) limits convergence unless $\kappa$ is small.

## 5. Syntax, rules and mathematics

- Exists iff $A$ is diagonalizable ($n$ independent eigenvectors); guaranteed for matrices with $n$ distinct eigenvalues and for normal matrices.
- Symmetric $A$: $A=Q\Lambda Q^\top=\sum_i\lambda_i\mathbf{q}_i\mathbf{q}_i^\top$ (spectral decomposition into rank-1 projections).
- $f(A)=Vf(\Lambda)V^{-1}$; $\det A=\prod\lambda_i$; $\operatorname{tr}A=\sum\lambda_i$.
- Uniqueness: eigenvalues unique up to order; eigenvectors up to scale (and basis choice in repeated eigenspaces).
- Cost $O(n^3)$.

**NumPy**: `w, V = np.linalg.eig(A)`; `w, Q = np.linalg.eigh(S)`; reconstruct `V @ np.diag(w) @ np.linalg.inv(V)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Use `eigh` for symmetric/Hermitian matrices; `scipy.linalg.eig(A, B)` for generalized problems $A\mathbf{v}=\lambda B\mathbf{v}$; `scipy.linalg.funm`, `expm`, `sqrtm` for matrix functions.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import expm, sqrtm

A = np.array([[2.0, 1.0], [1.0, 2.0]])
w, Q = np.linalg.eigh(A)
print("A = Q L Q^T:", np.allclose(Q @ np.diag(w) @ Q.T, A))

# matrix functions through eigenvalues
print("A^10:", np.allclose(np.linalg.matrix_power(A, 10), Q @ np.diag(w ** 10) @ Q.T))
print("A^-1:", np.allclose(np.linalg.inv(A), Q @ np.diag(1 / w) @ Q.T))
print("sqrt:", np.allclose(sqrtm(A), Q @ np.diag(np.sqrt(w)) @ Q.T))
print("exp:", np.allclose(expm(A), Q @ np.diag(np.exp(w)) @ Q.T))

# spectral decomposition into rank-1 projections
S = sum(w[i] * np.outer(Q[:, i], Q[:, i]) for i in range(2))
print("sum lambda_i q_i q_i^T:", np.allclose(S, A))

# PCA from the covariance matrix
rng = np.random.default_rng(0)
X = rng.normal(size=(500, 3)) @ np.array([[3, 0, 0], [1, 1, 0], [0.5, 0, 0.3]])
Xc = X - X.mean(0); C = Xc.T @ Xc / (len(Xc) - 1)
lam, V = np.linalg.eigh(C); order = lam.argsort()[::-1]; lam, V = lam[order], V[:, order]
print("explained variance ratio:", (lam / lam.sum()).round(4))
Z = Xc @ V[:, :2]
print("projected shape:", Z.shape, "| cov of scores diagonal:", np.allclose(np.cov(Z.T), np.diag(lam[:2]), atol=1e-8))

# whitening
Wm = V @ np.diag(lam ** -0.5) @ V.T
print("whitened covariance = I:", np.allclose(np.cov((Xc @ Wm).T), np.eye(3), atol=1e-8))

# linear ODE solution x(t) = exp(tA) x0
x0 = np.array([1.0, 0.0]); t = 0.5
print("ODE state:", expm(t * np.array([[0.0, 1.0], [-1.0, 0.0]])) @ x0)

# non-symmetric diagonalizable matrix needs V^-1
B = np.array([[4.0, 1.0], [2.0, 3.0]])
wb, Vb = np.linalg.eig(B)
print("B = V L V^-1:", np.allclose(Vb @ np.diag(wb) @ np.linalg.inv(Vb), B))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `inv(V)` when $V$ is orthogonal (use $V^\top$).
- Not reordering eigenvalues consistently with eigenvectors.
- Applying `sqrtm` to indefinite matrices (complex result).
- Eigendecomposition of non-diagonalizable matrices (ill-conditioned $V$).
- Using eigendecomposition for non-square matrices (use SVD).

## 9. Edge cases

- Defective matrices have no eigendecomposition (use Jordan/Schur).
- Repeated eigenvalues: eigenvectors are not unique.
- Ill-conditioned eigenvector matrices make $V^{-1}$ unreliable.
- Complex eigenpairs for real nonsymmetric matrices.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — the building blocks
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/60 - Diagonalization|Diagonalization]] — diagonalization is the same factorization
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]] — spectral theorem for symmetric matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD for non-square or non-diagonalizable matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/67 - Schur Decomposition|Schur Decomposition]] — Schur decomposition always exists
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/69 - Pseudoinverse|Pseudoinverse]] — pseudoinverse generalizes eigen-inversion
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/10 - Coordinates and Change of Basis|Coordinates and Change of Basis]] — change of basis to the eigenbasis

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/58 - Characteristic Polynomial|Characteristic Polynomial]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/60 - Diagonalization|Diagonalization]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
