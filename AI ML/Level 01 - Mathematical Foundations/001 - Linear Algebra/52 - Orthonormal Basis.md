---
title: "Orthonormal Basis"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Orthonormal Basis

## 1. What is it?

An **orthonormal basis** $\{\mathbf{q}_1,\dots,\mathbf{q}_n\}$ is a basis whose vectors are mutually orthogonal and have unit length: $\mathbf{q}_i\cdot\mathbf{q}_j=\delta_{ij}$. Stacking them as columns gives an orthogonal matrix $Q$ with $Q^\top Q=I$.

Intuition: the ideal coordinate system. Axes are perpendicular and equally scaled, so coordinates are simply dot products and lengths are computed with the Pythagorean formula.

## 2. Why does it exist?

In an orthonormal basis, coordinates need no linear solve: $c_i=\mathbf{q}_i^\top\mathbf{x}$. Lengths and angles are preserved, projections are trivial and numerical errors do not blow up. Fourier bases, PCA axes, singular vectors, eigenvectors of symmetric matrices, and Legendre/Hermite polynomials are all orthonormal bases chosen to make problems simple.

## 3. When should I use it?

- Computing coordinates and projections cheaply.
- Stable least squares through QR.
- PCA/SVD/eigen-decomposition bases; Fourier/wavelet bases.
- Orthonormal initialization and orthogonal parameterizations.

## 4. How does it work?

**Expansion**: $\mathbf{x}=\sum_i(\mathbf{q}_i^\top\mathbf{x})\mathbf{q}_i$. **Parseval**: $\|\mathbf{x}\|^2=\sum_i(\mathbf{q}_i^\top\mathbf{x})^2$. **Projection onto the span of the first $k$ vectors**: $Q_kQ_k^\top\mathbf{x}$.

**Constructing**: Gram-Schmidt, QR/Householder, SVD, eigendecomposition of a symmetric matrix, or `orth` of any spanning set.

**Example**: $\{\tfrac1{\sqrt2}(1,1),\tfrac1{\sqrt2}(1,-1)\}$ is an orthonormal basis of $\mathbb{R}^2$ (the rotated axes at $45^\circ$).

## 5. Syntax, rules and mathematics

- $Q^\top Q=I$ (and $QQ^\top=I$ if square).
- Coordinates: $[\mathbf{x}]_Q=Q^\top\mathbf{x}$; reconstruction $\mathbf{x}=Q[\mathbf{x}]_Q$.
- Parseval: $\|\mathbf{x}\|=\|Q^\top\mathbf{x}\|$.
- Best rank-$k$ approximation in a subspace uses the first $k$ vectors of an orthonormal basis.
- Bessel: for orthonormal $\{\mathbf{q}_i\}_{i\le k}$, $\sum_{i\le k}(\mathbf{q}_i^\top\mathbf{x})^2\le\|\mathbf{x}\|^2$.
- Complex: $\mathbf{q}_i^H\mathbf{q}_j=\delta_{ij}$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.qr(A)` (reduced) returns $Q\in\mathbb{R}^{m\times n}$ orthonormal columns; `scipy.linalg.orth(A)` orthonormal basis of the column space; `np.linalg.eigh(S)` for symmetric $S$.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import orth

B = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])   # a non-orthogonal basis
Q, R = np.linalg.qr(B)
print("Q^T Q = I:", np.allclose(Q.T @ Q, np.eye(3)))

x = np.array([2.0, -1.0, 3.0])
c = Q.T @ x
print("coordinates:", c.round(4), "| reconstruct:", np.allclose(Q @ c, x), "| Parseval:", np.isclose(np.linalg.norm(c), np.linalg.norm(x)))

# truncation: projection onto first k basis vectors
k = 2
x_k = Q[:, :k] @ c[:k]
print("error^2 = dropped coordinate^2:", np.isclose(np.linalg.norm(x - x_k) ** 2, c[2] ** 2))

# Fourier basis is orthonormal (real cos/sin)
n = 8; t = np.arange(n)
F = np.column_stack([np.ones(n) / np.sqrt(n)] +
                    [np.sqrt(2 / n) * f(2 * np.pi * k_ * t / n) for k_ in range(1, n // 2) for f in (np.cos, np.sin)] +
                    [np.cos(np.pi * t) / np.sqrt(n)])
print("Fourier basis orthonormal:", np.allclose(F.T @ F, np.eye(n)))

# PCA axes are an orthonormal basis of eigenvectors
X = np.random.default_rng(0).normal(size=(200, 3)) @ np.array([[3, 0, 0], [1, 1, 0], [0, 1, 0.5]])
w, V = np.linalg.eigh(np.cov(X.T))
print("PCA axes orthonormal:", np.allclose(V.T @ V, np.eye(3)), "| variances:", w[::-1].round(3))

# orthonormal basis of a subspace of R^5
A = np.random.default_rng(1).normal(size=(5, 2)) @ np.random.default_rng(2).normal(size=(2, 4))
print("basis size equals rank:", orth(A).shape[1] == np.linalg.matrix_rank(A))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Calling an orthogonal (not normalized) set an orthonormal basis.
- Solving $B\mathbf{c}=\mathbf{x}$ when an orthonormal basis makes it $Q^\top\mathbf{x}$.
- Losing orthonormality through repeated numerical updates (re-orthonormalize).
- Using classical Gram-Schmidt (unstable) instead of modified GS or Householder.
- Mixing up $Q^\top Q$ and $QQ^\top$ for non-square $Q$.

## 9. Edge cases

- Orthonormal bases are not unique: any rotation/reflection gives another.
- Eigenvectors of repeated eigenvalues need explicit orthonormalization.
- Infinite-dimensional spaces use Hilbert bases and convergence in norm.
- Sign ambiguity: $\mathbf{q}_i\to-\mathbf{q}_i$ is equally valid (affects SVD/PCA outputs).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — the matrix $Q$ of an orthonormal basis is orthogonal
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/51 - Orthogonality|Orthogonality]] — orthogonality is half of the definition
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]] — projections via $QQ^\top$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/54 - Gram-Schmidt Process|Gram-Schmidt Process]] — Gram-Schmidt builds orthonormal bases
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — QR factorization
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/10 - Coordinates and Change of Basis|Coordinates and Change of Basis]] — coordinates in a basis
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD gives two orthonormal bases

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/51 - Orthogonality|Orthogonality]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
