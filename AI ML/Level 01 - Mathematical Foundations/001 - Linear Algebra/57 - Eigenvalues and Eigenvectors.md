---
title: "Eigenvalues and Eigenvectors"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Eigenvalues and Eigenvectors

## 1. What is it?

For a square matrix $A$, a nonzero vector $\mathbf{v}$ is an **eigenvector** with **eigenvalue** $\lambda$ if $A\mathbf{v}=\lambda\mathbf{v}$. The transformation $A$ acts on $\mathbf{v}$ by pure scaling: its direction is unchanged (or exactly reversed if $\lambda<0$). The set of all eigenvectors for a given $\lambda$ plus $\mathbf{0}$ is the **eigenspace** $\mathcal{N}(A-\lambda I)$. The set of eigenvalues is the **spectrum**.

Intuition: eigenvectors are the "natural axes" of a transformation; eigenvalues are the stretch factors along them. A shear, rotation or scaling each has a characteristic eigen-structure.

## 2. Why does it exist?

Eigen-analysis explains long-term behaviour of linear systems ($A^k\mathbf{x}$ is dominated by the largest $|\lambda|$), stability of dynamics and training, PCA (eigenvectors of covariance), PageRank (dominant eigenvector), spectral clustering (Laplacian eigenvectors), vibration modes, and curvature of loss surfaces (Hessian eigenvalues).

## 3. When should I use it?

- PCA and covariance analysis.
- Stability: all $|\lambda|<1$ means $A^k\to0$.
- Graph analysis: PageRank, spectral clustering, community detection.
- Hessian spectrum to understand optimization (sharpness, saddle points).

## 4. How does it work?

Example: $A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$. $A(1,1)^\top=3(1,1)^\top$ and $A(1,-1)^\top=1\cdot(1,-1)^\top$. Eigenvalues 3 and 1.

**Finding them**: solve $\det(A-\lambda I)=0$ for $\lambda$, then solve $(A-\lambda I)\mathbf{v}=\mathbf{0}$.

**Powers**: $A^k\mathbf{v}=\lambda^k\mathbf{v}$; for general $\mathbf{x}=\sum c_i\mathbf{v}_i$, $A^k\mathbf{x}=\sum c_i\lambda_i^k\mathbf{v}_i$.

**Rotations** by angle $\theta\neq0,\pi$ have no real eigenvectors; eigenvalues $e^{\pm i\theta}$.

## 5. Syntax, rules and mathematics

- $\sum\lambda_i=\operatorname{tr}A$, $\prod\lambda_i=\det A$.
- Eigenvalues of $A^k$: $\lambda^k$; of $A^{-1}$: $1/\lambda$; of $A+cI$: $\lambda+c$; of $A^\top$: same as $A$.
- Eigenvectors for distinct eigenvalues are linearly independent.
- Real symmetric: real eigenvalues, orthogonal eigenvectors.
- Triangular: eigenvalues are the diagonal entries.
- Spectral radius $\rho(A)=\max|\lambda_i|$; $\rho\le\|A\|$ for any induced norm.
- Algebraic vs geometric multiplicity: geometric $\le$ algebraic.
- Gershgorin: eigenvalues lie in discs centred at $a_{ii}$ with radius $\sum_{j\ne i}|a_{ij}|$.

**NumPy**: `np.linalg.eig`, `eigh` (symmetric), `eigvals`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.eig(A)` returns `(w, V)` with `V[:, i]` the eigenvector for `w[i]` (not sorted, possibly complex). `eigh` returns real ascending values for symmetric/Hermitian matrices. `scipy.sparse.linalg.eigs/eigsh` find a few eigenpairs of large sparse matrices.

## 7. My practical examples

```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])
w, V = np.linalg.eig(A)
print("eigenvalues:", w, "\neigenvectors (columns):\n", V.round(4))
for i in range(2):
    print(f"A v{i} = lambda v{i}:", np.allclose(A @ V[:, i], w[i] * V[:, i]))
print("trace/det check:", np.isclose(w.sum(), np.trace(A)), np.isclose(w.prod(), np.linalg.det(A)))

# powers are dominated by the largest eigenvalue
x = np.array([1.0, 0.0])
for k in (1, 5, 20):
    y = np.linalg.matrix_power(A, k) @ x; print(k, (y / np.linalg.norm(y)).round(4))

# rotation has complex eigenvalues
th = np.pi / 3; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
print("rotation eigenvalues:", np.linalg.eigvals(R).round(4), "| |lambda|:", np.abs(np.linalg.eigvals(R)).round(4))

# defective matrix: shear has one eigenvector
S = np.array([[1.0, 1.0], [0.0, 1.0]])
ws, Vs = np.linalg.eig(S)
print("shear eigenvalues:", ws, "| eigenvectors:\n", Vs.round(4), "(columns nearly parallel)")

# Gershgorin discs contain the eigenvalues
B = np.array([[10.0, 1.0, 0.5], [0.2, 5.0, 0.3], [0.1, 0.1, 1.0]])
centers = np.diag(B); radii = np.abs(B).sum(1) - np.abs(centers)
ok = all(any(abs(l - c) <= r + 1e-9 for c, r in zip(centers, radii)) for l in np.linalg.eigvals(B))
print("Gershgorin holds:", ok)

# PageRank as the dominant eigenvector of a stochastic matrix
Pm = np.array([[0, 0.5, 0.5], [1.0, 0, 0], [0.5, 0.5, 0]]).T
d = 0.85; G = d * Pm + (1 - d) / 3 * np.ones((3, 3))
ev, EV = np.linalg.eig(G); pr = np.real(EV[:, ev.real.argmax()]); pr /= pr.sum()
print("PageRank:", pr.round(4))

# Hessian eigenvalues classify critical points: f = x^2 - y^2 (saddle)
Hs = np.array([[2.0, 0.0], [0.0, -2.0]]); print("saddle eigs:", np.linalg.eigvalsh(Hs))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `eig` for symmetric matrices instead of `eigh` (loses orthogonality guarantees and sorting).
- Assuming eigenvalues are real or eigenvectors unique (any nonzero scalar multiple works).
- Assuming every matrix is diagonalizable (defective matrices exist).
- Ordering assumptions: `eig` does not sort eigenvalues.
- Ignoring that eigenvalues are very sensitive for non-normal matrices.

## 9. Edge cases

- Eigenvalue 0 means the matrix is singular.
- Repeated eigenvalues may have fewer independent eigenvectors than multiplicity (defective).
- Complex pairs for real matrices.
- Large non-normal matrices have pseudospectra far from the spectrum.
- Eigenvectors are only defined up to scale (and sign/phase).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/58 - Characteristic Polynomial|Characteristic Polynomial]] — eigenvalues are roots of the characteristic polynomial
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigendecomposition collects all eigenpairs
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/60 - Diagonalization|Diagonalization]] — diagonalization via eigenvectors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]] — spectral theorem for symmetric matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD generalizes eigen-analysis to any matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/82 - Power Iteration|Power Iteration]] — power iteration finds the dominant eigenpair
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/10 - Coordinates and Change of Basis|Coordinates and Change of Basis]] — eigenvectors form a natural basis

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/56 - Givens Rotations|Givens Rotations]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/58 - Characteristic Polynomial|Characteristic Polynomial]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
