---
title: "Spectral Theorem"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Spectral Theorem

## 1. What is it?

The **Spectral Theorem** says: a real symmetric matrix $A$ can be diagonalized by an orthogonal matrix. There exist an orthogonal $Q$ and a real diagonal $\Lambda$ with $A=Q\Lambda Q^\top$. Equivalently, $\mathbb{R}^n$ has an orthonormal basis of eigenvectors of $A$, and all eigenvalues are real. The complex version: a matrix is unitarily diagonalizable iff it is **normal** ($AA^H=A^HA$); Hermitian matrices have real eigenvalues.

Intuition: a symmetric matrix stretches space along perpendicular axes by real factors, with no rotation or shear.

## 2. Why does it exist?

It is the reason symmetric matrices (covariances, Hessians, kernels, Laplacians) are so well-behaved: guaranteed real spectrum, stable computation (`eigh`), definiteness read from eigenvalue signs, and optimal low-rank approximations. PCA, spectral clustering, kernel PCA, Gaussian processes, and second-order optimization all lean on it.

## 3. When should I use it?

- PCA and whitening.
- Classifying quadratic forms and critical points by Hessian eigenvalues.
- Spectral clustering via graph Laplacian eigenvectors.
- Spectral decomposition of kernels (Mercer).

## 4. How does it work?

**Why eigenvalues are real**: if $A\mathbf{v}=\lambda\mathbf{v}$ then $\bar{\mathbf{v}}^\top A\mathbf{v}=\lambda\|\mathbf{v}\|^2$ is real since $A$ is symmetric, so $\lambda$ is real.

**Why eigenvectors for distinct eigenvalues are orthogonal**: $\lambda_1\mathbf{v}_1\cdot\mathbf{v}_2=A\mathbf{v}_1\cdot\mathbf{v}_2=\mathbf{v}_1\cdot A\mathbf{v}_2=\lambda_2\mathbf{v}_1\cdot\mathbf{v}_2\Rightarrow(\lambda_1-\lambda_2)\mathbf{v}_1\cdot\mathbf{v}_2=0$.

**Rank-1 form**: $A=\sum_i\lambda_i\mathbf{q}_i\mathbf{q}_i^\top$. Definiteness: all $\lambda_i>0\iff A\succ0$.

**Rayleigh quotient**: $\lambda_{\min}\le\dfrac{\mathbf{x}^\top A\mathbf{x}}{\mathbf{x}^\top\mathbf{x}}\le\lambda_{\max}$.

## 5. Syntax, rules and mathematics

- $A=Q\Lambda Q^\top$, $Q^\top Q=I$, $\Lambda$ real.
- $f(A)=Qf(\Lambda)Q^\top$; $\|A\|_2=\max|\lambda_i|$; $\kappa_2=|\lambda|_{\max}/|\lambda|_{\min}$ for invertible $A$.
- Courant-Fischer: $\lambda_k=\min_{\dim S=k}\max_{\mathbf{x}\in S}R(\mathbf{x})$.
- Weyl: $|\lambda_i(A)-\lambda_i(B)|\le\|A-B\|_2$ (eigenvalues of symmetric matrices are well-conditioned).
- Interlacing for principal submatrices.
- Normal matrices: $A=U\Lambda U^H$ with possibly complex $\Lambda$.

**NumPy**: `np.linalg.eigh`, `scipy.linalg.eigh(A, B)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`eigh(a, UPLO='L')` reads only one triangle; make sure $A$ is truly symmetric. Eigenvalues are ascending; reverse for PCA ordering.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
B = rng.normal(size=(5, 5)); A = (B + B.T) / 2
w, Q = np.linalg.eigh(A)
print("real ascending:", w.round(3))
print("Q orthogonal:", np.allclose(Q.T @ Q, np.eye(5)), "| A = Q L Q^T:", np.allclose(Q @ np.diag(w) @ Q.T, A))
print("sum of rank-1 terms:", np.allclose(sum(w[i] * np.outer(Q[:, i], Q[:, i]) for i in range(5)), A))

# Rayleigh quotient bounds
x = rng.normal(size=(5, 1000)); r = np.einsum('ij,ik,kj->j', x, A, x) / np.einsum('ij,ij->j', x, x)
print("bounds hold:", w[0] - 1e-9 <= r.min() and r.max() <= w[-1] + 1e-9)

# Weyl: eigenvalues are stable under perturbation
E = 1e-3 * rng.normal(size=(5, 5)); E = (E + E.T) / 2
w2 = np.linalg.eigvalsh(A + E)
print("max shift:", np.abs(w2 - w).max().round(6), "<= ||E||_2:", np.linalg.norm(E, 2).round(6))

# non-symmetric matrices lack this guarantee
N = np.array([[1.0, 1000.0], [0.0, 1.0]])
Np = N + np.array([[0.0, 0.0], [1e-6, 0.0]])
print("non-normal eigenvalue shift:", np.abs(np.sort(np.linalg.eigvals(Np).real) - 1).max().round(4))

# classify critical points by Hessian eigenvalues
def classify(H):
    ev = np.linalg.eigvalsh(H)
    return "minimum" if np.all(ev > 0) else "maximum" if np.all(ev < 0) else "saddle" if ev.min() < 0 < ev.max() else "degenerate"
print(classify(np.diag([2.0, 3.0])), classify(np.diag([2.0, -1.0])), classify(-np.eye(2)))

# normal (non-symmetric) matrix: rotation is unitarily diagonalizable over C
R = np.array([[0.0, -1.0], [1.0, 0.0]])
print("normal:", np.allclose(R @ R.T, R.T @ R), "| eigenvalues:", np.linalg.eigvals(R))

# spectral clustering on a two-block graph
Adj = np.zeros((8, 8)); Adj[:4, :4] = 1; Adj[4:, 4:] = 1; np.fill_diagonal(Adj, 0); Adj[3, 4] = Adj[4, 3] = 1
Lg = np.diag(Adj.sum(1)) - Adj
fiedler = np.linalg.eigh(Lg)[1][:, 1]
print("clusters from Fiedler vector:", (fiedler > 0).astype(int))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Applying the theorem to non-symmetric matrices.
- Using `eig` and then assuming real orthogonal eigenvectors.
- Forgetting that eigenvectors within a repeated eigenvalue must be orthogonalized.
- Reading only one triangle (`eigh` default) when the matrix is not truly symmetric.
- Mixing symmetric (real) and Hermitian (complex) versions.

## 9. Edge cases

- Repeated eigenvalues: eigenspace of dimension $>1$, infinitely many orthonormal bases.
- Indefinite symmetric matrices: eigenvalues of both signs.
- Numerically asymmetric inputs ($A\neq A^\top$ by rounding): symmetrize first.
- Complex normal but non-Hermitian matrices have complex eigenvalues.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/18 - Symmetric Matrix|Symmetric Matrix]] — symmetric matrices are the setting
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigendecomposition with an orthogonal $Q$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — definiteness from eigenvalue signs
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/73 - Rayleigh Quotient|Rayleigh Quotient]] — Rayleigh quotient characterizes eigenvalues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD extends it to general matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/22 - Unitary and Hermitian Matrices|Unitary and Hermitian Matrices]] — Hermitian and normal matrices generalize it
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/78 - Eckart-Young Theorem|Eckart-Young Theorem]] — optimal low-rank approximations use it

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/60 - Diagonalization|Diagonalization]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
