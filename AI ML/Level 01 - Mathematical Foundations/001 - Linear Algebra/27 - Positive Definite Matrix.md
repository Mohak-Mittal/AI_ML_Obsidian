---
title: "Positive Definite Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Positive Definite Matrix

## 1. What is it?

A symmetric matrix $A\in\mathbb{R}^{n\times n}$ is **positive definite (PD)**, written $A\succ0$, if $\mathbf{x}^\top A\mathbf{x}>0$ for every nonzero $\mathbf{x}$. Equivalently all eigenvalues are strictly positive, all leading principal minors are positive, and $A=B^\top B$ for some invertible $B$ (Cholesky: $A=LL^\top$ with positive diagonal).

Intuition: the quadratic bowl $f(\mathbf{x})=\mathbf{x}^\top A\mathbf{x}$ curves upward in every direction and has a unique minimum at $\mathbf{0}$. PD matrices are the matrix analog of positive numbers: they define valid distances, energies and covariances.

## 2. Why does it exist?

PD matrices guarantee a unique minimizer of quadratic problems, convexity (a Hessian $\succeq0$ means convex), valid covariance matrices, valid kernels, well-posed Gaussians, and stable Cholesky factorizations. Newton's method, ridge regression, Gaussian processes and Mahalanobis distances all assume PD.

## 3. When should I use it?

- Covariance matrices of non-degenerate Gaussians.
- Hessians at local minima; strongly convex objectives.
- Kernel matrices of strictly PD kernels.
- Ridge-regularized normal equations $X^\top X+\lambda I$.
- Defining inner products $\langle\mathbf{x},\mathbf{y}\rangle_A=\mathbf{x}^\top A\mathbf{y}$.

## 4. How does it work?

**Tests** (symmetric $A$): (1) all eigenvalues $>0$; (2) Cholesky succeeds; (3) all leading principal minors $>0$ (Sylvester's criterion); (4) $\mathbf{x}^\top A\mathbf{x}>0$.

Example: $A=\begin{pmatrix}2&-1\\-1&2\end{pmatrix}$: minors $2>0$, $\det=3>0$, eigenvalues $1,3$. PD. By contrast $\begin{pmatrix}1&2\\2&1\end{pmatrix}$ has eigenvalues $3,-1$: indefinite.

**Constructions**: $B^\top B$ with independent columns; $A+\lambda I$ with $\lambda>-\lambda_{\min}$; sums of PD matrices; $\sum_i\alpha_i\mathbf{v}_i\mathbf{v}_i^\top$ with spanning $\mathbf{v}_i$ and $\alpha_i>0$.

## 5. Syntax, rules and mathematics

- $A\succ0\Rightarrow A$ invertible, $A^{-1}\succ0$, $A^{1/2}$ exists.
- Cholesky: $A=LL^\top$, $L$ lower triangular with positive diagonal.
- Order: $A\succ B$ means $A-B\succ0$ (Loewner order).
- Diagonal entries positive; $|a_{ij}|<\sqrt{a_{ii}a_{jj}}$.
- $\det A>0$, $\operatorname{tr}A>0$.
- Condition number $\kappa=\lambda_{\max}/\lambda_{\min}$.
- Gradient descent on $\tfrac12\mathbf{x}^\top A\mathbf{x}$ converges linearly with rate depending on $\kappa$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.cholesky(A)` raises `LinAlgError` if not PD (useful test). `np.linalg.eigvalsh(A).min() > tol`. For nearly-PD matrices, `A + eps*np.eye(n)` ("jitter") is standard in Gaussian processes.

## 7. My practical examples

```python
import numpy as np

A = np.array([[2.0, -1.0], [-1.0, 2.0]])
print("eigs:", np.linalg.eigvalsh(A))
L = np.linalg.cholesky(A)
print("Cholesky L:\n", L.round(4), "| L L^T = A:", np.allclose(L @ L.T, A))

def is_pd(M):
    try:
        np.linalg.cholesky(M); return True
    except np.linalg.LinAlgError:
        return False
print("PD tests:", is_pd(A), is_pd(np.array([[1.0, 2.0], [2.0, 1.0]])))

# quadratic form positive for random x
x = np.random.default_rng(0).normal(size=(1000, 2))
print("min x^T A x over samples:", np.min(np.einsum('ij,jk,ik->i', x, A, x)) > 0)

# B^T B is PSD, PD when B has full column rank
B = np.random.default_rng(1).normal(size=(5, 3))
G = B.T @ B
print("B^T B PD:", is_pd(G))

# regularization / jitter fixes near-singular kernels
X = np.linspace(0, 1, 30)[:, None]
K = np.exp(-0.5 * ((X - X.T) / 0.3) ** 2)
print("RBF kernel PD without jitter?", is_pd(K), "| with jitter 1e-6:", is_pd(K + 1e-6 * np.eye(30)))

# matrix square root and inverse stay PD
w, V = np.linalg.eigh(A)
sqrtA = V @ np.diag(np.sqrt(w)) @ V.T
print("sqrt(A)^2 = A:", np.allclose(sqrtA @ sqrtA, A), "| inv PD:", is_pd(np.linalg.inv(A)))

# gradient descent speed depends on condition number
def gd(Amat, steps=100):
    x = np.ones(len(Amat)); lr = 1 / np.linalg.eigvalsh(Amat).max()
    for _ in range(steps): x = x - lr * (Amat @ x)
    return np.linalg.norm(x)
print("well-cond:", gd(np.diag([1.0, 2.0])), "| ill-cond:", gd(np.diag([1.0, 100.0])))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Testing only the diagonal (positive diagonal does not imply PD).
- Applying the test to a non-symmetric matrix; first symmetrize.
- Relying on positive determinant alone ($\det>0$ with two negative eigenvalues).
- Confusing PD with "all entries positive".
- Ignoring that numerical error can make a PSD covariance slightly indefinite.

## 9. Edge cases

- PSD vs PD: zero eigenvalues make $A$ only PSD (singular).
- Matrices with a tiny negative eigenvalue due to rounding: add jitter or clip eigenvalues.
- Non-symmetric $A$ with $\mathbf{x}^\top A\mathbf{x}>0$ is "positive definite" in the weak sense, but spectral properties differ.
- Complex case uses Hermitian PD.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/28 - Positive Semidefinite Matrix|Positive Semidefinite Matrix]] — positive semidefinite relaxes strict positivity
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/66 - Cholesky Decomposition|Cholesky Decomposition]] — Cholesky factorization exists exactly for PD matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]] — spectral theorem gives positive eigenvalues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]] — PD means the quadratic form is positive
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — condition number from extreme eigenvalues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/50 - Mahalanobis Distance|Mahalanobis Distance]] — Mahalanobis distance uses a PD matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/18 - Symmetric Matrix|Symmetric Matrix]] — PD matrices are symmetric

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/26 - Block Matrices|Block Matrices]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/28 - Positive Semidefinite Matrix|Positive Semidefinite Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
