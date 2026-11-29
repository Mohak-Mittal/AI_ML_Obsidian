---
title: "Cholesky Decomposition"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Cholesky Decomposition

## 1. What is it?

The **Cholesky decomposition** of a symmetric positive definite (SPD) matrix is $A=LL^\top$ with $L$ lower triangular and positive diagonal (equivalently $A=R^\top R$ with $R=L^\top$ upper triangular). It is the matrix square root in triangular form.

Intuition: every SPD matrix is "$L$ times its own mirror image"; $L$ plays the role of $\sqrt{a}$ for a positive number $a$.

## 2. Why does it exist?

It is twice as fast as LU, needs no pivoting, is very stable, and doubles as a test for positive definiteness. It is used to solve SPD systems (normal equations, GP regression), sample from multivariate Gaussians ($\mathbf{x}=\boldsymbol\mu+L\mathbf{z}$), whiten data, compute log-determinants ($2\sum\log L_{ii}$), and parameterize covariance matrices in probabilistic models.

## 3. When should I use it?

- Gaussian process regression and Kalman filters.
- Sampling correlated Gaussian variables.
- Computing $\log\det\Sigma$ and Mahalanobis distances.
- Solving SPD systems (ridge regression, Newton steps with PD Hessians).

## 4. How does it work?

**Algorithm**: for $j=1..n$: $l_{jj}=\sqrt{a_{jj}-\sum_{k<j}l_{jk}^2}$; for $i>j$: $l_{ij}=\bigl(a_{ij}-\sum_{k<j}l_{ik}l_{jk}\bigr)/l_{jj}$. If a square root of a non-positive number appears, $A$ is not PD.

**Example**: $A=\begin{pmatrix}4&2\\2&3\end{pmatrix}$: $l_{11}=2$, $l_{21}=1$, $l_{22}=\sqrt{3-1}=\sqrt2$.

**Sampling**: if $\mathbf{z}\sim\mathcal{N}(0,I)$ then $L\mathbf{z}\sim\mathcal{N}(0,LL^\top)$.

## 5. Syntax, rules and mathematics

- Exists and is unique iff $A$ is SPD (with positive diagonal in $L$).
- Cost $\tfrac13n^3$ flops (half of LU).
- $\det A=(\prod l_{ii})^2$; $\log\det A=2\sum\log l_{ii}$.
- Solve $A\mathbf{x}=\mathbf{b}$: $L\mathbf{y}=\mathbf{b}$, $L^\top\mathbf{x}=\mathbf{y}$.
- Mahalanobis: $d^2=\|L^{-1}(\mathbf{x}-\boldsymbol\mu)\|^2$.
- $LDL^\top$ variant avoids square roots and handles indefinite (with pivoting).
- Rank-1 updates in $O(n^2)$.

**SciPy**: `cho_factor`, `cho_solve`, `cholesky(A, lower=True)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.cholesky(A)` returns lower $L$ (raises `LinAlgError` if not PD). `scipy.linalg.cho_factor(A)`/`cho_solve` for repeated solves. Add jitter `1e-6*I` for nearly singular kernel matrices.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

A = np.array([[4.0, 2.0], [2.0, 3.0]])
L = np.linalg.cholesky(A)
print("L:\n", L.round(4), "| L L^T = A:", np.allclose(L @ L.T, A))

# solve an SPD system and compute log-determinant
rng = np.random.default_rng(0)
B = rng.normal(size=(200, 200)); S = B @ B.T + 200 * np.eye(200); b = rng.normal(size=200)
c = cho_factor(S)
x = cho_solve(c, b)
print("solve ok:", np.allclose(S @ x, b), "| logdet:", (2 * np.log(np.diag(c[0])).sum()).round(4), "vs", np.linalg.slogdet(S)[1].round(4))

# sampling from a multivariate Gaussian
mu = np.array([1.0, -1.0]); Sigma = np.array([[2.0, 0.8], [0.8, 1.0]])
Lc = np.linalg.cholesky(Sigma)
samples = mu + rng.normal(size=(100000, 2)) @ Lc.T
print("sample mean:", samples.mean(0).round(3), "| sample cov:\n", np.cov(samples.T).round(3))

# Mahalanobis distance via a triangular solve
d = np.array([2.0, 0.0]) - mu
z = solve_triangular(Lc, d, lower=True)
print("Mahalanobis^2:", z @ z, "| direct:", d @ np.linalg.inv(Sigma) @ d)

# not PD -> error
try: np.linalg.cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))
except np.linalg.LinAlgError: print("indefinite matrix rejected")

# jitter for GP kernel matrices
X = np.linspace(0, 1, 50)[:, None]
K = np.exp(-0.5 * ((X - X.T) / 0.5) ** 2)
try: np.linalg.cholesky(K); print("no jitter works")
except np.linalg.LinAlgError: print("kernel needs jitter")
Lk = np.linalg.cholesky(K + 1e-6 * np.eye(50))
print("with jitter ok:", np.allclose(Lk @ Lk.T, K + 1e-6 * np.eye(50)))

# manual algorithm
def chol(A):
    n = len(A); L = np.zeros_like(A)
    for j in range(n):
        L[j, j] = np.sqrt(A[j, j] - L[j, :j] @ L[j, :j])
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]
    return L
print("manual matches:", np.allclose(chol(A), L))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Passing non-symmetric or non-PD matrices.
- Confusing lower and upper factors ($L$ vs $R=L^\top$).
- Forgetting jitter for kernel/covariance matrices.
- Computing explicit inverses of covariance matrices instead of triangular solves.
- Taking `sqrt` of the covariance matrix elementwise instead of using Cholesky.

## 9. Edge cases

- PSD (singular) matrices: Cholesky fails; use pivoted Cholesky, LDL, or jitter.
- Different square roots exist (symmetric $A^{1/2}$ vs Cholesky $L$): both satisfy $MM^\top=A$ but differ.
- Large condition numbers lose accuracy.
- Sparse Cholesky needs fill-reducing orderings.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — requires positive definiteness
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/64 - LU Decomposition|LU Decomposition]] — LU is the general-purpose relative
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — $R$ from QR of $X$ is the Cholesky factor of $X^\top X$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/50 - Mahalanobis Distance|Mahalanobis Distance]] — Mahalanobis distance and whitening
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — log-determinant of covariance matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/20 - Triangular Matrix|Triangular Matrix]] — triangular factors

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/67 - Schur Decomposition|Schur Decomposition]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
