---
title: "Positive Semidefinite Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Positive Semidefinite Matrix

## 1. What is it?

A symmetric matrix $A$ is **positive semidefinite (PSD)**, written $A\succeq0$, if $\mathbf{x}^\top A\mathbf{x}\ge0$ for all $\mathbf{x}$. Equivalently all eigenvalues are $\ge0$ and $A=B^\top B$ for some $B$ (possibly rank-deficient). Negative semidefinite, indefinite and negative definite matrices are the other cases.

Intuition: a bowl that may be flat along some directions (a trough). PSD matrices encode "non-negative energy" and are the boundary of the PD cone.

## 2. Why does it exist?

Covariance and Gram matrices are always PSD. Valid kernels are exactly the functions producing PSD Gram matrices (Mercer). Convex quadratics, semidefinite programs (SDP), Laplacians of graphs, and many regularizers are PSD. Knowing that $X^\top X\succeq0$ guarantees that least-squares is convex.

## 3. When should I use it?

- Covariance matrices (always PSD), including degenerate ones.
- Kernel/Gram matrices.
- Graph Laplacians ($L\succeq0$).
- Convex relaxations/SDP and matrix completion (nuclear norm).
- Checking convexity of a quadratic loss via its Hessian.

## 4. How does it work?

$X^\top X$ is PSD because $\mathbf{v}^\top X^\top X\mathbf{v}=\|X\mathbf{v}\|^2\ge0$. It is PD iff $X$ has full column rank.

**Examples**: $\begin{pmatrix}1&1\\1&1\end{pmatrix}$ is PSD with eigenvalues $2,0$. Outer product $\mathbf{v}\mathbf{v}^\top$ is PSD rank 1.

**PSD cone**: the set of PSD matrices is a convex cone, closed under addition and positive scaling. Projection of a symmetric matrix onto the cone: clip negative eigenvalues to zero.

## 5. Syntax, rules and mathematics

- $A\succeq0\iff\lambda_i(A)\ge0\iff A=B^\top B$.
- Principal submatrices are PSD; diagonal $\ge0$.
- $A\succeq0$ and $\mathbf{x}^\top A\mathbf{x}=0\Rightarrow A\mathbf{x}=\mathbf{0}$.
- Unique PSD square root $A^{1/2}$.
- Schur product theorem: $A,B\succeq0\Rightarrow A\circ B\succeq0$.
- Trace inequality: $\operatorname{tr}(AB)\ge0$ for $A,B\succeq0$.
- Nearest PSD matrix (Frobenius): eigen-clip.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.eigvalsh(A) >= -tol` for the test with tolerance. `scipy.linalg.sqrtm(A)` for the square root. For Gram matrices use `X @ X.T`.

## 7. My practical examples

```python
import numpy as np

def nearest_psd(A):
    A = (A + A.T) / 2
    w, V = np.linalg.eigh(A)
    return V @ np.diag(np.clip(w, 0, None)) @ V.T

rng = np.random.default_rng(0)
X = rng.normal(size=(4, 6))         # fewer samples than features -> rank deficient
G = X.T @ X                          # 6x6, rank 4
print("rank:", np.linalg.matrix_rank(G), "| min eig:", np.linalg.eigvalsh(G).min().round(10))

# any v: v^T G v = ||Xv||^2 >= 0
v = rng.normal(size=6)
print("v^T G v:", v @ G @ v, "= |Xv|^2:", np.linalg.norm(X @ v) ** 2)

# Schur (Hadamard) product theorem
H = G * (X.T @ X + np.eye(6))
print("Hadamard product PSD:", np.linalg.eigvalsh(H).min() >= -1e-9)

# project an indefinite matrix onto the PSD cone
M = np.array([[1.0, 2.0], [2.0, 1.0]])
P = nearest_psd(M)
print("eig before:", np.linalg.eigvalsh(M), "| after:", np.linalg.eigvalsh(P).round(6))

# empirical covariance is PSD even when singular
C = np.cov(X.T)
print("cov min eig >= 0:", np.linalg.eigvalsh(C).min() > -1e-12)

# graph Laplacian is PSD with a zero eigenvalue
A = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], float)
Lp = np.diag(A.sum(1)) - A
print("Laplacian eigs:", np.linalg.eigvalsh(Lp).round(6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Believing a matrix with negative entries cannot be PSD (it can; e.g. $\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$).
- Testing eigenvalues with an exact `>= 0` check in floating point.
- Passing a PSD-but-singular matrix to Cholesky (use pivoted/jitter).
- Assuming $AB$ is PSD when $A,B$ are (not generally symmetric).
- Using `np.linalg.eig` for symmetric matrices instead of `eigh`.

## 9. Edge cases

- Zero matrix is PSD; any projection matrix is PSD.
- Rank-deficient covariance when $N<d$.
- Complex case: Hermitian PSD.
- Numerical covariance may be slightly indefinite: apply eigen-clipping or add jitter.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — positive definite is the strict version
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — singular values squared are PSD eigenvalues
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/66 - Cholesky Decomposition|Cholesky Decomposition]] — Cholesky for PD (pivoted for PSD)
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/42 - Hadamard Product|Hadamard Product]] — Hadamard products preserve PSD
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/44 - Vector Norms|Vector Norms]] — nuclear norm and PSD cone in optimization
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]] — quadratic forms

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
