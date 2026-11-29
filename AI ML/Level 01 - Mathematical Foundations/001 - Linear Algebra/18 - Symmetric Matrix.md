---
title: "Symmetric Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Symmetric Matrix

## 1. What is it?

A square matrix $A$ is **symmetric** if $A=A^\top$, i.e. $a_{ij}=a_{ji}$. The matrix is a mirror image across its main diagonal. Real symmetric matrices have special, well-behaved structure.

Intuition: symmetric matrices describe quantities that are the same in both directions, like distances, covariances, similarities, and second derivatives. Geometrically they stretch space along **perpendicular** axes.

## 2. Why does it exist?

Symmetric matrices appear everywhere in ML: covariance matrices, Gram/kernel matrices, Hessians, adjacency matrices of undirected graphs, normal-equation matrices $X^\top X$. The **Spectral Theorem** guarantees real eigenvalues and orthonormal eigenvectors, making PCA, quadratic optimization and stability analysis tractable.

## 3. When should I use it?

- Covariance and correlation matrices.
- Kernel (Gram) matrices $K_{ij}=k(\mathbf{x}_i,\mathbf{x}_j)$.
- Hessian of a twice-differentiable function (Schwarz's theorem).
- Undirected graph adjacency and Laplacian matrices.
- Quadratic forms $\mathbf{x}^\top A\mathbf{x}$ (only the symmetric part matters).

## 4. How does it work?

$A=\begin{pmatrix}2&-1\\-1&3\end{pmatrix}$ is symmetric. **Constructing symmetric matrices**: $B+B^\top$, $B^\top B$, $BB^\top$, $\tfrac12(B+B^\top)$ for any $B$.

**Structure**: $n(n+1)/2$ independent entries. **Quadratic form**: $\mathbf{x}^\top A\mathbf{x}=\mathbf{x}^\top\tfrac{A+A^\top}2\mathbf{x}$, so antisymmetric parts contribute nothing.

**Spectral theorem preview**: $A=Q\Lambda Q^\top$ with orthogonal $Q$ and real diagonal $\Lambda$.

## 5. Syntax, rules and mathematics

- $A=A^\top$; sum and scalar multiples of symmetric matrices are symmetric; product $AB$ is symmetric iff $AB=BA$.
- $A^{-1}$ is symmetric if it exists; $A^k$ symmetric.
- All eigenvalues are real; eigenvectors of distinct eigenvalues are orthogonal.
- $\operatorname{tr}A=\sum\lambda_i$, $\det A=\prod\lambda_i$.
- $\|A\|_2=\max|\lambda_i|$.
- Definiteness is defined through $\mathbf{x}^\top A\mathbf{x}$.

**NumPy**: `np.allclose(A, A.T)`, `np.linalg.eigh(A)` (use `eigh` not `eig`), `scipy.linalg.eigh`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.eigh(A, UPLO='L')` uses only the lower/upper triangle, returns eigenvalues in **ascending** order and orthonormal eigenvectors as columns. `np.linalg.eigvalsh` for only eigenvalues.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
B = rng.normal(size=(4, 4))
A = (B + B.T) / 2
print("symmetric:", np.allclose(A, A.T))

w, Q = np.linalg.eigh(A)
print("eigenvalues real/ascending:", w)
print("orthonormal Q:", np.allclose(Q.T @ Q, np.eye(4)), "| A = Q L Q^T:", np.allclose(Q @ np.diag(w) @ Q.T, A))

# quadratic form ignores the skew part
x = rng.normal(size=4)
print("x^T B x == x^T sym(B) x:", np.isclose(x @ B @ x, x @ ((B + B.T) / 2) @ x))

# product of symmetric matrices is symmetric only if they commute
C = (rng.normal(size=(4, 4)) + rng.normal(size=(4, 4)).T) / 2
print("A C symmetric?", np.allclose(A @ C, (A @ C).T))

# Gram and covariance are symmetric
X = rng.normal(size=(100, 3)); cov = np.cov(X.T)
print("cov symmetric:", np.allclose(cov, cov.T))

# numerical asymmetry fix before eigh
M = A + 1e-12 * rng.normal(size=(4, 4))
M = (M + M.T) / 2
print("fixed:", np.allclose(M, M.T))

# Hessian of f(x,y)=x^2 y + y^3 is symmetric
def hess(x, y): return np.array([[2 * y, 2 * x], [2 * x, 6 * y]])
print(hess(1.0, 2.0))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `eig` on a symmetric matrix and getting complex noise or unsorted/non-orthogonal vectors; use `eigh`.
- Assuming $AB$ is symmetric when $A,B$ are.
- Assuming exact symmetry after floating-point computation.
- Forgetting that a symmetric matrix need not be positive definite.
- Thinking a symmetric matrix has distinct eigenvalues (repeated ones are allowed; eigenvectors still orthogonalizable).

## 9. Edge cases

- Diagonal matrices are symmetric; $I$ and $0$ too.
- Repeated eigenvalues: eigenspace has dimension $>1$, any orthonormal basis of it works.
- Complex analog is Hermitian ($A=A^H$), not symmetric.
- Ill-conditioned symmetric matrices amplify rounding error in the smallest eigenvalues.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/15 - Transpose|Transpose]] — defined via the transpose
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — positive definite matrices are symmetric
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]] — Spectral Theorem applies to symmetric matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]] — quadratic forms depend only on the symmetric part
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/22 - Unitary and Hermitian Matrices|Unitary and Hermitian Matrices]] — Hermitian matrices extend symmetry to complex
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/19 - Skew-Symmetric Matrix|Skew-Symmetric Matrix]] — skew-symmetric is the antisymmetric counterpart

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/17 - Diagonal Matrix|Diagonal Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/19 - Skew-Symmetric Matrix|Skew-Symmetric Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
