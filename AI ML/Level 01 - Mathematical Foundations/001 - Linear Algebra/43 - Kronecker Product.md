---
title: "Kronecker Product"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Kronecker Product

## 1. What is it?

The **Kronecker product** $A\otimes B$ of $A\in\mathbb{R}^{m\times n}$ and $B\in\mathbb{R}^{p\times q}$ is the $mp\times nq$ block matrix
$$A\otimes B=\begin{pmatrix}a_{11}B&\cdots&a_{1n}B\\\vdots&\ddots&\vdots\\a_{m1}B&\cdots&a_{mn}B\end{pmatrix}.$$
It represents the tensor product of two linear maps: the action of "$A$ on one index and $B$ on another".

Intuition: replace every entry of $A$ by a scaled copy of $B$.

## 2. Why does it exist?

It gives structured, huge matrices from small ones: 2-D convolutions/separable filters, covariance of matrix-variate Gaussians, Kronecker-factored curvature (K-FAC), multi-dimensional DFT, graph products, and quantum multi-qubit gates. Its identity $(A\otimes B)\operatorname{vec}(X)=\operatorname{vec}(BXA^\top)$ turns matrix equations (Sylvester/Lyapunov) into linear systems.

## 3. When should I use it?

- K-FAC / Shampoo second-order optimizers.
- Multi-dimensional transforms: $F_2=F\otimes F$.
- Sylvester equations $AX+XB=C$.
- Separable priors and covariances; multi-qubit quantum gates.

## 4. How does it work?

$\begin{pmatrix}1&2\\3&4\end{pmatrix}\otimes\begin{pmatrix}0&1\\1&0\end{pmatrix}=\begin{pmatrix}0&1&0&2\\1&0&2&0\\0&3&0&4\\3&0&4&0\end{pmatrix}$.

**Key identity**: $\operatorname{vec}(AXB)=(B^\top\otimes A)\operatorname{vec}(X)$ with column-stacking vec. Never form $A\otimes B$ explicitly when you can compute $AXB^\top$ instead (cost $O(n^3)$ vs $O(n^6)$).

## 5. Syntax, rules and mathematics

- $(A\otimes B)(C\otimes D)=AC\otimes BD$ (mixed-product).
- $(A\otimes B)^\top=A^\top\otimes B^\top$; $(A\otimes B)^{-1}=A^{-1}\otimes B^{-1}$.
- $\operatorname{rank}(A\otimes B)=\operatorname{rank}A\operatorname{rank}B$; $\operatorname{tr}=\operatorname{tr}A\operatorname{tr}B$.
- $\det(A\otimes B)=\det(A)^p\det(B)^m$ for $A\in\mathbb{R}^{m\times m}$, $B\in\mathbb{R}^{p\times p}$.
- Eigenvalues are all products $\lambda_i(A)\mu_j(B)$; singular values likewise.
- Not commutative: $A\otimes B$ and $B\otimes A$ are permutation-similar.

**NumPy**: `np.kron(A, B)`, `scipy.linalg.kron`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.kron(A,B)` returns the dense matrix of size $(mp)\times(nq)$: memory grows quickly. Use `A @ X @ B.T` with reshaping for large problems. `vec` in NumPy: `X.flatten(order='F')` (column-stacking).

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import solve_sylvester

A = np.array([[1.0, 2.0], [3.0, 4.0]]); B = np.array([[0.0, 1.0], [1.0, 0.0]])
K = np.kron(A, B)
print(K.astype(int))

# properties
C, D = np.random.default_rng(0).normal(size=(2, 2)), np.random.default_rng(1).normal(size=(2, 2))
print("mixed product:", np.allclose(K @ np.kron(C, D), np.kron(A @ C, B @ D)))
print("inverse:", np.allclose(np.linalg.inv(K), np.kron(np.linalg.inv(A), np.linalg.inv(B))))
print("eigs are products:", np.allclose(np.sort(np.linalg.eigvals(K).real), np.sort(np.outer(np.linalg.eigvals(A).real, np.linalg.eigvals(B).real).ravel())))
print("det rule:", np.isclose(np.linalg.det(K), np.linalg.det(A) ** 2 * np.linalg.det(B) ** 2))

# vec identity: vec(A X B) = (B^T ⊗ A) vec(X), column-stacking vec
X = np.random.default_rng(2).normal(size=(2, 2))
vec = lambda M: M.flatten(order='F')
print("vec identity:", np.allclose(vec(A @ X @ B), np.kron(B.T, A) @ vec(X)))

# Sylvester equation AX + XB = Q via Kronecker (and via solver)
Q = np.eye(2)
n = 2
lhs = np.kron(np.eye(n), A) + np.kron(B.T, np.eye(n))
X1 = np.linalg.solve(lhs, vec(Q)).reshape(n, n, order='F')
print("Sylvester ok:", np.allclose(A @ X1 + X1 @ B, Q), "| scipy agrees:", np.allclose(solve_sylvester(A, B, Q), X1))

# efficient: apply (A ⊗ B) to a vector without forming it
Xm = np.random.default_rng(3).normal(size=(3, 4)); Am = np.random.default_rng(4).normal(size=(3, 3)); Bm = np.random.default_rng(5).normal(size=(4, 4))
fast = (Am @ Xm @ Bm.T).flatten()                    # row-major vec
slow = np.kron(Am, Bm) @ Xm.flatten()
print("fast equals slow:", np.allclose(fast, slow))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forming $A\otimes B$ for large matrices (memory explosion).
- Mixing row-major and column-major `vec` conventions (changes $B^\top\otimes A$ vs $A\otimes B$).
- Confusing Kronecker, Hadamard and outer products.
- Assuming it is commutative.
- Wrong determinant exponents.

## 9. Edge cases

- Kronecker with the identity gives block-diagonal or repeated-block structures: $I\otimes A$, $A\otimes I$.
- $\mathbf{u}\otimes\mathbf{v}=\operatorname{vec}(\mathbf{v}\mathbf{u}^\top)$ for vectors.
- Sparse Kronecker products: `scipy.sparse.kron`.
- Eigenvectors are Kronecker products of eigenvectors.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/41 - Outer Product|Outer Product]] — outer product is the Kronecker product of vectors
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/42 - Hadamard Product|Hadamard Product]] — Hadamard product is a different elementwise product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/26 - Block Matrices|Block Matrices]] — the result has block structure
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/84 - Tensors|Tensors]] — tensors are built with tensor products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/86 - Einstein Summation|Einstein Summation]] — Einstein summation handles contractions
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigendecomposition factors into Kronecker pieces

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/42 - Hadamard Product|Hadamard Product]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/44 - Vector Norms|Vector Norms]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
