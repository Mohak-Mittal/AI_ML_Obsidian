---
title: "Rank"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Rank

## 1. What is it?

The **rank** of a matrix $A\in\mathbb{R}^{m\times n}$ is the dimension of its column space: the number of linearly independent columns, which equals the number of linearly independent rows (row rank = column rank), the number of nonzero singular values, and the number of pivots after Gaussian elimination.

Intuition: rank is the number of genuinely independent directions the matrix produces. A rank-1 matrix maps everything onto a single line; full rank means no information is lost (up to dimension limits).

## 2. Why does it exist?

Rank tells you whether $A\mathbf{x}=\mathbf{b}$ is solvable, whether the solution is unique, how redundant your features are, and how compressible data is. Low-rank structure is the central idea behind PCA, matrix factorization/recommenders, LoRA fine-tuning, attention approximations and model compression.

## 3. When should I use it?

- Detecting multicollinearity and redundant features.
- Determining solvability and uniqueness of linear systems.
- Compressing models/data with low-rank factorizations (SVD, LoRA).
- Matrix completion (recommender systems) under a low-rank assumption.

## 4. How does it work?

**Computing**: row-reduce and count pivots; or count singular values above a tolerance. Numerically use SVD.

**Full rank**: $\operatorname{rank}A=\min(m,n)$. For square $A$, full rank $\iff$ invertible.

**Example**: $\begin{pmatrix}1&2\\2&4\end{pmatrix}$ has rank 1 (second row $=2\times$ first). $\begin{pmatrix}1&0&1\\0&1&1\end{pmatrix}$ has rank 2.

**Solvability**: $A\mathbf{x}=\mathbf{b}$ is consistent iff $\operatorname{rank}A=\operatorname{rank}[A|\mathbf{b}]$; solution unique iff $\operatorname{rank}A=n$.

## 5. Syntax, rules and mathematics

- $\operatorname{rank}A\le\min(m,n)$; $\operatorname{rank}A=\operatorname{rank}A^\top=\operatorname{rank}A^\top A=\operatorname{rank}AA^\top$.
- $\operatorname{rank}(AB)\le\min(\operatorname{rank}A,\operatorname{rank}B)$.
- $\operatorname{rank}(A+B)\le\operatorname{rank}A+\operatorname{rank}B$.
- Sylvester: $\operatorname{rank}A+\operatorname{rank}B-n\le\operatorname{rank}(AB)$.
- Rank-nullity: $\operatorname{rank}A+\dim\mathcal{N}(A)=n$.
- Rank-1 matrix: $A=\mathbf{u}\mathbf{v}^\top$.
- Rank equals number of nonzero singular values.

**NumPy**: `np.linalg.matrix_rank(A, tol=None)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.matrix_rank(A, tol=None)` uses SVD with default tolerance $\sigma_{\max}\cdot\max(m,n)\cdot\varepsilon$. For noisy data choose `tol` deliberately or inspect singular values.

## 7. My practical examples

```python
import numpy as np

A = np.array([[1.0, 2.0], [2.0, 4.0]])
print("rank A:", np.linalg.matrix_rank(A), "| singular values:", np.linalg.svd(A, compute_uv=False).round(10))

# rank-1 outer product
u, v = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0])
R1 = np.outer(u, v)
print("rank of outer product:", np.linalg.matrix_rank(R1))

# rank of products
rng = np.random.default_rng(0)
B, C = rng.normal(size=(5, 2)), rng.normal(size=(2, 7))
print("rank(BC):", np.linalg.matrix_rank(B @ C), "<= min(2,2)")

# rank(A^T A) = rank(A)
X = rng.normal(size=(10, 3)); X[:, 2] = X[:, 0] + X[:, 1]
print("rank X, X^T X:", np.linalg.matrix_rank(X), np.linalg.matrix_rank(X.T @ X))

# rank-nullity
from scipy.linalg import null_space
print("rank + nullity = n:", np.linalg.matrix_rank(X) + null_space(X).shape[1])

# noisy data: numerical rank depends on tolerance
Xn = X + 1e-6 * rng.normal(size=X.shape)
sv = np.linalg.svd(Xn, compute_uv=False)
print("singular values:", sv.round(8))
print("rank (default tol):", np.linalg.matrix_rank(Xn), "| rank (tol=1e-3):", np.linalg.matrix_rank(Xn, tol=1e-3))

# low-rank structure of an image-like matrix
T = np.outer(np.sin(np.linspace(0, 3, 40)), np.cos(np.linspace(0, 3, 30))) + 0.01 * rng.normal(size=(40, 30))
s = np.linalg.svd(T, compute_uv=False)
print("energy in first singular value:", (s[0] ** 2 / (s ** 2).sum()).round(4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Exact rank tests on floating-point/noisy data; always think in terms of tolerance.
- Mixing row rank and column rank (they are equal, but the spaces differ).
- Assuming rank equals the number of nonzero rows of the original matrix (use the echelon form).
- Believing $\operatorname{rank}(AB)=\min(\ldots)$ always; it is only an upper bound.
- Forgetting that numerical rank may differ from exact rank.

## 9. Edge cases

- Zero matrix has rank 0; identity $I_n$ has rank $n$.
- A random Gaussian matrix has full rank with probability 1.
- Rank of a symmetric matrix equals the number of nonzero eigenvalues.
- Slight perturbations can increase rank (rank is lower-semicontinuous), so rank-deficient matrices are fragile.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/08 - Linear Independence|Linear Independence]] — independence of columns
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — column space dimension equals rank
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]] — null space dimension equals $n-$rank
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/35 - Rank-Nullity Theorem|Rank-Nullity Theorem]] — rank-nullity theorem
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD reveals rank through singular values
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/77 - Low-Rank Approximation|Low-Rank Approximation]] — low-rank approximation
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — full rank means invertible (square)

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/31 - Trace|Trace]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
