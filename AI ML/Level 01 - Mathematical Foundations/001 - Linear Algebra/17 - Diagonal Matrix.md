---
title: "Diagonal Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Diagonal Matrix

## 1. What is it?

A **diagonal matrix** has nonzero entries only on its main diagonal: $D=\operatorname{diag}(d_1,\dots,d_n)$, $D_{ij}=0$ for $i\neq j$. It scales each coordinate axis independently: $D\mathbf{x}=(d_1x_1,\dots,d_nx_n)$.

Intuition: no mixing between coordinates, just per-axis stretching, shrinking or flipping. Everything about $D$ can be read off the diagonal.

## 2. Why does it exist?

Diagonal matrices are the simplest nontrivial matrices and the goal of many decompositions: eigendecomposition $A=PDP^{-1}$ and SVD $A=U\Sigma V^\top$ both reduce a matrix to a diagonal core. They are cheap ($O(n)$ storage and multiply), numerically friendly, and appear as feature scalers, Adam/AdaGrad preconditioners, diagonal covariances (Naive Bayes, diagonal Gaussians) and layer-norm gains.

## 3. When should I use it?

- Per-feature scaling and standardization.
- Diagonal approximations of Hessians/covariances (Adam, Fisher approximations).
- Efficient powers and functions: $D^k=\operatorname{diag}(d_i^k)$, $e^D=\operatorname{diag}(e^{d_i})$.
- Representing eigenvalues/singular values.

## 4. How does it work?

$D=\operatorname{diag}(2,-1,0.5)$ maps $(1,2,4)\mapsto(2,-2,2)$. 

**Products**: $D_1D_2=\operatorname{diag}(d^{(1)}_id^{(2)}_i)$, commutative among diagonals. **Left-multiplying** $DA$ scales the *rows* of $A$ by $d_i$; **right-multiplying** $AD$ scales the *columns* by $d_j$.

**Inverse**: $D^{-1}=\operatorname{diag}(1/d_i)$ if all $d_i\neq0$. 

**Cost**: computing $D\mathbf{x}$ is elementwise $O(n)$, no matrix needed.

## 5. Syntax, rules and mathematics

- $\det D=\prod d_i$; $\operatorname{tr}D=\sum d_i$; eigenvalues are $d_i$ with eigenvectors $\mathbf{e}_i$.
- $\operatorname{rank}D=\#\{d_i\neq0\}$.
- $D^\top=D$; $D^{-1}=\operatorname{diag}(1/d_i)$; $f(D)=\operatorname{diag}(f(d_i))$.
- $\|D\|_2=\max|d_i|$, $\|D\|_F=\sqrt{\sum d_i^2}$.
- $DA$ scales rows, $AD$ scales columns.

**NumPy**: `np.diag(v)` builds from a vector; `np.diag(A)` extracts the diagonal; `np.diag(v, k)` for off-diagonals; `scipy.sparse.diags`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.diag(v, k=0)`: if `v` is 1-D builds a matrix, if 2-D extracts the $k$-th diagonal. Prefer broadcasting (`A * d[:, None]`, `A * d[None, :]`) to avoid forming dense $D$.

## 7. My practical examples

```python
import numpy as np

d = np.array([2.0, -1.0, 0.5])
D = np.diag(d)
x = np.array([1.0, 2.0, 4.0])
print("Dx:", D @ x, "| d*x:", d * x)

A = np.arange(9.0).reshape(3, 3)
print("DA scales rows :", np.allclose(D @ A, A * d[:, None]))
print("AD scales cols :", np.allclose(A @ D, A * d[None, :]))

print("inverse:", np.diag(np.linalg.inv(D)), "| 1/d:", 1 / d)
print("det:", np.linalg.det(D), "| prod:", d.prod())
print("expm via diag:", np.diag(np.exp(d)))
print("diag commute:", np.allclose(D @ np.diag([3., 4, 5]), np.diag([3., 4, 5]) @ D))

# eigen-structure
w, V = np.linalg.eig(D)
print("eig:", w)

# feature standardization as a diagonal scaling
X = np.random.default_rng(0).normal(5, [1, 10, 0.1], size=(100, 3))
S = np.diag(1 / X.std(axis=0))
print("scaled stds:", ((X - X.mean(0)) @ S).std(0).round(3))

# memory-efficient: sparse diagonal
from scipy.sparse import diags
print(diags(d).toarray())
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Building a full dense $D$ for millions of entries; use broadcasting or sparse.
- Confusing `np.diag(v)` (construct) with `np.diag(A)` (extract).
- Mixing up row- vs column-scaling for $DA$ vs $AD$.
- Inverting a diagonal with zeros.
- Assuming diagonal matrices commute with *all* matrices (they do not).

## 9. Edge cases

- Zero diagonal entries make $D$ singular.
- Negative diagonals flip axes (reflections).
- Rectangular "diagonal" matrices appear in SVD ($\Sigma\in\mathbb{R}^{m\times n}$).
- Tiny diagonal values make $D^{-1}$ huge (ill conditioning).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/16 - Identity Matrix|Identity Matrix]] — the identity is the simplest diagonal matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/59 - Eigendecomposition|Eigendecomposition]] — eigendecomposition produces a diagonal matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD has a diagonal middle factor
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/42 - Hadamard Product|Hadamard Product]] — Hadamard products act like diagonal scalings
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/24 - Sparse Matrix|Sparse Matrix]] — diagonal matrices are sparse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — ratio of extreme diagonal entries is the condition number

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/16 - Identity Matrix|Identity Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/18 - Symmetric Matrix|Symmetric Matrix]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
