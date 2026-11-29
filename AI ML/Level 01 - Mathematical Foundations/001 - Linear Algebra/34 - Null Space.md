---
title: "Null Space"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Null Space

## 1. What is it?

The **null space** (kernel) of $A\in\mathbb{R}^{m\times n}$ is $\mathcal{N}(A)=\{\mathbf{x}\in\mathbb{R}^n:A\mathbf{x}=\mathbf{0}\}$: all inputs that $A$ sends to zero. Its dimension is the **nullity**. The **left null space** is $\mathcal{N}(A^\top)$.

Intuition: the null space is the information $A$ throws away. If $A\mathbf{x}=\mathbf{b}$ has a solution, you can add any null-space vector to it and still have a solution: that freedom is the set of "free variables".

## 2. Why does it exist?

Null spaces explain non-uniqueness of solutions, multicollinearity, degrees of freedom, symmetries, invariances and the freedom in underdetermined systems (more parameters than equations, as in overparameterized networks where minimum-norm solutions are chosen). Gradient descent from zero stays in the row space, which is why it finds minimum-norm interpolators.

## 3. When should I use it?

- Describing the full solution set of $A\mathbf{x}=\mathbf{b}$: $\mathbf{x}=\mathbf{x}_p+\mathbf{n}$, $\mathbf{n}\in\mathcal{N}(A)$.
- Finding redundant feature combinations.
- Eigenvectors for $\lambda=0$.
- Constraints and gauge freedom in optimization.

## 4. How does it work?

**Finding it**: row-reduce $[A|\mathbf{0}]$ to RREF; each free variable yields one basis vector.

**Example**: $A=\begin{pmatrix}1&2&1\\2&4&0\end{pmatrix}$. RREF has pivots in columns 1 and 3; $x_2$ is free; $x_3=0$, $x_1=-2x_2$. Null space basis: $(-2,1,0)$. Nullity 1; rank 2; $2+1=3=n$.

**Complete solution** of $A\mathbf{x}=\mathbf{b}$: one particular solution plus the whole null space (an affine subspace).

## 5. Syntax, rules and mathematics

- $\mathcal{N}(A)=\mathcal{R}(A)^\perp$; $\mathcal{N}(A^\top)=\mathcal{C}(A)^\perp$.
- $\dim\mathcal{N}(A)=n-\operatorname{rank}A$.
- $\mathcal{N}(A)=\{\mathbf{0}\}\iff$ columns independent $\iff$ solutions are unique.
- $\mathcal{N}(A^\top A)=\mathcal{N}(A)$.
- Via SVD: right singular vectors with zero singular value.
- Minimum-norm solution: $\mathbf{x}^+=A^+\mathbf{b}\in\mathcal{R}(A)$.

**SciPy**: `scipy.linalg.null_space(A, rcond=None)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`null_space(A, rcond=None)` returns orthonormal basis columns; the shape is `(n, nullity)`. If nullity is 0 the result has shape `(n, 0)`.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import null_space
import sympy as sp

A = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 0.0]])
N = null_space(A)
print("null basis:\n", N.round(4), "| A N = 0:", np.allclose(A @ N, 0))
print("exact basis (sympy):", [list(v) for v in sp.Matrix(A.astype(int)).nullspace()])

# full solution = particular + null
b = np.array([3.0, 4.0])
xp = np.linalg.lstsq(A, b, rcond=None)[0]       # min-norm particular solution
for t in [0, 1.5, -2]:
    x = xp + t * N[:, 0]
    print(f"t={t:>4}: residual {np.linalg.norm(A @ x - b):.2e}")

# min-norm solution lives in the row space
print("xp ⟂ null space:", np.allclose(N.T @ xp, 0))

# multicollinearity: collinear features create a null vector
rng = np.random.default_rng(0)
X = rng.normal(size=(50, 3)); X = np.column_stack([X, X[:, 0] + X[:, 1]])
nvec = null_space(X)[:, 0]
print("dependency among features:", (nvec / np.abs(nvec).max()).round(3))

# N(A^T A) = N(A)
print("nullity of A^T A equals nullity of A:", null_space(A.T @ A).shape[1] == N.shape[1])

# overparameterized least squares: GD from 0 gives the min-norm solution
w = np.zeros(3)
for _ in range(20000): w -= 0.01 * A.T @ (A @ w - b)
print("GD solution equals min-norm:", np.allclose(w, xp, atol=1e-6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Looking for the null space of the wrong matrix ($A$ vs $A^\top$).
- Forgetting the zero vector is always in the null space (trivial null space is $\{\mathbf{0}\}$).
- Treating the null space as a single vector instead of a subspace.
- Basis from RREF: forgetting to write the free variables as parameters.
- Numerical tolerance problems for near-singular matrices.

## 9. Edge cases

- Square invertible $A$: null space is trivial.
- Wide matrices ($m<n$) always have nonzero null space.
- Nullity can be large for sparse/structured matrices.
- Different bases of the same null space are all valid.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — row space is the orthogonal complement of the null space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/35 - Rank-Nullity Theorem|Rank-Nullity Theorem]] — rank-nullity counts its dimension
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — free variables give the full solution set
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/69 - Pseudoinverse|Pseudoinverse]] — pseudoinverse selects the minimum-norm solution
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/08 - Linear Independence|Linear Independence]] — trivial null space means independent columns
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — null space of $A-\lambda I$ is the eigenspace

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/35 - Rank-Nullity Theorem|Rank-Nullity Theorem]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
