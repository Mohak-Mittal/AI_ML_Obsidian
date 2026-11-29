---
title: "Orthogonality"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Orthogonality

## 1. What is it?

Two vectors $\mathbf{x},\mathbf{y}$ are **orthogonal** ($\mathbf{x}\perp\mathbf{y}$) if $\mathbf{x}\cdot\mathbf{y}=0$: they meet at a right angle. A set is **orthogonal** if every pair is orthogonal. Subspaces $U,W$ are orthogonal if every vector of $U$ is orthogonal to every vector of $W$. The **orthogonal complement** of a subspace $W$ is $W^\perp=\{\mathbf{v}:\mathbf{v}\cdot\mathbf{w}=0\ \forall\mathbf{w}\in W\}$.

Intuition: orthogonal directions carry completely independent information; moving along one does not change your position along the other.

## 2. Why does it exist?

Orthogonality makes problems decouple. Coordinates in an orthogonal basis are independent dot products; least-squares residuals are orthogonal to the model space; PCA components are orthogonal; the four fundamental subspaces come in orthogonal pairs. In ML, orthogonal features are uncorrelated-like, orthogonal weight matrices preserve signal norms, and orthogonality constraints reduce redundancy.

## 3. When should I use it?

- Testing perpendicularity and building bases.
- Decomposing $\mathbb{R}^n=W\oplus W^\perp$.
- Normal equations: residual $\perp$ column space.
- Orthogonal initialization/regularization; decorrelating features.

## 4. How does it work?

$(1,2,-1)\cdot(3,-1,1)=3-2-1=0$, so they are orthogonal.

**Pythagorean theorem**: if $\mathbf{x}\perp\mathbf{y}$ then $\|\mathbf{x}+\mathbf{y}\|^2=\|\mathbf{x}\|^2+\|\mathbf{y}\|^2$.

**Complements**: $\mathcal{N}(A)=\mathcal{R}(A)^\perp$, $\mathcal{N}(A^\top)=\mathcal{C}(A)^\perp$. Every $\mathbf{v}$ splits uniquely as $\mathbf{v}=\mathbf{w}+\mathbf{w}^\perp$.

## 5. Syntax, rules and mathematics

- Nonzero orthogonal vectors are linearly independent.
- $\dim W+\dim W^\perp=n$; $(W^\perp)^\perp=W$; $W\cap W^\perp=\{\mathbf{0}\}$.
- Pythagoras: $\|\mathbf{x}+\mathbf{y}\|^2=\|\mathbf{x}\|^2+\|\mathbf{y}\|^2\iff\mathbf{x}\perp\mathbf{y}$ (real case).
- Orthogonal matrices preserve orthogonality.
- Uncorrelated $\neq$ orthogonal unless centered: for centered data, covariance is a dot product.

**SciPy**: `scipy.linalg.null_space(A.T)` gives $\mathcal{C}(A)^\perp$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Tolerance: test `np.isclose(x @ y, 0, atol=1e-10 * norms)`; exact zero tests fail in floating point.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import null_space, orth

x, y = np.array([1.0, 2.0, -1.0]), np.array([3.0, -1.0, 1.0])
print("dot:", x @ y, "| Pythagoras:", np.isclose(np.linalg.norm(x + y) ** 2, np.linalg.norm(x) ** 2 + np.linalg.norm(y) ** 2))

# orthogonal complement of a plane
W = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])      # columns span a plane in R^3
Wperp = null_space(W.T)
print("W^perp basis:", Wperp.ravel().round(4), "| dims:", W.shape[1], "+", Wperp.shape[1])
v = np.array([3.0, -1.0, 2.0])
P = W @ np.linalg.solve(W.T @ W, W.T)
v_w, v_perp = P @ v, v - P @ v
print("unique split:", np.allclose(v_w + v_perp, v), "| components orthogonal:", np.isclose(v_w @ v_perp, 0))

# the four subspaces
A = np.random.default_rng(0).normal(size=(4, 3))
print("row space ⟂ null space:", np.allclose(orth(A.T).T @ null_space(A), 0))

# orthogonal vectors are independent
rng = np.random.default_rng(1)
Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
print("rank of orthogonal set:", np.linalg.matrix_rank(Q))

# least-squares residual is orthogonal to the features
X = rng.normal(size=(30, 3)); yv = rng.normal(size=30)
beta = np.linalg.lstsq(X, yv, rcond=None)[0]
print("X^T residual ≈ 0:", np.allclose(X.T @ (yv - X @ beta), 0, atol=1e-10))

# centered uncorrelated features are orthogonal
a, b = rng.normal(size=1000), rng.normal(size=1000)
ac, bc = a - a.mean(), b - b.mean()
print("cos ≈ corr:", (ac @ bc / (np.linalg.norm(ac) * np.linalg.norm(bc))).round(4), np.corrcoef(a, b)[0, 1].round(4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Confusing orthogonal with independent (independent vectors need not be orthogonal).
- Confusing orthogonal with orthonormal (unit length required).
- Assuming uncorrelated random variables are orthogonal without centering.
- Testing exact equality `== 0` for floating-point dot products.
- Forgetting that orthogonality depends on the chosen inner product.

## 9. Edge cases

- The zero vector is orthogonal to everything.
- In 2-D only one direction is orthogonal to a given vector; in $n$-D an $(n-1)$-dimensional subspace.
- High-dimensional random vectors are nearly orthogonal.
- With a weighted inner product $\mathbf{x}^\top A\mathbf{y}$, orthogonality changes.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]] — the dot product defines orthogonality
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/52 - Orthonormal Basis|Orthonormal Basis]] — orthonormal bases
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]] — projections produce orthogonal residuals
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — orthogonal matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/33 - Column Space and Row Space|Column Space and Row Space]] — four fundamental subspaces
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/70 - Least Squares Solution|Least Squares Solution]] — least squares residual is orthogonal to the column space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/08 - Linear Independence|Linear Independence]] — orthogonal sets are independent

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/50 - Mahalanobis Distance|Mahalanobis Distance]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/52 - Orthonormal Basis|Orthonormal Basis]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
