---
title: "Orthogonal Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Orthogonal Matrix

## 1. What is it?

A real square matrix $Q$ is **orthogonal** if its columns (equivalently rows) form an orthonormal set: $Q^\top Q=QQ^\top=I$, so $Q^{-1}=Q^\top$. Orthogonal matrices represent **rigid motions that fix the origin**: rotations ($\det=+1$) and reflections ($\det=-1$). They preserve lengths, angles and dot products.

Intuition: the "perfect" change of basis. It rotates or mirrors space without stretching, so nothing is distorted and nothing is lost.

## 2. Why does it exist?

Orthogonal matrices are numerically ideal: condition number 1, inverse is free (the transpose), errors do not grow. They appear in QR, SVD ($U,V$), eigendecomposition of symmetric matrices, PCA rotations, orthogonal weight initialization and constrained RNNs/transformers (to avoid exploding or vanishing signals), and in rotation parameterizations.

## 3. When should I use it?

- Stable change of basis and coordinate rotations.
- Orthogonal weight init/regularization to preserve gradient norms.
- Householder and Givens transformations in QR.
- Whitening/PCA rotations; Procrustes alignment of embeddings.

## 4. How does it work?

$Q=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}$ is a rotation. A reflection across the $x$-axis is $\operatorname{diag}(1,-1)$.

**Why lengths are preserved**: $\|Q\mathbf{x}\|^2=\mathbf{x}^\top Q^\top Q\mathbf{x}=\|\mathbf{x}\|^2$. Dot products too: $(Q\mathbf{x})\cdot(Q\mathbf{y})=\mathbf{x}\cdot\mathbf{y}$.

**Building them**: QR of a random matrix; Householder reflections; product of Givens rotations; $\exp$ of a skew matrix; Cayley transform.

## 5. Syntax, rules and mathematics

- $Q^\top Q=I$; $Q^{-1}=Q^\top$; $\det Q=\pm1$; all eigenvalues satisfy $|\lambda|=1$.
- Product and inverse of orthogonal matrices are orthogonal (group $O(n)$).
- $\|Q\|_2=1$, $\|Q\|_F=\sqrt n$, $\kappa_2(Q)=1$.
- $\|QA\|_F=\|A\|_F$, $\|QA\|_2=\|A\|_2$ (unitary invariance).
- $SO(n)=\{Q\in O(n):\det Q=1\}$ are rotations.

**SciPy**: `scipy.stats.ortho_group.rvs(n)`, `scipy.linalg.qr`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.stats.ortho_group.rvs(dim, random_state=None)` samples Haar-uniform orthogonal matrices. `np.linalg.qr(A)` returns `(Q, R)`; `mode='complete'` gives square $Q$.

## 7. My practical examples

```python
import numpy as np
from scipy.stats import ortho_group

th = 0.7
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
print("R^T R = I:", np.allclose(R.T @ R, np.eye(2)), "| det:", round(np.linalg.det(R), 6))

x, y = np.array([3.0, 4.0]), np.array([1.0, -2.0])
print("length kept:", np.linalg.norm(R @ x), np.linalg.norm(x), "| dot kept:", np.isclose((R @ x) @ (R @ y), x @ y))

Q = ortho_group.rvs(5, random_state=0)
print("random Q orthogonal:", np.allclose(Q.T @ Q, np.eye(5)), "| cond:", np.linalg.cond(Q).round(6))
print("eig magnitudes:", np.abs(np.linalg.eigvals(Q)).round(6))

# reflection
F = np.diag([1.0, -1.0]); print("reflection det:", np.linalg.det(F))

# unitary invariance of norms
A = np.random.default_rng(0).normal(size=(5, 3))
print("||QA||_F = ||A||_F:", np.isclose(np.linalg.norm(Q @ A), np.linalg.norm(A)))

# Orthogonal Procrustes: best rotation aligning X to Y
rng = np.random.default_rng(1)
X = rng.normal(size=(20, 3)); Rtrue = ortho_group.rvs(3, random_state=2)
Y = X @ Rtrue
U, _, Vt = np.linalg.svd(X.T @ Y); Rhat = U @ Vt
print("Procrustes recovered rotation:", np.allclose(Rhat, Rtrue))

# gradient norm preserved through orthogonal layers
g = rng.normal(size=5); Qs = [ortho_group.rvs(5, random_state=i) for i in range(50)]
for q in Qs: g = q.T @ g
print("norm after 50 orthogonal layers (unchanged):", np.linalg.norm(g).round(6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Calling a matrix with orthogonal columns but non-unit length "orthogonal" (must be orthonormal).
- Assuming non-square matrices with $Q^\top Q=I$ also satisfy $QQ^\top=I$ (only tall matrices with orthonormal columns satisfy the first).
- Assuming $\det=+1$; reflections have $-1$.
- Computing `inv(Q)` instead of `Q.T`.
- Floating-point drift: repeated products lose orthogonality; re-orthogonalize with QR/SVD.

## 9. Edge cases

- $\det=-1$ matrices are not rotations.
- Eigenvalues are complex numbers on the unit circle (real ones are only $\pm1$).
- $O(1)=\{\pm1\}$; $SO(2)$ is the circle group; $SO(3)$ is not commutative.
- A tall matrix with orthonormal columns is an *isometry* but not invertible.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/16 - Identity Matrix|Identity Matrix]] — the defining equation is $Q^\top Q=I$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/52 - Orthonormal Basis|Orthonormal Basis]] — orthonormal bases form the columns of $Q$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/55 - Householder Reflections|Householder Reflections]] — Householder reflections build orthogonal matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/56 - Givens Rotations|Givens Rotations]] — Givens rotations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — QR produces an orthogonal factor
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD uses two orthogonal matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/76 - Rotation and Scaling Matrices|Rotation and Scaling Matrices]] — rotations are orthogonal with $\det=1$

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/20 - Triangular Matrix|Triangular Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/22 - Unitary and Hermitian Matrices|Unitary and Hermitian Matrices]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
