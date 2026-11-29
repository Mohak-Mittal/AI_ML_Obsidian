---
title: "Rotation and Scaling Matrices"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Rotation and Scaling Matrices

## 1. What is it?

A **scaling matrix** $S=\operatorname{diag}(s_1,\dots,s_n)$ stretches each axis by $s_i$. A **rotation matrix** is an orthogonal matrix with determinant $+1$; in 2-D: $R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}$ rotating counter-clockwise by $\theta$. Together with reflections, shears and projections they are the basic building blocks of linear transformations: by the SVD, every matrix is rotation $\times$ scaling $\times$ rotation.

Intuition: rotations change direction but not size; scalings change size but not direction (along each axis).

## 2. Why does it exist?

These matrices are the geometry of ML preprocessing and data augmentation (rotate/scale images), feature scaling, PCA/whitening (rotate to principal axes, scale to unit variance), 3-D pose and camera models, rotary positional embeddings (RoPE use 2-D rotations on feature pairs) and orthogonal weight constraints.

## 3. When should I use it?

- Data augmentation (rotation, zoom).
- Rotating to principal axes then scaling (whitening).
- 3-D rotations for robotics, graphics, point-cloud models.
- Rotary position embeddings in transformers.

## 4. How does it work?

**2-D**: $R(\alpha)R(\beta)=R(\alpha+\beta)$ and $R(\theta)^{-1}=R(-\theta)=R(\theta)^\top$. Rotations in 2-D commute; in 3-D they do not.

**3-D**: elementary rotations $R_x,R_y,R_z$; compose with Euler angles (gimbal lock issues), axis-angle (Rodrigues): $R=I+\sin\theta\,K+(1-\cos\theta)K^2$ with $K=[\mathbf{u}]_\times$; or quaternions.

**Combining**: order matters: scale-then-rotate $RS$ differs from rotate-then-scale $SR$ (the latter produces shear-like effects on circles).

**SVD view**: $A=U\Sigma V^\top$ — rotate/reflect by $V^\top$, scale along axes by $\Sigma$, rotate/reflect by $U$.

## 5. Syntax, rules and mathematics

- Rotation: $R^\top R=I$, $\det R=1$, $\|R\mathbf{x}\|=\|\mathbf{x}\|$, eigenvalues $e^{\pm i\theta}$ (2-D).
- Scaling: $\det S=\prod s_i$; $S^{-1}=\operatorname{diag}(1/s_i)$; uniform scale $sI$ commutes with everything.
- Rodrigues' formula for axis $\mathbf{u}$ (unit), angle $\theta$.
- Rotation about the $z$-axis: $\begin{pmatrix}c&-s&0\\s&c&0\\0&0&1\end{pmatrix}$.
- RoPE: rotate each feature pair $(x_{2i},x_{2i+1})$ by angle $p\,\theta_i$ at position $p$.

**SciPy**: `scipy.spatial.transform.Rotation`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`Rotation.from_euler('xyz', [a,b,c])`, `.from_rotvec`, `.from_matrix`, `.as_matrix()`, `.as_quat()`, `.apply(vectors)`. Angles are in radians unless `degrees=True`.

## 7. My practical examples

```python
import numpy as np
from scipy.spatial.transform import Rotation as Rot

def R2(th): return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
a, b = 0.3, 0.5
print("R(a)R(b) = R(a+b):", np.allclose(R2(a) @ R2(b), R2(a + b)), "| inverse = transpose:", np.allclose(np.linalg.inv(R2(a)), R2(a).T))

# rotation then scale vs scale then rotate on the unit circle
S = np.diag([2.0, 0.5]); th_ = np.linspace(0, 2 * np.pi, 400); C = np.vstack([np.cos(th_), np.sin(th_)])
for name, M in (("S R", S @ R2(np.pi / 4)), ("R S", R2(np.pi / 4) @ S)):
    r = np.linalg.norm(M @ C, axis=0); print(f"{name}: radius range {r.min():.2f}-{r.max():.2f}")

# 3-D rotations do not commute
Rx = Rot.from_euler('x', 90, degrees=True).as_matrix(); Rz = Rot.from_euler('z', 90, degrees=True).as_matrix()
print("Rx Rz == Rz Rx ?", np.allclose(Rx @ Rz, Rz @ Rx))

# Rodrigues' formula
u = np.array([1.0, 2.0, 2.0]) / 3; th = 0.8
K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
Rrod = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
print("Rodrigues matches SciPy:", np.allclose(Rrod, Rot.from_rotvec(th * u).as_matrix()), "| axis fixed:", np.allclose(Rrod @ u, u))

# SVD view of any matrix
M = np.array([[2.0, 1.0], [0.5, 1.5]])
U, s, Vt = np.linalg.svd(M)
print("U, V^T orthogonal:", np.allclose(U.T @ U, np.eye(2)), np.allclose(Vt @ Vt.T, np.eye(2)), "| M = U S V^T:", np.allclose(U @ np.diag(s) @ Vt, M))

# whitening = rotate to principal axes, then scale to unit variance
rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 2)) @ np.array([[3.0, 1.0], [0.0, 0.5]])
w, Q = np.linalg.eigh(np.cov(X.T)); Xw = (X - X.mean(0)) @ Q @ np.diag(w ** -0.5)
print("whitened covariance:\n", np.cov(Xw.T).round(3))

# rotary position embedding (RoPE) on one pair of features
def rope(x, pos, theta=0.1):
    return R2(pos * theta) @ x
q, k = np.array([1.0, 0.5]), np.array([0.3, 0.9])
print("relative-position property:", np.isclose(rope(q, 5) @ rope(k, 3), rope(q, 2) @ rope(k, 0)))

# gimbal lock: Euler angle ambiguity at pitch = 90 degrees
print("gimbal:", Rot.from_euler('xyz', [10, 90, 20], degrees=True).as_euler('xyz', degrees=True).round(2))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Mixing degrees and radians.
- Applying rotation and scaling in the wrong order.
- Assuming 3-D rotations commute.
- Using Euler angles for interpolation (gimbal lock); prefer quaternions/rotation vectors.
- Forgetting to re-orthonormalize a rotation matrix after many compositions.

## 9. Edge cases

- Gimbal lock at pitch $\pm90^\circ$.
- A rotation by $180^\circ$ has an ambiguous axis in some representations.
- Reflections have $\det=-1$ and are not rotations.
- Negative scaling flips orientation.
- Floating-point drift makes $R^\top R\neq I$ after many multiplications.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — rotations are orthogonal matrices with $\det=1$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/19 - Skew-Symmetric Matrix|Skew-Symmetric Matrix]] — rotations are generated by skew-symmetric matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/17 - Diagonal Matrix|Diagonal Matrix]] — scaling matrices are diagonal
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/56 - Givens Rotations|Givens Rotations]] — Givens rotations are elementary plane rotations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD decomposes any matrix into rotations and scalings
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/75 - Affine Transformations|Affine Transformations]] — affine maps add translation
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/74 - Linear Transformations|Linear Transformations]] — special cases of linear transformations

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/75 - Affine Transformations|Affine Transformations]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/77 - Low-Rank Approximation|Low-Rank Approximation]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
