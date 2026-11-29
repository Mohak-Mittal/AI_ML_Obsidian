---
title: "Affine Transformations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Affine Transformations

## 1. What is it?

An **affine transformation** has the form $\mathbf{x}\mapsto A\mathbf{x}+\mathbf{b}$: a linear map followed by a translation. It preserves straight lines, parallelism and ratios of distances along a line, but not necessarily lengths or angles. In **homogeneous coordinates** an affine map in $\mathbb{R}^n$ becomes a single linear map in $\mathbb{R}^{n+1}$: $\begin{pmatrix}\mathbf{x}'\\1\end{pmatrix}=\begin{pmatrix}A&\mathbf{b}\\\mathbf{0}^\top&1\end{pmatrix}\begin{pmatrix}\mathbf{x}\\1\end{pmatrix}$.

Intuition: linear maps fix the origin; affine maps are linear maps that may also shift the origin.

## 2. Why does it exist?

Every dense layer $W\mathbf{x}+\mathbf{b}$ is affine, not linear. Affine maps describe camera/pose transforms, data augmentation (rotate, scale, shift images), spatial transformer networks, normalization ($(\mathbf{x}-\boldsymbol\mu)/\sigma$), and composition of rigid motions in robotics. Homogeneous coordinates let you compose any number of them by matrix multiplication.

## 3. When should I use it?

- Neural network layers (weights and bias).
- Image augmentation and registration, spatial transformers.
- Robotics/graphics: rotation + translation (rigid motion), similarity (adds uniform scale).
- Feature standardization.

## 4. How does it work?

**Composition**: $(A_2,\mathbf{b}_2)\circ(A_1,\mathbf{b}_1)=(A_2A_1,\ A_2\mathbf{b}_1+\mathbf{b}_2)$. With the $(n+1)$-dimensional matrices this is just multiplication.

**Hierarchy**: rigid (rotation + translation) $\subset$ similarity (+ uniform scale) $\subset$ affine (+ shear, nonuniform scale) $\subset$ projective (perspective).

**Fixed points**: solve $(I-A)\mathbf{x}=\mathbf{b}$.

**Example**: rotate by $90^\circ$ about the point $\mathbf{c}$: $\mathbf{x}\mapsto R(\mathbf{x}-\mathbf{c})+\mathbf{c}=R\mathbf{x}+(I-R)\mathbf{c}$.

## 5. Syntax, rules and mathematics

- Homogeneous form $\begin{pmatrix}A&\mathbf{b}\\0&1\end{pmatrix}$; inverse $\begin{pmatrix}A^{-1}&-A^{-1}\mathbf{b}\\0&1\end{pmatrix}$.
- Preserves affine combinations: $T(\sum c_i\mathbf{x}_i)=\sum c_iT(\mathbf{x}_i)$ when $\sum c_i=1$.
- Maps lines to lines, parallel lines to parallel lines.
- Area/volume scales by $|\det A|$.
- Not linear unless $\mathbf{b}=\mathbf{0}$: $T(\mathbf{x}+\mathbf{y})\neq T(\mathbf{x})+T(\mathbf{y})$.
- 2-D affine has 6 degrees of freedom; 3-D has 12.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Libraries: `scipy.ndimage.affine_transform(image, matrix, offset)`, OpenCV `cv2.warpAffine`. Note SciPy's matrix maps *output* coordinates to *input* coordinates (inverse mapping).

## 7. My practical examples

```python
import numpy as np
from scipy.ndimage import affine_transform

# affine map and its homogeneous matrix
A = np.array([[2.0, 0.0], [0.0, 0.5]]); b = np.array([1.0, -1.0])
H = np.block([[A, b[:, None]], [np.zeros((1, 2)), np.ones((1, 1))]])
x = np.array([3.0, 4.0])
print("direct:", A @ x + b, "| homogeneous:", (H @ np.append(x, 1))[:2])

# not linear
f = lambda v: A @ v + b
u, v = np.array([1.0, 0.0]), np.array([0.0, 1.0])
print("f(u+v) == f(u)+f(v)?", np.allclose(f(u + v), f(u) + f(v)), "| affine combo preserved:", np.allclose(f(0.3 * u + 0.7 * v), 0.3 * f(u) + 0.7 * f(v)))

# composition and inverse via homogeneous matrices
th = np.pi / 2
Rh = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
Th = np.array([[1.0, 0, 2.0], [0, 1.0, 3.0], [0, 0, 1.0]])
M = Th @ Rh                                     # rotate, then translate
p = np.array([1.0, 0.0, 1.0])
print("rotate then translate:", (M @ p)[:2].round(6), "| inverse recovers:", (np.linalg.inv(M) @ (M @ p))[:2].round(6))

# rotation about a point c
c = np.array([1.0, 1.0]); R = Rh[:2, :2]
rot_about_c = lambda v: R @ (v - c) + c
print("fixed point stays:", rot_about_c(c), "| as (A,b):", np.allclose(R @ np.array([2.0, 0.0]) + (np.eye(2) - R) @ c, rot_about_c(np.array([2.0, 0.0]))))

# area scaling by |det A|
tri = np.array([[0, 0], [1, 0], [0, 1.0]])
area = lambda P: 0.5 * abs((P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[1, 1] - P[0, 1]) * (P[2, 0] - P[0, 0]))
Pt = tri @ A.T + b
print("area ratio:", area(Pt) / area(tri), "| |det A|:", abs(np.linalg.det(A)))

# image warp: rotate a small image 90 degrees about its center
img = np.arange(16.0).reshape(4, 4)
Rm = np.array([[0.0, -1.0], [1.0, 0.0]]); centre = np.array([1.5, 1.5])
out = affine_transform(img, Rm, offset=centre - Rm @ centre, order=0)
print("rotated:\n", out.astype(int))

# dense layer is affine: stacking two collapses into one affine map
rng = np.random.default_rng(0)
W1, b1, W2, b2 = rng.normal(size=(4, 3)), rng.normal(size=4), rng.normal(size=(2, 4)), rng.normal(size=2)
xin = rng.normal(size=3)
print("two affine layers = one:", np.allclose(W2 @ (W1 @ xin + b1) + b2, (W2 @ W1) @ xin + (W2 @ b1 + b2)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Calling a layer with bias "linear" and forgetting translation breaks additivity.
- Composing in the wrong order (translation then rotation differs from rotation then translation).
- Mixing up inverse-mapping conventions in image libraries.
- Using $(n+1)\times(n+1)$ matrices with the last row not equal to $(0,\dots,0,1)$ (that is a projective map).
- Transforming direction vectors with the translation part (use $w=0$ for directions).

## 9. Edge cases

- $\mathbf{b}=\mathbf{0}$: reduces to a linear map.
- $A=I$: pure translation (no fixed point unless $\mathbf{b}=\mathbf{0}$).
- Singular $A$ collapses space onto a lower-dimensional affine subspace.
- Interpolation pixels outside the image need boundary handling.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/74 - Linear Transformations|Linear Transformations]] — linear maps are the special case $\mathbf{b}=\mathbf{0}$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/76 - Rotation and Scaling Matrices|Rotation and Scaling Matrices]] — rotation and scaling matrices form the linear part
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/10 - Coordinates and Change of Basis|Coordinates and Change of Basis]] — change of basis and coordinates
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinant gives area scaling
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]] — composition via matrix multiplication
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/21 - Orthogonal Matrix|Orthogonal Matrix]] — rigid motions use orthogonal matrices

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/74 - Linear Transformations|Linear Transformations]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/76 - Rotation and Scaling Matrices|Rotation and Scaling Matrices]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
