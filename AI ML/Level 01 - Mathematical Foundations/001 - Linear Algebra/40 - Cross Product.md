---
title: "Cross Product"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Cross Product

## 1. What is it?

The **cross product** of $\mathbf{a},\mathbf{b}\in\mathbb{R}^3$ is the vector $\mathbf{a}\times\mathbf{b}$ perpendicular to both, with magnitude $\|\mathbf{a}\|\|\mathbf{b}\|\sin\theta$ (the area of the parallelogram they span), direction given by the right-hand rule. It exists only in 3-D (and 7-D) in the classical form.

Components: $\mathbf{a}\times\mathbf{b}=(a_2b_3-a_3b_2,\ a_3b_1-a_1b_3,\ a_1b_2-a_2b_1)$.

## 2. Why does it exist?

It gives normals to surfaces/planes (computer graphics, 3-D vision), torque and angular momentum (robotics), rotation axes, and the triple product for volumes. In ML it appears in geometric deep learning, 3-D point clouds, pose estimation and physics-informed models; in general $n$-D the analogous tools are the wedge product and determinants.

## 3. When should I use it?

- Computing a plane/surface normal from two edge vectors.
- Area of a triangle: $\tfrac12\|\mathbf{a}\times\mathbf{b}\|$.
- Testing orientation (sign of $\mathbf{a}\times\mathbf{b}\cdot\mathbf{n}$), parallel check ($\mathbf{a}\times\mathbf{b}=\mathbf{0}$).
- Rotation/angular velocity: $\mathbf{v}=\boldsymbol\omega\times\mathbf{r}$.

## 4. How does it work?

$(1,0,0)\times(0,1,0)=(0,0,1)$. Determinant mnemonic: $\det\begin{pmatrix}\mathbf{i}&\mathbf{j}&\mathbf{k}\\a_1&a_2&a_3\\b_1&b_2&b_3\end{pmatrix}$.

**Triple product**: $\mathbf{a}\cdot(\mathbf{b}\times\mathbf{c})=\det[\mathbf{a}\ \mathbf{b}\ \mathbf{c}]$ = signed volume of the parallelepiped.

**Matrix form**: $\mathbf{a}\times\mathbf{b}=[\mathbf{a}]_\times\mathbf{b}$ with the skew-symmetric matrix of $\mathbf{a}$.

## 5. Syntax, rules and mathematics

- Anti-commutative: $\mathbf{a}\times\mathbf{b}=-\mathbf{b}\times\mathbf{a}$; $\mathbf{a}\times\mathbf{a}=\mathbf{0}$.
- Bilinear and distributive; **not associative**: $(\mathbf{a}\times\mathbf{b})\times\mathbf{c}\neq\mathbf{a}\times(\mathbf{b}\times\mathbf{c})$.
- $\mathbf{a}\times\mathbf{b}\perp\mathbf{a},\mathbf{b}$.
- $\|\mathbf{a}\times\mathbf{b}\|^2=\|\mathbf{a}\|^2\|\mathbf{b}\|^2-(\mathbf{a}\cdot\mathbf{b})^2$ (Lagrange identity).
- BAC-CAB: $\mathbf{a}\times(\mathbf{b}\times\mathbf{c})=\mathbf{b}(\mathbf{a}\cdot\mathbf{c})-\mathbf{c}(\mathbf{a}\cdot\mathbf{b})$.

**NumPy**: `np.cross(a, b, axis=-1)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.cross` requires the last axis to have size 3 (2-D inputs were deprecated and removed in NumPy 2.0; use $a_1b_2-a_2b_1$ for the 2-D scalar analog). Batched: shape `(N,3)` inputs give `(N,3)`.

## 7. My practical examples

```python
import numpy as np

a, b = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])
c = np.cross(a, b)
print("a x b:", c, "| ⟂ a:", np.isclose(c @ a, 0), "| ⟂ b:", np.isclose(c @ b, 0))
print("anti-commutative:", np.allclose(np.cross(b, a), -c), "| a x a:", np.cross(a, a))

# magnitude = area of parallelogram; Lagrange identity
area = np.linalg.norm(c)
print("area:", area.round(4), "| Lagrange ok:", np.isclose(area ** 2, (a @ a) * (b @ b) - (a @ b) ** 2))

# triple product = determinant = volume
d = np.array([1.0, 0.0, 2.0])
print("triple:", a @ np.cross(b, d), "| det:", np.linalg.det(np.array([a, b, d])).round(6))

# surface normal of a triangle
P0, P1, P2 = np.array([0, 0, 0.]), np.array([1, 0, 0.]), np.array([0, 1, 0.])
n = np.cross(P1 - P0, P2 - P0); n /= np.linalg.norm(n)
print("normal:", n, "| triangle area:", 0.5 * np.linalg.norm(np.cross(P1 - P0, P2 - P0)))

# not associative
x, y, z = np.eye(3)
print("(x×x)×y:", np.cross(np.cross(x, x), y), "| x×(x×y):", np.cross(x, np.cross(x, y)))

# batched cross product and the skew-matrix form
A = np.random.default_rng(0).normal(size=(4, 3)); B = np.random.default_rng(1).normal(size=(4, 3))
print("batched shape:", np.cross(A, B).shape)
skew = lambda v: np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
print("matrix form:", np.allclose(skew(a) @ b, c))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Applying it in 2-D or $n$-D (use the scalar 2-D analog $a_1b_2-a_2b_1$ or the wedge product).
- Assuming commutativity or associativity.
- Ignoring orientation when using it for normals (flip sign flips the normal).
- Using degrees vs radians in $\sin\theta$ computations.
- Forgetting to normalize normals.

## 9. Edge cases

- Parallel (or zero) vectors give $\mathbf{0}$.
- Direction depends on the right- vs left-handed coordinate system.
- Cross product is a *pseudovector*: it flips differently under reflections.
- Numerically unstable for nearly parallel vectors (small result from cancellation).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]] — dot product is the complementary operation
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/19 - Skew-Symmetric Matrix|Skew-Symmetric Matrix]] — skew-symmetric matrix representation
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/30 - Determinant|Determinant]] — determinant gives the triple product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/51 - Orthogonality|Orthogonality]] — cross product yields a vector orthogonal to both
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/76 - Rotation and Scaling Matrices|Rotation and Scaling Matrices]] — rotations and angular velocity
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/86 - Einstein Summation|Einstein Summation]] — the Levi-Civita tensor in Einstein notation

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/41 - Outer Product|Outer Product]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
