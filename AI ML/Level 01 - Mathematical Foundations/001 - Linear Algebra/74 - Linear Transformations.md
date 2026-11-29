---
title: "Linear Transformations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Linear Transformations

## 1. What is it?

A **linear transformation** (linear map) $T:V\to W$ between vector spaces satisfies $T(\mathbf{u}+\mathbf{v})=T(\mathbf{u})+T(\mathbf{v})$ and $T(c\mathbf{v})=cT(\mathbf{v})$. Equivalently $T(a\mathbf{u}+b\mathbf{v})=aT(\mathbf{u})+bT(\mathbf{v})$. Every linear map between finite-dimensional spaces, after choosing bases, is a matrix: $T(\mathbf{x})=A\mathbf{x}$, where the columns of $A$ are the images of the basis vectors.

Intuition: grid lines stay parallel and evenly spaced, and the origin stays fixed. Rotations, scalings, reflections, shears and projections are linear; translations and nonlinear warps are not.

## 2. Why does it exist?

Linear maps are the building blocks of ML models: each dense layer is a linear map plus bias (affine), and deep nets alternate linear maps with nonlinearities. Understanding rank, null space, image, injectivity, and composition (matrix multiplication) of linear maps explains what a layer can represent and what information it loses.

## 3. When should I use it?

- Layers of neural networks (weights = matrix of a linear map).
- Geometric transformations in graphics/vision.
- Feature projections and embeddings.
- Analyzing invertibility, information loss, dimension changes.

## 4. How does it work?

**Matrix of $T$**: $A=[T(\mathbf{e}_1)\ \cdots\ T(\mathbf{e}_n)]$. Rotation by $\theta$ in 2-D: $\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}$. Shear: $\begin{pmatrix}1&k\\0&1\end{pmatrix}$. Projection onto the $x$-axis: $\operatorname{diag}(1,0)$.

**Kernel and image**: $\ker T=\{\mathbf{v}:T\mathbf{v}=\mathbf{0}\}=\mathcal{N}(A)$; $\operatorname{im}T=\mathcal{C}(A)$. Injective iff $\ker T=\{\mathbf{0}\}$; surjective iff $\operatorname{im}T=W$; rank-nullity: $\dim V=\dim\ker T+\dim\operatorname{im}T$.

**Composition**: $T_2\circ T_1$ has matrix $A_2A_1$. **Inverse** exists iff bijective; matrix $A^{-1}$.

**Non-examples**: $f(x)=x+1$ (not linear, but affine), $f(x)=x^2$.

## 5. Syntax, rules and mathematics

- Linearity $\iff$ matrix representation $T(\mathbf{x})=A\mathbf{x}$ (in finite dimensions).
- Change of basis: $[T]_{B'}=P^{-1}[T]_BP$.
- $T(\mathbf{0})=\mathbf{0}$.
- Determinant of the matrix: signed volume scaling.
- Eigenvectors: directions preserved by $T$.
- Linear maps form a vector space $\mathcal{L}(V,W)\cong\mathbb{R}^{m\times n}$.
- A linear layer without nonlinearity composes to a single linear map.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Inputs: a function you suspect is linear. Test linearity numerically by checking $T(a\mathbf{u}+b\mathbf{v})\approx aT(\mathbf{u})+bT(\mathbf{v})$ on random inputs. Recover the matrix by applying $T$ to basis vectors.

## 7. My practical examples

```python
import numpy as np

# recover the matrix of a linear map by applying it to the basis vectors
def T(v):  return np.array([2 * v[0] + v[1], v[1] - v[2], 3 * v[2]])
A = np.column_stack([T(e) for e in np.eye(3)])
print("matrix of T:\n", A)
x = np.array([1.0, 2.0, 3.0]); print("T(x) = A x:", np.allclose(T(x), A @ x))

# test for linearity numerically
def is_linear(f, dim, trials=100, tol=1e-9):
    rng = np.random.default_rng(0)
    for _ in range(trials):
        u, v = rng.normal(size=dim), rng.normal(size=dim); a, b = rng.normal(size=2)
        if not np.allclose(f(a * u + b * v), a * f(u) + b * f(v), atol=tol): return False
    return True
print("T linear:", is_linear(T, 3), "| x+1 linear:", is_linear(lambda v: v + 1, 3), "| x^2 linear:", is_linear(lambda v: v ** 2, 3))

# geometry: unit square under different maps
sq = np.array([[0, 1, 1, 0], [0, 0, 1, 1.0]])
maps = {"rotation 30deg": np.array([[np.cos(np.pi / 6), -np.sin(np.pi / 6)], [np.sin(np.pi / 6), np.cos(np.pi / 6)]]),
        "shear": np.array([[1.0, 0.5], [0.0, 1.0]]), "projection": np.diag([1.0, 0.0]), "reflection": np.diag([1.0, -1.0])}
for name, M in maps.items():
    print(f"{name:>14}: det = {np.linalg.det(M):6.3f}, rank = {np.linalg.matrix_rank(M)}")

# composition is matrix multiplication
R, Sh = maps["rotation 30deg"], maps["shear"]
v = np.array([1.0, 2.0])
print("compose:", np.allclose(R @ (Sh @ v), (R @ Sh) @ v))

# a stack of linear layers collapses
rng = np.random.default_rng(1)
W1, W2, W3 = rng.normal(size=(5, 4)), rng.normal(size=(3, 5)), rng.normal(size=(2, 3))
xin = rng.normal(size=4)
print("3 linear layers = 1 matrix:", np.allclose(W3 @ (W2 @ (W1 @ xin)), (W3 @ W2 @ W1) @ xin))

# a nonlinearity breaks the collapse
relu = lambda z: np.maximum(z, 0)
print("with ReLU still one matrix?", np.allclose(W3 @ relu(W2 @ relu(W1 @ xin)), (W3 @ W2 @ W1) @ xin))

# injective / surjective via rank
for shape in [(3, 5), (5, 3), (4, 4)]:
    Mx = rng.normal(size=shape); r = np.linalg.matrix_rank(Mx)
    print(shape, "injective:", r == shape[1], "| surjective:", r == shape[0])
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Calling affine maps ($\mathbf{x}\mapsto A\mathbf{x}+\mathbf{b}$) linear.
- Forgetting that the matrix depends on the chosen bases.
- Mixing up the order of composition ($A_2A_1$ applies $A_1$ first).
- Assuming invertibility for non-square maps.
- Believing deeper linear networks have more expressive power (they do not).

## 9. Edge cases

- Zero map: kernel is everything, image $\{\mathbf{0}\}$.
- Identity map: bijective with matrix $I$.
- Infinite-dimensional spaces: derivative and integral are linear operators, but not always bounded.
- Maps between spaces of different dimension cannot be bijective.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/11 - Matrices|Matrices]] — a matrix represents a linear map
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]] — composition is matrix multiplication
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/10 - Coordinates and Change of Basis|Coordinates and Change of Basis]] — matrices depend on the basis
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/35 - Rank-Nullity Theorem|Rank-Nullity Theorem]] — rank-nullity classifies injective/surjective maps
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/75 - Affine Transformations|Affine Transformations]] — affine maps add a translation
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/76 - Rotation and Scaling Matrices|Rotation and Scaling Matrices]] — rotation and scaling are the basic examples
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/34 - Null Space|Null Space]] — the kernel is the null space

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/73 - Rayleigh Quotient|Rayleigh Quotient]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/75 - Affine Transformations|Affine Transformations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
