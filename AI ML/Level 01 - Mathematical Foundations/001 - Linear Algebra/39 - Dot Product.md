---
title: "Dot Product"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Dot Product

## 1. What is it?

The **dot product** (inner product) of $\mathbf{x},\mathbf{y}\in\mathbb{R}^n$ is $\mathbf{x}\cdot\mathbf{y}=\mathbf{x}^\top\mathbf{y}=\sum_{i=1}^nx_iy_i$. Geometrically $\mathbf{x}\cdot\mathbf{y}=\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$, where $\theta$ is the angle between them. It outputs a **scalar**.

Intuition: it measures alignment. Positive: pointing roughly the same way; zero: perpendicular; negative: roughly opposite. It is also the length of the projection of one vector onto the other, scaled by the other's length.

## 2. Why does it exist?

The dot product is the atom of machine learning: a neuron computes $\mathbf{w}\cdot\mathbf{x}+b$; attention scores are dot products of queries and keys; similarity search, kernels (linear kernel), correlation, projections and gradient steps all rely on it. Matrix multiplication is a table of dot products.

## 3. When should I use it?

- Linear models: $\hat y=\mathbf{w}^\top\mathbf{x}$.
- Similarity/ranking: dot-product or cosine similarity of embeddings.
- Testing orthogonality ($\mathbf{x}\cdot\mathbf{y}=0$).
- Projections and angles; computing norms ($\|\mathbf{x}\|^2=\mathbf{x}\cdot\mathbf{x}$).

## 4. How does it work?

$\mathbf{x}=(1,2,3)$, $\mathbf{y}=(4,-5,6)$: $1\cdot4+2\cdot(-5)+3\cdot6=12$. Angle: $\cos\theta=12/(\sqrt{14}\sqrt{77})\approx0.3656$, $\theta\approx68.5^\circ$.

**Projection** of $\mathbf{x}$ onto $\mathbf{y}$: $\operatorname{proj}_{\mathbf{y}}\mathbf{x}=\dfrac{\mathbf{x}\cdot\mathbf{y}}{\mathbf{y}\cdot\mathbf{y}}\mathbf{y}$.

**Weighted/general inner product**: $\langle\mathbf{x},\mathbf{y}\rangle_A=\mathbf{x}^\top A\mathbf{y}$ with $A\succ0$.

## 5. Syntax, rules and mathematics

- Commutative: $\mathbf{x}\cdot\mathbf{y}=\mathbf{y}\cdot\mathbf{x}$; bilinear: $(a\mathbf{x}+b\mathbf{z})\cdot\mathbf{y}=a\,\mathbf{x}\cdot\mathbf{y}+b\,\mathbf{z}\cdot\mathbf{y}$; positive definite: $\mathbf{x}\cdot\mathbf{x}\ge0$ with equality iff $\mathbf{x}=\mathbf{0}$.
- Cauchy-Schwarz: $|\mathbf{x}\cdot\mathbf{y}|\le\|\mathbf{x}\|\|\mathbf{y}\|$.
- Polarization: $\mathbf{x}\cdot\mathbf{y}=\tfrac14(\|\mathbf{x}+\mathbf{y}\|^2-\|\mathbf{x}-\mathbf{y}\|^2)$.
- Orthogonal iff $\mathbf{x}\cdot\mathbf{y}=0$.
- Complex: $\langle\mathbf{x},\mathbf{y}\rangle=\sum\bar x_iy_i$.
- Cost $O(n)$.

**NumPy**: `x @ y`, `np.dot`, `np.inner`, `np.vdot`, `np.einsum('i,i->',x,y)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.dot(a,b)` for 1-D is the inner product, for 2-D is matmul. `np.inner(a,b)` sums over the last axis. `np.vdot` flattens and conjugates the first argument. Use `float64` accumulation for long vectors.

## 7. My practical examples

```python
import numpy as np

x, y = np.array([1.0, 2.0, 3.0]), np.array([4.0, -5.0, 6.0])
d = x @ y
cos = d / (np.linalg.norm(x) * np.linalg.norm(y))
print("dot:", d, "| angle:", np.degrees(np.arccos(cos)).round(2), "deg")
print("polarization:", np.isclose(d, 0.25 * (np.linalg.norm(x + y) ** 2 - np.linalg.norm(x - y) ** 2)))

# orthogonality, projection and decomposition
u, v = np.array([1.0, 1.0]), np.array([1.0, -1.0])
print("orthogonal:", u @ v == 0)
a, b = np.array([3.0, 1.0]), np.array([2.0, 0.0])
proj = (a @ b) / (b @ b) * b
print("proj:", proj, "| residual ⟂ b:", np.isclose((a - proj) @ b, 0))

# matrix multiplication is a table of dot products
A = np.random.default_rng(0).normal(size=(3, 4)); B = np.random.default_rng(1).normal(size=(4, 2))
print("entry (1,0):", np.isclose((A @ B)[1, 0], A[1] @ B[:, 0]))

# attention-style scaled dot product
q = np.random.default_rng(2).normal(size=64); K = np.random.default_rng(3).normal(size=(5, 64))
scores = K @ q / np.sqrt(64)
w = np.exp(scores - scores.max()); w /= w.sum()
print("attention weights:", w.round(3))

# concentration in high dimensions: random vectors become orthogonal
rng = np.random.default_rng(0)
for d_ in (2, 100, 10000):
    X = rng.normal(size=(200, d_)); X /= np.linalg.norm(X, axis=1, keepdims=True)
    cosines = (X @ X.T)[np.triu_indices(200, 1)]
    print(f"dim {d_:>5}: mean |cos| = {np.abs(cosines).mean():.3f}")

# weighted inner product
Aw = np.array([[2.0, 0.5], [0.5, 1.0]])
print("<u,v>_A:", u @ Aw @ v)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `*` instead of `@` (elementwise, not a sum).
- Taking `arccos` of a value slightly outside $[-1,1]$.
- Assuming the dot product is a distance (it is a similarity; distance is $\|\mathbf{x}-\mathbf{y}\|$).
- Forgetting to normalize when you want cosine similarity (large norms dominate).
- Forgetting the conjugate for complex vectors.

## 9. Edge cases

- Zero vector gives dot product 0 with everything.
- Orthogonal does not mean independent *and* nonzero must both hold for independence.
- Very high dimension: dot products concentrate around 0 for random vectors.
- Overflow with float16 for long vectors; scale or accumulate in float32.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/03 - Vector Operations|Vector Operations]] — vector operations include the dot product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/44 - Vector Norms|Vector Norms]] — norms come from the dot product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/49 - Cosine Similarity|Cosine Similarity]] — cosine similarity normalizes the dot product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/51 - Orthogonality|Orthogonality]] — orthogonality is a zero dot product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]] — projections use dot products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/41 - Outer Product|Outer Product]] — outer product is the dual operation
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]] — matrix multiplication is made of dot products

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/38 - Row Echelon Form|Row Echelon Form]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/40 - Cross Product|Cross Product]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
