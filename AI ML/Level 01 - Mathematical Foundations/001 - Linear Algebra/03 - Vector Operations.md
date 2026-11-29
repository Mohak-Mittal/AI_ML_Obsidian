---
title: "Vector Operations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Vector Operations

## 1. What is it?

**Vector operations** are the basic ways of combining vectors: **addition**, **scalar multiplication**, **subtraction**, **dot (inner) product**, **norm/length**, **distance**, **angle**, and the elementwise operations used heavily in code (Hadamard product, broadcasting). Addition and scalar multiplication are the two operations that *define* a vector space; the others add geometry (length, angle) on top.

Geometric intuition: adding two vectors is "walk along the first arrow, then along the second" (tip-to-tail, or the diagonal of the parallelogram). Scaling stretches an arrow. The dot product measures how much two arrows point the same way.

## 2. Why does it exist?

Everything a model does to data is built from these operations. A linear layer is repeated scaling and adding. Gradient descent is $\mathbf{w}\leftarrow\mathbf{w}-\eta\nabla\mathcal{L}$: a scalar multiplication and a vector subtraction. Attention scores are dot products. Nearest-neighbour search is distance computation. Learning to read these operations fluently lets you read ML papers.

## 3. When should I use it?

- Updating parameters: $\mathbf{w}\leftarrow\mathbf{w}-\eta\mathbf{g}$.
- Centering data: $\mathbf{x}-\boldsymbol\mu$.
- Normalizing: $\mathbf{x}/\|\mathbf{x}\|$.
- Similarity/relevance: dot product, cosine similarity.
- Averaging embeddings: $\tfrac1k\sum_i\mathbf{x}_i$.
- Computing residuals/errors: $\mathbf{r}=\mathbf{y}-\hat{\mathbf{y}}$.

## 4. How does it work?

Given $\mathbf{x}=(1,2,3)$, $\mathbf{y}=(4,-1,2)$:

- **Add**: $\mathbf{x}+\mathbf{y}=(5,1,5)$.
- **Subtract**: $\mathbf{x}-\mathbf{y}=(-3,3,1)$ (points from $\mathbf{y}$ to $\mathbf{x}$).
- **Scale**: $2\mathbf{x}=(2,4,6)$.
- **Dot**: $\mathbf{x}\cdot\mathbf{y}=1\cdot4+2\cdot(-1)+3\cdot2=8$.
- **Norms**: $\|\mathbf{x}\|=\sqrt{14}\approx3.742$, $\|\mathbf{y}\|=\sqrt{21}\approx4.583$.
- **Angle**: $\cos\theta=\dfrac{8}{\sqrt{14}\sqrt{21}}\approx0.4666$, so $\theta\approx62.2^\circ$.
- **Distance**: $\|\mathbf{x}-\mathbf{y}\|=\sqrt{9+9+1}=\sqrt{19}$.
- **Projection** of $\mathbf{x}$ on $\mathbf{y}$: $\dfrac{\mathbf{x}\cdot\mathbf{y}}{\mathbf{y}\cdot\mathbf{y}}\mathbf{y}$.

## 5. Syntax, rules and mathematics

**Algebraic laws** (for vectors $\mathbf{u,v,w}$ and scalars $a,b$):

- $\mathbf{u}+\mathbf{v}=\mathbf{v}+\mathbf{u}$; $(\mathbf{u}+\mathbf{v})+\mathbf{w}=\mathbf{u}+(\mathbf{v}+\mathbf{w})$
- $a(\mathbf{u}+\mathbf{v})=a\mathbf{u}+a\mathbf{v}$; $(a+b)\mathbf{u}=a\mathbf{u}+b\mathbf{u}$; $a(b\mathbf{u})=(ab)\mathbf{u}$
- $\mathbf{u}\cdot\mathbf{v}=\mathbf{v}\cdot\mathbf{u}$ (symmetric), bilinear, $\mathbf{u}\cdot\mathbf{u}=\|\mathbf{u}\|^2\ge0$.

**Key inequalities**

- Cauchy-Schwarz: $|\mathbf{u}\cdot\mathbf{v}|\le\|\mathbf{u}\|\|\mathbf{v}\|$.
- Triangle: $\|\mathbf{u}+\mathbf{v}\|\le\|\mathbf{u}\|+\|\mathbf{v}\|$.
- Angle: $\cos\theta=\dfrac{\mathbf{u}\cdot\mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}$.
- Parallelogram law: $\|\mathbf{u}+\mathbf{v}\|^2+\|\mathbf{u}-\mathbf{v}\|^2=2\|\mathbf{u}\|^2+2\|\mathbf{v}\|^2$.
- Law of cosines: $\|\mathbf{u}-\mathbf{v}\|^2=\|\mathbf{u}\|^2+\|\mathbf{v}\|^2-2\mathbf{u}\cdot\mathbf{v}$.

**NumPy**: `x+y`, `x-y`, `c*x`, `x@y` or `np.dot(x,y)`, `x*y` (elementwise), `np.linalg.norm`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

- `np.dot(a,b)` / `a @ b`: inner product for 1-D, matrix product for 2-D.
- `x * y`: elementwise (Hadamard) product, **not** a dot product.
- `np.linalg.norm(x, ord=2, axis=None)`: with `axis=1` it computes row-wise norms for a matrix of vectors.
- `np.arccos(np.clip(c, -1, 1))`: angle in radians; always clip to avoid domain errors.
- Broadcasting rules: shapes `(n,)` and `()` broadcast; `(n,)` and `(m,)` only if equal.

## 7. My practical examples

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = np.array([4.0, -1.0, 2.0])

print("x+y      :", x + y)
print("x-y      :", x - y)
print("2x       :", 2 * x)
print("x . y    :", x @ y)
print("x * y    :", x * y)          # elementwise, not the dot product

nx, ny = np.linalg.norm(x), np.linalg.norm(y)
cos = (x @ y) / (nx * ny)
theta = np.degrees(np.arccos(np.clip(cos, -1, 1)))
print(f"|x|={nx:.4f} |y|={ny:.4f} cos={cos:.4f} angle={theta:.2f} deg")

# projection of x onto y and the orthogonal remainder
proj = (x @ y) / (y @ y) * y
resid = x - proj
print("proj:", proj, "| residual . y (should be ~0):", resid @ y)

# verify identities numerically
print("Cauchy-Schwarz:", abs(x @ y) <= nx * ny)
print("Triangle      :", np.linalg.norm(x + y) <= nx + ny)
lhs = np.linalg.norm(x + y)**2 + np.linalg.norm(x - y)**2
rhs = 2 * nx**2 + 2 * ny**2
print("Parallelogram :", np.isclose(lhs, rhs))

# gradient descent step: w <- w - eta * g
w = np.array([1.0, 1.0]); g = np.array([0.5, -2.0]); eta = 0.1
print("updated w:", w - eta * g)

# mean of vectors (e.g. averaging embeddings)
E = np.random.default_rng(0).normal(size=(5, 4))
print("mean embedding:", E.mean(axis=0))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `*` when you want the dot product (elementwise vs inner product).
- Not clipping cosine before `arccos` (floating-point can give 1.0000000002 and `nan`).
- Adding vectors of different dimension; NumPy may broadcast silently when shapes happen to be compatible, giving a wrong but valid result.
- Treating the dot product as always positive (it is negative for angles >90 degrees).
- Mutating arrays in place (`x += y`) when you needed a new array.
- Forgetting the conjugate for complex vectors.

## 9. Edge cases

- Dot product with the zero vector is 0, but this does not imply the other vector is zero.
- Two nonzero vectors can have dot product 0 (orthogonal).
- Parallel vectors: $\cos\theta=\pm1$; antiparallel gives $-1$.
- Very long vectors: sum of products accumulates rounding error; consider `np.float64` or pairwise summation (`np.sum` already does pairwise).
- High dimension: random vectors are almost orthogonal, so dot products concentrate near 0.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/02 - Vectors|Vectors]] — the objects being combined
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]] — dot product in depth
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/42 - Hadamard Product|Hadamard Product]] — Hadamard (elementwise) product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/44 - Vector Norms|Vector Norms]] — norms generalize "length"
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/49 - Cosine Similarity|Cosine Similarity]] — cosine similarity uses the angle formula
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]] — projections are built from dot products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/06 - Linear Combinations|Linear Combinations]] — linear combinations combine scaling and addition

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/02 - Vectors|Vectors]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/04 - Vector Spaces|Vector Spaces]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
