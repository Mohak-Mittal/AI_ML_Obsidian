---
title: "Vectors"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Vectors

## 1. What is it?

A **vector** is an element of a vector space. Concretely, in $\mathbb{R}^n$ it is an ordered list of $n$ real numbers $\mathbf{x}=(x_1,\dots,x_n)^\top$. Three equivalent mental models, and you need all three:

1. **Geometric**: an arrow with a length and a direction (from the origin to a point). Position vectors, velocities and forces are examples.
2. **Algebraic / data**: a list of numbers. A house described by (area, bedrooms, age, distance) is a vector in $\mathbb{R}^4$; a 28x28 grayscale image flattened is a vector in $\mathbb{R}^{784}$; a word embedding is a vector in $\mathbb{R}^{300}$ or more.
3. **Abstract**: anything that can be added and scaled while obeying the vector space axioms (polynomials, functions, matrices are all "vectors" in that sense).

By default in this vault, vectors are **column vectors**: $\mathbf{x}\in\mathbb{R}^{n\times1}$. Its transpose $\mathbf{x}^\top$ is a row vector in $\mathbb{R}^{1\times n}$.

## 2. Why does it exist?

Machine learning represents everything as vectors: a sample is a feature vector, model parameters are a weight vector, a gradient is a vector, a hidden layer's activation is a vector. Once data is a vector you can measure distance, similarity and angle, project it, cluster it, and transform it with matrices.

The geometric view gives intuition (nearby points are similar; directions are features), while the algebraic view gives computation. Switching between the two is the core skill of linear algebra for ML.

## 3. When should I use it?

- Representing a data point: $\mathbf{x}^{(i)}\in\mathbb{R}^d$ (d features).
- Representing parameters: $\mathbf{w}\in\mathbb{R}^d$ in linear/logistic regression; all weights of a network flattened into one vector $\boldsymbol\theta$.
- Representing gradients $\nabla_{\mathbf{w}}\mathcal{L}\in\mathbb{R}^d$ (same shape as $\mathbf{w}$).
- Embeddings for words, users, items, nodes of graphs.
- Representing one-hot labels and probability distributions over classes (a probability vector is non-negative and sums to 1).

## 4. How does it work?

**Building vectors**: stack numbers. $\mathbf{x}=\begin{pmatrix}x_1\\x_2\\\vdots\\x_n\end{pmatrix}$.

**Indexing**: $x_i$ is the $i$-th component (math is 1-indexed, NumPy is 0-indexed, so `x[0]` is $x_1$).

**Special vectors**: the zero vector $\mathbf{0}$; the ones vector $\mathbf{1}$; the standard basis vectors $\mathbf{e}_i$ (a 1 in position $i$, zeros elsewhere); every vector decomposes as $\mathbf{x}=\sum_i x_i\mathbf{e}_i$.

**Length (magnitude)**: $\|\mathbf{x}\|_2=\sqrt{x_1^2+\dots+x_n^2}$. A **unit vector** has length 1; any nonzero vector can be normalized: $\hat{\mathbf{x}}=\mathbf{x}/\|\mathbf{x}\|$.

**Worked example**: $\mathbf{x}=(3,4)$. Length $=\sqrt{9+16}=5$. Unit vector $=(0.6,0.8)$. Check: $0.36+0.64=1$.

## 5. Syntax, rules and mathematics

**Vector space $\mathbb{R}^n$**: for $\mathbf{x},\mathbf{y}\in\mathbb{R}^n$ and scalar $c$,

$$\mathbf{x}+\mathbf{y}=(x_i+y_i)_i,\qquad c\,\mathbf{x}=(c\,x_i)_i.$$

**Equality**: $\mathbf{x}=\mathbf{y}\iff x_i=y_i\ \forall i$.

**Row vs column**: $\mathbf{x}\in\mathbb{R}^{n\times1}$, $\mathbf{x}^\top\in\mathbb{R}^{1\times n}$.

**NumPy**: `x = np.array([1., 2., 3.])` has shape `(3,)` (1-D, neither row nor column). Make explicit column/row with `x.reshape(-1,1)` / `x.reshape(1,-1)` or `x[:,None]` / `x[None,:]`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

- `np.array(list, dtype=...)`: dtype chooses precision (`float32` for deep learning).
- `x.shape`, `x.ndim`, `x.size`, `x.dtype`.
- `np.zeros(n)`, `np.ones(n)`, `np.arange(n)`, `np.linspace(a, b, n)`, `np.eye(n)[i]` (one-hot).
- `np.linalg.norm(x, ord=2)`: length; `ord=1` is the L1 norm, `ord=np.inf` the max norm.
- Output of `x[i]` is a scalar; `x[i:j]` is a vector (view, not copy).

## 7. My practical examples

```python
import numpy as np

x = np.array([3.0, 4.0])
print("shape:", x.shape, "ndim:", x.ndim)

# length and unit vector
length = np.linalg.norm(x)
x_hat = x / length
print("length:", length, "| unit:", x_hat, "| norm of unit:", np.linalg.norm(x_hat))

# row / column forms
col = x.reshape(-1, 1)
row = x.reshape(1, -1)
print("col shape:", col.shape, "row shape:", row.shape)

# standard basis decomposition  x = sum x_i e_i
E = np.eye(2)
recon = sum(x[i] * E[i] for i in range(2))
print("reconstruction:", recon)

# a data point as a feature vector: [area_m2, bedrooms, age_years]
house = np.array([120.0, 3, 15])
weights = np.array([2000.0, 5000.0, -300.0])
price = weights @ house
print("predicted price:", price)

# an image as a vector
img = np.arange(16).reshape(4, 4)
vec = img.flatten()
print("image -> vector:", vec.shape)

# slicing returns a view (not a copy)
v = np.arange(5.0)
w = v[1:4]
w[0] = 99
print("v after modifying slice:", v)

# probability vector check
p = np.array([0.2, 0.5, 0.3])
print("valid probability vector:", np.all(p >= 0) and np.isclose(p.sum(), 1))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Confusing shape `(n,)`, `(n,1)` and `(1,n)`. `x @ x` works for 1-D but `x @ x` for two `(n,1)` arrays fails; `x @ x.T` for `(n,1)` gives an $n\times n$ matrix.
- Normalizing the zero vector (division by zero).
- Thinking a slice is a copy; modifying it mutates the original array.
- Using Python lists for numeric work; `[1,2]+[3,4]` concatenates, not adds.
- Mixing 0-based code indices with 1-based math indices.
- Treating all vectors as points; direction vectors and position vectors behave differently under translation.

## 9. Edge cases

- Empty vector in $\mathbb{R}^0$: shape `(0,)`, its norm is 0.
- The zero vector has no direction; angle with it is undefined.
- Very large components can overflow when squaring inside the norm (use `np.linalg.norm`, which is scaled safely, or scale first).
- Integer dtype vectors: `np.array([1,2,3])/2` becomes float but `//` and in-place ops keep integers.
- Vectors with `nan` or `inf` poison norms, dot products and gradients.
- Complex vectors need the conjugate transpose $\mathbf{x}^H$ for length: $\|\mathbf{x}\|^2=\mathbf{x}^H\mathbf{x}$.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/01 - Scalars|Scalars]] — components of a vector are scalars
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/03 - Vector Operations|Vector Operations]] — what you can do with vectors: add, scale, dot, norm
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/04 - Vector Spaces|Vector Spaces]] — vectors live in a vector space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/44 - Vector Norms|Vector Norms]] — norms measure vector length in different ways
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]] — the dot product gives similarity and angle
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/52 - Orthonormal Basis|Orthonormal Basis]] — orthonormal basis vectors give clean coordinates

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/01 - Scalars|Scalars]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/03 - Vector Operations|Vector Operations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
