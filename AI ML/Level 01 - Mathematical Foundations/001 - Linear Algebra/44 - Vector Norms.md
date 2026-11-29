---
title: "Vector Norms"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Vector Norms

## 1. What is it?

A **vector norm** is a function $\|\cdot\|:V\to\mathbb{R}_{\ge0}$ measuring the "size" of a vector, satisfying: (1) $\|\mathbf{x}\|=0\iff\mathbf{x}=\mathbf{0}$; (2) homogeneity $\|c\mathbf{x}\|=|c|\|\mathbf{x}\|$; (3) the triangle inequality $\|\mathbf{x}+\mathbf{y}\|\le\|\mathbf{x}\|+\|\mathbf{y}\|$.

The $\ell_p$ norms: $\|\mathbf{x}\|_p=(\sum|x_i|^p)^{1/p}$ for $p\ge1$. Special cases: $\ell_1$ (Manhattan), $\ell_2$ (Euclidean), $\ell_\infty$ (max). The "$\ell_0$ norm" (number of nonzeros) is *not* a norm.

Intuition: each norm defines a different unit ball: diamond ($\ell_1$), circle ($\ell_2$), square ($\ell_\infty$).

## 2. Why does it exist?

Norms define distance, error, convergence and regularization. $\ell_2$ gives least squares and ridge; $\ell_1$ promotes sparsity (lasso); $\ell_\infty$ models worst-case perturbations (adversarial robustness); gradient clipping uses norms; normalization layers divide by norms. Choosing a norm is choosing what "small" means.

## 3. When should I use it?

- Loss functions: MSE ($\ell_2^2$), MAE ($\ell_1$), max error ($\ell_\infty$).
- Regularization: ridge ($\ell_2$), lasso ($\ell_1$), elastic net.
- Adversarial perturbation budgets: $\|\boldsymbol\delta\|_\infty\le\epsilon$.
- Gradient clipping by global norm; unit-norm embeddings.

## 4. How does it work?

$\mathbf{x}=(3,-4)$: $\|\mathbf{x}\|_1=7$, $\|\mathbf{x}\|_2=5$, $\|\mathbf{x}\|_\infty=4$. Always $\|\mathbf{x}\|_\infty\le\|\mathbf{x}\|_2\le\|\mathbf{x}\|_1$.

**Why $\ell_1$ gives sparsity**: the diamond-shaped ball has corners on the axes; the minimizer of a loss subject to $\|\mathbf{w}\|_1\le t$ often lands on a corner (some coordinates exactly 0). The $\ell_2$ ball is smooth, so it shrinks but rarely zeros coordinates.

**Normalizing**: $\hat{\mathbf{x}}=\mathbf{x}/\|\mathbf{x}\|$.

## 5. Syntax, rules and mathematics

- Equivalence in finite dimension: $\|\mathbf{x}\|_\infty\le\|\mathbf{x}\|_2\le\sqrt n\|\mathbf{x}\|_\infty$, $\|\mathbf{x}\|_2\le\|\mathbf{x}\|_1\le\sqrt n\|\mathbf{x}\|_2$.
- Hölder: $|\mathbf{x}\cdot\mathbf{y}|\le\|\mathbf{x}\|_p\|\mathbf{y}\|_q$ with $1/p+1/q=1$.
- Cauchy-Schwarz is Hölder with $p=q=2$.
- Dual norms: $\ell_1\leftrightarrow\ell_\infty$, $\ell_2\leftrightarrow\ell_2$.
- Weighted norm: $\|\mathbf{x}\|_A=\sqrt{\mathbf{x}^\top A\mathbf{x}}$, $A\succ0$.
- Subgradient of $\|\mathbf{x}\|_1$: $\operatorname{sign}(\mathbf{x})$ (set-valued at 0); gradient of $\|\mathbf{x}\|_2^2$ is $2\mathbf{x}$.

**NumPy**: `np.linalg.norm(x, ord=1|2|np.inf|p)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.norm(x, ord=None, axis=None, keepdims=False)`: `ord=None` flattens and returns the 2-norm. For batches use `axis=1`. `ord=0` counts nonzeros; `ord<1` returns a quasi-norm (not a true norm).

## 7. My practical examples

```python
import numpy as np

x = np.array([3.0, -4.0])
for p in (1, 2, np.inf):
    print(f"l{p}:", np.linalg.norm(x, ord=p))
print("l0 'norm' (nonzeros):", np.linalg.norm(np.array([0, 2.0, 0, -1.0]), ord=0))

# inequalities
rng = np.random.default_rng(0); v = rng.normal(size=10)
n1, n2, ni = (np.linalg.norm(v, o) for o in (1, 2, np.inf))
print("inf <= 2 <= 1:", ni <= n2 <= n1, "| 2 <= sqrt(n) inf:", n2 <= np.sqrt(10) * ni)

# Hölder with dual norms (1, inf)
w = rng.normal(size=10)
print("Hölder:", abs(v @ w) <= np.linalg.norm(v, 1) * np.linalg.norm(w, np.inf))

# l1 gives sparse solutions, l2 does not
from sklearn.linear_model import Lasso, Ridge
X = rng.normal(size=(100, 20)); wtrue = np.zeros(20); wtrue[:3] = [3, -2, 1.5]
y = X @ wtrue + 0.1 * rng.normal(size=100)
print("lasso nonzeros:", np.sum(np.abs(Lasso(alpha=0.1).fit(X, y).coef_) > 1e-8),
      "| ridge nonzeros:", np.sum(np.abs(Ridge(alpha=10).fit(X, y).coef_) > 1e-8))

# triangle inequality violated by p<1 (quasi-norm)
a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0]); p = 0.5
q = lambda z: (np.abs(z) ** p).sum() ** (1 / p)
print("p=0.5: |a+b| =", q(a + b), "> |a|+|b| =", q(a) + q(b))

# gradient clipping by global norm
g = rng.normal(size=100) * 10; max_norm = 1.0
g_clipped = g * min(1.0, max_norm / np.linalg.norm(g))
print("clipped norm:", np.linalg.norm(g_clipped).round(4))

# batch normalization of embeddings
E = rng.normal(size=(5, 8)); E /= np.linalg.norm(E, axis=1, keepdims=True)
print("unit rows:", np.linalg.norm(E, axis=1).round(6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Calling the $\ell_0$ "norm" a norm.
- Using $\ell_2^2$ and $\ell_2$ interchangeably (different convexity/gradients).
- Forgetting `axis=` for batched norms.
- Dividing by a norm of zero (add $\epsilon$).
- Comparing norms across different dimensions without scaling.

## 9. Edge cases

- Zero vector has norm 0 in every norm.
- $p<1$ is non-convex and violates the triangle inequality.
- $\ell_2$ norm of huge vectors may overflow if computed naively (library routines scale).
- In infinite dimensions norms are not equivalent.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]] — the $\ell_2$ norm comes from the dot product
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/45 - Matrix Norms|Matrix Norms]] — matrix norms extend vector norms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/48 - Distance Metrics|Distance Metrics]] — distance metrics are induced by norms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/49 - Cosine Similarity|Cosine Similarity]] — cosine similarity normalizes by $\ell_2$ norms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/46 - Frobenius Norm|Frobenius Norm]] — Frobenius norm is the $\ell_2$ norm of the flattened matrix
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/70 - Least Squares Solution|Least Squares Solution]] — least squares minimizes an $\ell_2$ norm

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/43 - Kronecker Product|Kronecker Product]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/45 - Matrix Norms|Matrix Norms]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
