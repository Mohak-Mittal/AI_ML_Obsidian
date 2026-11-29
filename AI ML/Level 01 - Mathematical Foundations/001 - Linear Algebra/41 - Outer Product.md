---
title: "Outer Product"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Outer Product

## 1. What is it?

The **outer product** of $\mathbf{u}\in\mathbb{R}^m$ and $\mathbf{v}\in\mathbb{R}^n$ is the $m\times n$ matrix $\mathbf{u}\mathbf{v}^\top$ with entries $(\mathbf{u}\mathbf{v}^\top)_{ij}=u_iv_j$. It always has **rank 1** (unless one vector is zero).

Intuition: each row is a multiple of $\mathbf{v}^\top$; each column is a multiple of $\mathbf{u}$. It builds a table from two lists (like a multiplication table). The dot product collapses two vectors to a scalar; the outer product expands them to a matrix.

## 2. Why does it exist?

Matrices are sums of outer products: $AB=\sum_k\mathbf{a}_k\mathbf{b}_k^\top$; SVD writes $A=\sum_i\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ (a sum of rank-1 pieces); covariance is $\tfrac1N\sum\mathbf{x}_i\mathbf{x}_i^\top$; gradients of linear layers are outer products $\delta\mathbf{x}^\top$; Hebbian learning updates weights by $\mathbf{y}\mathbf{x}^\top$; attention maps and low-rank adaptation (LoRA) use them.

## 3. When should I use it?

- Gradient of $\mathbf{w}^\top\mathbf{x}$-type layers: $\nabla_W\mathcal{L}=\boldsymbol\delta\,\mathbf{x}^\top$.
- Building covariance and projection matrices.
- Rank-1 updates (Sherman-Morrison).
- Low-rank factorizations and compression.

## 4. How does it work?

$\mathbf{u}=(1,2,3)^\top$, $\mathbf{v}=(4,5)^\top$: $\mathbf{u}\mathbf{v}^\top=\begin{pmatrix}4&5\\8&10\\12&15\end{pmatrix}$.

**Projection onto direction $\mathbf{q}$** (unit): $P=\mathbf{q}\mathbf{q}^\top$. **Covariance**: $\Sigma=\tfrac1N\sum(\mathbf{x}_i-\boldsymbol\mu)(\mathbf{x}_i-\boldsymbol\mu)^\top$. **Matrix multiplication**: sum of outer products of columns of $A$ and rows of $B$.

## 5. Syntax, rules and mathematics

- $\operatorname{rank}(\mathbf{u}\mathbf{v}^\top)=1$; $\|\mathbf{u}\mathbf{v}^\top\|_F=\|\mathbf{u}\|\|\mathbf{v}\|$; $\|\cdot\|_2$ same.
- $(\mathbf{u}\mathbf{v}^\top)\mathbf{x}=\mathbf{u}(\mathbf{v}^\top\mathbf{x})$ (cheap: $O(m+n)$).
- $\operatorname{tr}(\mathbf{u}\mathbf{v}^\top)=\mathbf{v}^\top\mathbf{u}$.
- $(\mathbf{u}\mathbf{v}^\top)^\top=\mathbf{v}\mathbf{u}^\top$.
- Nonzero eigenvalue of $\mathbf{u}\mathbf{v}^\top$ (square): $\mathbf{v}^\top\mathbf{u}$.
- $\mathbf{u}\mathbf{u}^\top\succeq0$.
- Equivalent to the Kronecker product of a column and a row.

**NumPy**: `np.outer(u,v)`, `u[:,None]*v[None,:]`, `np.einsum('i,j->ij',u,v)`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.outer` flattens inputs; for batches use `np.einsum('bi,bj->bij', U, V)`. Memory is $mn$, so never form it explicitly if you only need its action on a vector.

## 7. My practical examples

```python
import numpy as np

u, v = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0])
M = np.outer(u, v)
print(M, "| rank:", np.linalg.matrix_rank(M), "| ||M||_F = |u||v|:", np.isclose(np.linalg.norm(M), np.linalg.norm(u) * np.linalg.norm(v)))

# cheap application without forming the matrix
x = np.array([1.0, -1.0])
print("(u v^T) x:", M @ x, "| u (v.x):", u * (v @ x))

# matrix multiplication = sum of outer products
rng = np.random.default_rng(0)
A, B = rng.normal(size=(4, 3)), rng.normal(size=(3, 5))
print("sum of outer products:", np.allclose(A @ B, sum(np.outer(A[:, k], B[k]) for k in range(3))))

# SVD: sum of rank-1 pieces; reconstruct from top-k
U, s, Vt = np.linalg.svd(A, full_matrices=False)
A1 = s[0] * np.outer(U[:, 0], Vt[0])
print("rank-1 approx error:", np.linalg.norm(A - A1).round(4), "| s1:", s[0].round(4))

# gradient of a linear layer is an outer product
W = rng.normal(size=(3, 4)); xin = rng.normal(size=4); target = rng.normal(size=3)
delta = W @ xin - target
grad = np.outer(delta, xin)                  # dL/dW for L = 0.5||Wx - t||^2
eps = 1e-6; Wp = W.copy(); Wp[1, 2] += eps
num = (0.5 * np.sum((Wp @ xin - target) ** 2) - 0.5 * np.sum(delta ** 2)) / eps
print("analytic vs numeric gradient:", grad[1, 2].round(6), num.round(6))

# projection matrix and covariance
q = np.array([1.0, 1.0]) / np.sqrt(2); P = np.outer(q, q)
print("P^2 = P:", np.allclose(P @ P, P))
X = rng.normal(size=(100, 3)); Xc = X - X.mean(0)
print("cov by outer products:", np.allclose(sum(np.outer(r, r) for r in Xc) / 99, np.cov(X.T)))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Mixing up `u @ v` (dot product) with `np.outer(u, v)`.
- Forming a huge outer-product matrix instead of using the factored form.
- Forgetting that the outer product has rank 1, so sums of $r$ of them have rank $\le r$.
- Wrong order: $\mathbf{u}\mathbf{v}^\top\neq\mathbf{v}\mathbf{u}^\top$ (transpose of each other).
- Using `np.dot(u[:,None], v[None,:])` incorrectly (it is fine but verbose; check shapes).

## 9. Edge cases

- If either vector is zero, the result is the zero matrix.
- For $\mathbf{u}=\mathbf{v}$ the result is symmetric PSD.
- Complex vectors: $\mathbf{u}\mathbf{v}^H$ (conjugate transpose).
- Outer products of more than two vectors produce tensors (rank-1 tensors).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/39 - Dot Product|Dot Product]] — the dot product is the contraction counterpart
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/13 - Matrix Multiplication|Matrix Multiplication]] — matrix multiplication as a sum of outer products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD expands a matrix into rank-1 outer products
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/77 - Low-Rank Approximation|Low-Rank Approximation]] — low-rank approximation keeps the leading ones
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/32 - Rank|Rank]] — rank-1 matrices
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/88 - CP Decomposition|CP Decomposition]] — CP decomposition sums outer products of vectors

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/40 - Cross Product|Cross Product]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/42 - Hadamard Product|Hadamard Product]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
