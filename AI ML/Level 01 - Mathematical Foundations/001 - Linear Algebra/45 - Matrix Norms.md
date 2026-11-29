---
title: "Matrix Norms"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Matrix Norms

## 1. What is it?

A **matrix norm** $\|\cdot\|:\mathbb{R}^{m\times n}\to\mathbb{R}_{\ge0}$ measures the size of a matrix: positive definite, homogeneous, and satisfying the triangle inequality. Two families matter:

- **Entrywise norms** treat the matrix as a long vector: Frobenius $\|A\|_F=\sqrt{\sum a_{ij}^2}$, max norm $\max|a_{ij}|$, entrywise $\ell_1$.
- **Induced (operator) norms** measure the largest stretch: $\|A\|_{p}=\max_{\mathbf{x}\ne0}\|A\mathbf{x}\|_p/\|\mathbf{x}\|_p$. Examples: $\|A\|_1$ = max column sum, $\|A\|_\infty$ = max row sum, $\|A\|_2$ = largest singular value (spectral norm).

A norm is **submultiplicative** if $\|AB\|\le\|A\|\|B\|$ (true for induced norms and Frobenius).

## 2. Why does it exist?

Matrix norms quantify error, stability and capacity: condition numbers, convergence of iterations ($\rho(A)<1$), weight decay and spectral normalization in GANs, Lipschitz constants of layers, nuclear-norm regularization for low-rank recovery, and perturbation bounds for solving systems.

## 3. When should I use it?

- Bounding how much a layer can amplify inputs (Lipschitz constant $=\|W\|_2$).
- Measuring approximation error: $\|A-A_k\|_F$.
- Regularization: Frobenius (weight decay), nuclear norm (low rank), $\ell_{2,1}$ (group sparsity).
- Convergence analysis of iterative methods.

## 4. How does it work?

For $A=\begin{pmatrix}1&-2\\3&4\end{pmatrix}$: $\|A\|_1=\max(4,6)=6$ (column sums), $\|A\|_\infty=\max(3,7)=7$ (row sums), $\|A\|_F=\sqrt{30}\approx5.48$, $\|A\|_2=\sigma_1\approx5.46$.

**Nuclear norm** $\|A\|_*=\sum\sigma_i$ (convex surrogate of rank), **Schatten-$p$** norms $(\sum\sigma_i^p)^{1/p}$ unify Frobenius ($p=2$), spectral ($p=\infty$) and nuclear ($p=1$).

## 5. Syntax, rules and mathematics

- $\|A\|_2=\sigma_{\max}(A)=\sqrt{\lambda_{\max}(A^\top A)}$.
- $\|A\|_2\le\|A\|_F\le\sqrt{\operatorname{rank}A}\,\|A\|_2$.
- $\|A\|_2\le\sqrt{\|A\|_1\|A\|_\infty}$.
- $\|A\mathbf{x}\|\le\|A\|\|\mathbf{x}\|$ (compatibility).
- Spectral radius: $\rho(A)\le\|A\|$ for any induced norm, and $\rho(A)=\lim\|A^k\|^{1/k}$.
- Unitary invariance: $\|UAV\|_2=\|A\|_2$, $\|UAV\|_F=\|A\|_F$.

**NumPy**: `np.linalg.norm(A, ord='fro'|1|2|np.inf|'nuc')`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

For matrices `ord=2` gives the spectral norm (an SVD), `ord='fro'` the default, `ord='nuc'` the nuclear norm, `ord=1`/`np.inf` max column/row sum. For vectors `ord=2` is Euclidean.

## 7. My practical examples

```python
import numpy as np

A = np.array([[1.0, -2.0], [3.0, 4.0]])
for o in (1, np.inf, 'fro', 2, 'nuc'):
    print(f"ord={o!s:>4}:", np.linalg.norm(A, o).round(4))
s = np.linalg.svd(A, compute_uv=False)
print("sigma:", s.round(4), "| spectral = s1:", np.isclose(np.linalg.norm(A, 2), s[0]), "| nuclear = sum s:", np.isclose(np.linalg.norm(A, 'nuc'), s.sum()))

# induced norm definition by brute force
th = np.linspace(0, 2 * np.pi, 100000); X = np.vstack([np.cos(th), np.sin(th)])
print("max ||Ax|| over unit circle ~", np.linalg.norm(A @ X, axis=0).max().round(4))

# inequalities
rng = np.random.default_rng(0); B = rng.normal(size=(6, 4))
n2, nf = np.linalg.norm(B, 2), np.linalg.norm(B, 'fro')
print("2 <= F <= sqrt(rank)*2:", n2 <= nf <= np.sqrt(np.linalg.matrix_rank(B)) * n2)
print("submultiplicative:", np.linalg.norm(A @ A, 2) <= np.linalg.norm(A, 2) ** 2 + 1e-12)

# spectral radius vs norms and convergence of powers
M = np.array([[0.5, 0.4], [0.0, 0.6]])
print("spectral radius:", np.abs(np.linalg.eigvals(M)).max(), "| ||M^50||:", np.linalg.norm(np.linalg.matrix_power(M, 50)))

# Lipschitz constant of a linear layer and spectral normalization
W = rng.normal(size=(8, 8))
Wsn = W / np.linalg.norm(W, 2)
print("after spectral norm, ||W||_2 =", np.linalg.norm(Wsn, 2).round(6))

# power iteration estimate of the spectral norm
v = rng.normal(size=8)
for _ in range(100): v = W.T @ (W @ v); v /= np.linalg.norm(v)
print("power iteration:", np.linalg.norm(W @ v).round(6), "| exact:", np.linalg.norm(W, 2).round(6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Believing `np.linalg.norm(A)` returns the spectral norm (default is Frobenius for matrices).
- Mixing `ord=1` for vectors (sum of abs) and for matrices (max column sum).
- Using the Frobenius norm when you need the worst-case amplification (spectral).
- Forgetting that unrelated norms differ by dimension-dependent factors.
- Computing the spectral norm with a full SVD when power iteration would suffice.

## 9. Edge cases

- All matrix norms are equivalent in finite dimension, but constants matter.
- The max-entry norm is not submultiplicative.
- $\|A\|_2=|\lambda|_{\max}$ only for normal matrices; otherwise $\rho(A)<\|A\|_2$.
- Rectangular matrices: induced norms use input/output dimensions separately.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/44 - Vector Norms|Vector Norms]] — matrix norms extend vector norms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/46 - Frobenius Norm|Frobenius Norm]] — Frobenius norm
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/47 - Spectral Norm|Spectral Norm]] — spectral norm
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — singular values define spectral, nuclear and Schatten norms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — condition number uses induced norms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/78 - Eckart-Young Theorem|Eckart-Young Theorem]] — Eckart-Young is stated in spectral and Frobenius norms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/82 - Power Iteration|Power Iteration]] — power iteration estimates the spectral norm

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/44 - Vector Norms|Vector Norms]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/46 - Frobenius Norm|Frobenius Norm]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
