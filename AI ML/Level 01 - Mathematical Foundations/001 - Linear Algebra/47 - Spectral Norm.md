---
title: "Spectral Norm"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Spectral Norm

## 1. What is it?

The **spectral norm** $\|A\|_2$ of a matrix is its largest singular value: $\|A\|_2=\sigma_{\max}(A)=\max_{\|\mathbf{x}\|_2=1}\|A\mathbf{x}\|_2$. It is the maximum factor by which $A$ can stretch a vector, and the operator norm induced by the Euclidean vector norm.

Intuition: take the unit sphere, apply $A$ to get an ellipsoid; $\|A\|_2$ is the length of the ellipsoid's longest semi-axis.

## 2. Why does it exist?

It is the worst-case amplification: the Lipschitz constant of a linear layer, the key quantity in stability and conditioning ($\kappa_2=\sigma_{\max}/\sigma_{\min}$), exploding/vanishing gradients, spectral normalization of GAN discriminators and robustness certificates, and in random matrix theory.

## 3. When should I use it?

- Bounding sensitivity of layers and networks: $\|f(\mathbf{x})-f(\mathbf{y})\|\le\prod_l\|W_l\|_2\|\mathbf{x}-\mathbf{y}\|$.
- Spectral normalization and spectral-norm regularization.
- Step-size bounds: gradient descent on $\tfrac12\mathbf{x}^\top A\mathbf{x}$ needs $\eta<2/\lambda_{\max}$.
- Condition numbers and convergence rates.

## 4. How does it work?

Compute via SVD ($O(\min(mn^2,m^2n))$) or cheaply by **power iteration** on $A^\top A$: repeat $\mathbf{v}\leftarrow A^\top A\mathbf{v}/\|A^\top A\mathbf{v}\|$; then $\|A\|_2\approx\|A\mathbf{v}\|$. For symmetric PSD matrices, $\|A\|_2=\lambda_{\max}$.

**Example**: $\operatorname{diag}(3,1)$ has $\|A\|_2=3$ (stretches the $x$-axis by 3). A rotation has $\|A\|_2=1$.

## 5. Syntax, rules and mathematics

- $\|A\|_2=\sqrt{\lambda_{\max}(A^\top A)}$.
- $\|A\|_2\le\|A\|_F$; $\|A\|_2\le\sqrt{\|A\|_1\|A\|_\infty}$.
- $\|A^\top\|_2=\|A\|_2$; $\|A^\top A\|_2=\|A\|_2^2$.
- Submultiplicative: $\|AB\|_2\le\|A\|_2\|B\|_2$.
- Unitarily invariant.
- Dual of the nuclear norm: $\|A\|_2=\max_{\|B\|_*\le1}\langle A,B\rangle$.
- $\rho(A)\le\|A\|_2$, with equality for normal matrices.

**SciPy**: `scipy.sparse.linalg.svds(A, k=1)` for large sparse matrices.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.norm(A, 2)` runs a full SVD; for big matrices use `svds(A, k=1, return_singular_vectors=False)` or power iteration.

## 7. My practical examples

```python
import numpy as np
from scipy.sparse.linalg import svds

rng = np.random.default_rng(0)
A = rng.normal(size=(50, 30))
s_full = np.linalg.svd(A, compute_uv=False)
print("spectral norm:", np.linalg.norm(A, 2).round(6), "| sigma_max:", s_full[0].round(6))

# definition: sup over unit vectors; the maximizer is the top right-singular vector
U, S, Vt = np.linalg.svd(A)
v1 = Vt[0]
print("||A v1|| =", np.linalg.norm(A @ v1).round(6))
rand_unit = rng.normal(size=(30, 2000)); rand_unit /= np.linalg.norm(rand_unit, axis=0)
print("random directions never exceed it:", np.linalg.norm(A @ rand_unit, axis=0).max() <= S[0] + 1e-9)

# power iteration
v = rng.normal(size=30)
for _ in range(200):
    v = A.T @ (A @ v); v /= np.linalg.norm(v)
print("power iteration:", np.linalg.norm(A @ v).round(6))

# sparse / large: svds
print("svds:", svds(A, k=1, return_singular_vectors=False)[0].round(6))

# ||A^T A||_2 = ||A||_2^2 and equality with eigenvalues for symmetric PSD
print("A^T A identity:", np.isclose(np.linalg.norm(A.T @ A, 2), np.linalg.norm(A, 2) ** 2))
Sym = A.T @ A
print("PSD: lambda_max =", np.linalg.eigvalsh(Sym).max().round(4), "= norm:", np.linalg.norm(Sym, 2).round(4))

# Lipschitz bound of a 3-layer linear network
Ws = [rng.normal(size=(30, 30)) / 6 for _ in range(3)]
bound = np.prod([np.linalg.norm(W, 2) for W in Ws])
x, y = rng.normal(size=30), rng.normal(size=30)
f = lambda z: Ws[2] @ (Ws[1] @ (Ws[0] @ z))
print("Lipschitz bound holds:", np.linalg.norm(f(x) - f(y)) <= bound * np.linalg.norm(x - y))

# spectral normalization
W = rng.normal(size=(20, 20)); Wn = W / np.linalg.norm(W, 2)
print("normalized norm:", np.linalg.norm(Wn, 2).round(6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Mistaking the spectral norm for the largest eigenvalue (only true for symmetric PSD / normal matrices in absolute value).
- Using `ord=2` on large matrices without realizing it needs an SVD.
- Normalizing by the spectral norm and forgetting the cost per training step (use 1 power iteration step).
- Mixing it up with the Frobenius norm.
- Assuming it multiplies across layers exactly (it is only an upper bound).

## 9. Edge cases

- Zero matrix has spectral norm 0; orthogonal matrices have 1.
- Rank-1 matrix: $\|\mathbf{u}\mathbf{v}^\top\|_2=\|\mathbf{u}\|\|\mathbf{v}\|$.
- Non-normal matrices can have $\rho(A)\ll\|A\|_2$, producing transient growth.
- Repeated top singular values make the maximizing direction non-unique.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/45 - Matrix Norms|Matrix Norms]] — member of the matrix-norm family
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/46 - Frobenius Norm|Frobenius Norm]] — upper-bounded by the Frobenius norm
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — equals $\sigma_{\max}$ of the SVD
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — condition number uses extreme singular values
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/82 - Power Iteration|Power Iteration]] — power iteration computes it cheaply
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/73 - Rayleigh Quotient|Rayleigh Quotient]] — Rayleigh quotient gives its variational definition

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/46 - Frobenius Norm|Frobenius Norm]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/48 - Distance Metrics|Distance Metrics]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
