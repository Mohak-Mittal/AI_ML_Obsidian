---
title: "Rayleigh Quotient"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Rayleigh Quotient

## 1. What is it?

The **Rayleigh quotient** of a symmetric matrix $A$ and nonzero vector $\mathbf{x}$ is $R_A(\mathbf{x})=\dfrac{\mathbf{x}^\top A\mathbf{x}}{\mathbf{x}^\top\mathbf{x}}$. It is the quadratic form evaluated on the unit direction of $\mathbf{x}$. Key fact: $\lambda_{\min}(A)\le R_A(\mathbf{x})\le\lambda_{\max}(A)$, with equality at the corresponding eigenvectors. Thus eigenvalues are solutions of optimization problems: $\lambda_{\max}=\max_{\mathbf{x}\ne0}R_A(\mathbf{x})$, $\lambda_{\min}=\min R_A$.

Intuition: the average stretch of $A$ in the direction $\mathbf{x}$; if $\mathbf{x}$ is an eigenvector the average equals the eigenvalue exactly.

## 2. Why does it exist?

It gives a variational characterization of eigenvalues, which justifies PCA ("maximize variance $\mathbf{w}^\top\Sigma\mathbf{w}$ subject to $\|\mathbf{w}\|=1$"), spectral clustering (Fiedler vector minimizes the Laplacian Rayleigh quotient), LDA (generalized Rayleigh quotient), and provides eigenvalue estimates that are accurate to *second* order in the eigenvector error. It underlies Rayleigh quotient iteration and Lanczos.

## 3. When should I use it?

- PCA: first component maximizes $R_\Sigma$.
- Spectral clustering: minimize $R_L$ with orthogonality to constants.
- Fisher's LDA: maximize $\dfrac{\mathbf{w}^\top S_B\mathbf{w}}{\mathbf{w}^\top S_W\mathbf{w}}$.
- Estimating eigenvalues from approximate eigenvectors; bounding $\lambda_{\max}$ (smoothness constants).

## 4. How does it work?

**Why bounds hold**: expand $\mathbf{x}=\sum c_i\mathbf{q}_i$; then $R(\mathbf{x})=\sum\lambda_ic_i^2/\sum c_i^2$, a weighted average of eigenvalues.

**Stationary points**: $\nabla R(\mathbf{x})=\dfrac2{\mathbf{x}^\top\mathbf{x}}(A\mathbf{x}-R(\mathbf{x})\mathbf{x})=0$ exactly when $\mathbf{x}$ is an eigenvector.

**Courant-Fischer min-max**: $\lambda_k=\min_{\dim S=k}\max_{\mathbf{x}\in S}R(\mathbf{x})$.

**Generalized form**: $\dfrac{\mathbf{x}^\top A\mathbf{x}}{\mathbf{x}^\top B\mathbf{x}}$ ($B\succ0$) yields the generalized eigenproblem $A\mathbf{x}=\lambda B\mathbf{x}$.

**Rayleigh quotient iteration**: $\mathbf{x}_{k+1}\propto(A-\mu_kI)^{-1}\mathbf{x}_k$ with $\mu_k=R(\mathbf{x}_k)$; cubic convergence for symmetric matrices.

## 5. Syntax, rules and mathematics

- Bounds: $\lambda_{\min}\le R\le\lambda_{\max}$.
- Error: $|R(\mathbf{x})-\lambda|=O(\|\mathbf{x}-\mathbf{v}\|^2)$ for $\mathbf{x}$ near eigenvector $\mathbf{v}$.
- Scale invariant: $R(c\mathbf{x})=R(\mathbf{x})$.
- Equals $\lambda$ iff $\mathbf{x}$ is an eigenvector.
- Complex Hermitian: $\mathbf{x}^HA\mathbf{x}/\mathbf{x}^H\mathbf{x}$ (real).
- Numerical range / field of values for non-normal matrices.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

No parameters besides $A$ (and $B$ for the generalized form). `scipy.linalg.eigh(A, B)` solves the generalized eigenproblem for LDA-type objectives.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import eigh

rng = np.random.default_rng(0)
M = rng.normal(size=(5, 5)); A = (M + M.T) / 2
w, Q = np.linalg.eigh(A)
R = lambda x: x @ A @ x / (x @ x)

xs = rng.normal(size=(5, 20000)); vals = np.einsum('ij,ik,kj->j', xs, A, xs) / np.einsum('ij,ij->j', xs, xs)
print("bounds:", w[0].round(4), "<=", vals.min().round(4), "...", vals.max().round(4), "<=", w[-1].round(4))
print("eigenvector attains bound:", np.isclose(R(Q[:, -1]), w[-1]), np.isclose(R(Q[:, 0]), w[0]))

# second-order accuracy
v = Q[:, -1]
for eps in (1e-1, 1e-2, 1e-3):
    xe = v + eps * rng.normal(size=5)
    print(f"eigenvector error {eps:.0e}: Rayleigh error {abs(R(xe) - w[-1]):.2e}")

# PCA as Rayleigh maximization via power iteration on the covariance
X = rng.normal(size=(500, 4)) @ np.diag([4, 2, 1, 0.5]); S = np.cov(X.T)
u = rng.normal(size=4)
for _ in range(100): u = S @ u; u /= np.linalg.norm(u)
print("max Rayleigh:", (u @ S @ u).round(4), "| lambda_max:", np.linalg.eigvalsh(S)[-1].round(4))

# Rayleigh quotient iteration (cubic convergence)
x = rng.normal(size=5); x /= np.linalg.norm(x)
for it in range(5):
    mu = R(x)
    try: x = np.linalg.solve(A - mu * np.eye(5), x)
    except np.linalg.LinAlgError: break
    x /= np.linalg.norm(x)
    print(f"iter {it}: residual {np.linalg.norm(A @ x - R(x) * x):.2e}")

# Fisher LDA as a generalized Rayleigh quotient
X0 = rng.normal(size=(100, 2)) + [0, 0]; X1 = rng.normal(size=(100, 2)) + [3, 1]
m0, m1 = X0.mean(0), X1.mean(0)
Sw = np.cov(X0.T) + np.cov(X1.T); Sb = np.outer(m1 - m0, m1 - m0)
vals, vecs = eigh(Sb, Sw)
print("LDA direction:", vecs[:, -1].round(3), "| proportional to Sw^-1 (m1-m0):", np.linalg.solve(Sw, m1 - m0).round(3))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Applying the bound to a non-symmetric matrix.
- Forgetting to divide by $\mathbf{x}^\top\mathbf{x}$ (then it is just a quadratic form).
- Believing a good Rayleigh value implies a good eigenvector (value is second-order accurate, vector only first-order).
- Using the standard quotient when the problem is generalized ($B\ne I$).
- Interpreting local stationary points as global extrema (only extreme eigenvalues give global bounds).

## 9. Edge cases

- Equality in the bounds only at eigenvectors.
- Repeated eigenvalues: the maximizer is any vector in the eigenspace.
- Near-singular $A-\mu I$ in Rayleigh iteration: solve carefully (it is the point!).
- Complex vectors require conjugation.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]] — the quadratic form being normalized
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]] — the spectral theorem gives the bounds
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/57 - Eigenvalues and Eigenvectors|Eigenvalues and Eigenvectors]] — eigenvalues are its stationary values
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/47 - Spectral Norm|Spectral Norm]] — spectral norm via $\lambda_{\max}(A^\top A)$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/82 - Power Iteration|Power Iteration]] — power iteration maximizes the quotient
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/83 - Krylov Subspace Methods|Krylov Subspace Methods]] — Lanczos builds Rayleigh-Ritz approximations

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/74 - Linear Transformations|Linear Transformations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
