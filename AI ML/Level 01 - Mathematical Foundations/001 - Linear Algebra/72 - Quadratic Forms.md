---
title: "Quadratic Forms"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Quadratic Forms

## 1. What is it?

A **quadratic form** is a function $q(\mathbf{x})=\mathbf{x}^\top A\mathbf{x}=\sum_{i,j}a_{ij}x_ix_j$ for a square matrix $A$; only the symmetric part $\tfrac12(A+A^\top)$ matters, so $A$ is taken symmetric. It is a homogeneous polynomial of degree 2. A form is **positive definite** if $q(\mathbf{x})>0$ for $\mathbf{x}\ne0$, positive semidefinite if $\ge0$, negative (semi)definite, or indefinite if it takes both signs.

Intuition: the surface $z=q(\mathbf{x})$ is a bowl (PD), a trough (PSD), a dome (ND) or a saddle (indefinite). Level sets $q(\mathbf{x})=c$ are ellipsoids or hyperboloids.

## 2. Why does it exist?

Quadratic forms are the simplest nonlinear objects and the local model of every smooth function (second-order Taylor: $f(\mathbf{x}+\mathbf{h})\approx f+\nabla f^\top\mathbf{h}+\tfrac12\mathbf{h}^\top H\mathbf{h}$). They appear in least-squares losses, Mahalanobis distance, Gaussian log densities, energy functions, regularizers, curvature analysis, SVMs/QPs and the variance of linear combinations ($\operatorname{Var}(\mathbf{w}^\top\mathbf{x})=\mathbf{w}^\top\Sigma\mathbf{w}$).

## 3. When should I use it?

- Classifying critical points via the Hessian.
- Portfolio/risk variance $\mathbf{w}^\top\Sigma\mathbf{w}$.
- Quadratic programming and SVM duals.
- Gaussian exponents, Mahalanobis distance, kernel norms.

## 4. How does it work?

**Diagonalizing**: with $A=Q\Lambda Q^\top$ and $\mathbf{y}=Q^\top\mathbf{x}$, $q=\sum\lambda_iy_i^2$, the form without cross terms in the eigenbasis (principal axes). Signs of $\lambda_i$ classify the form. Level set $q=1$ is an ellipse with semi-axes $1/\sqrt{\lambda_i}$.

**Example**: $q(x,y)=2x^2+2xy+3y^2$, $A=\begin{pmatrix}2&1\\1&3\end{pmatrix}$, eigenvalues $\tfrac{5\pm\sqrt5}2>0$: positive definite.

**Completing the square**: $\tfrac12\mathbf{x}^\top A\mathbf{x}-\mathbf{b}^\top\mathbf{x}=\tfrac12(\mathbf{x}-A^{-1}\mathbf{b})^\top A(\mathbf{x}-A^{-1}\mathbf{b})-\tfrac12\mathbf{b}^\top A^{-1}\mathbf{b}$, minimum at $\mathbf{x}=A^{-1}\mathbf{b}$ for $A\succ0$.

## 5. Syntax, rules and mathematics

- $\mathbf{x}^\top A\mathbf{x}=\mathbf{x}^\top\tfrac{A+A^\top}2\mathbf{x}$.
- $\lambda_{\min}\|\mathbf{x}\|^2\le\mathbf{x}^\top A\mathbf{x}\le\lambda_{\max}\|\mathbf{x}\|^2$ (symmetric $A$).
- Gradient: $\nabla q=(A+A^\top)\mathbf{x}=2A\mathbf{x}$ (symmetric); Hessian $2A$.
- Sylvester's criterion: PD iff all leading principal minors $>0$.
- Trace trick: $\mathbf{x}^\top A\mathbf{x}=\operatorname{tr}(A\mathbf{x}\mathbf{x}^\top)$; $\mathbb{E}[\mathbf{x}^\top A\mathbf{x}]=\operatorname{tr}(A\Sigma)+\boldsymbol\mu^\top A\boldsymbol\mu$.
- Gradient descent on $\tfrac12\mathbf{x}^\top A\mathbf{x}$ converges iff $0<\eta<2/\lambda_{\max}$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.einsum('ij,jk,ik->i', X, A, X)` evaluates $\mathbf{x}_i^\top A\mathbf{x}_i$ for a batch of row vectors. Use `eigh` to classify definiteness.

## 7. My practical examples

```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 3.0]])
x = np.array([1.0, -2.0])
print("q(x):", x @ A @ x, "| expanded:", 2 * 1 + 2 * 1 * (-2) + 3 * 4)

# only the symmetric part matters
B = np.array([[2.0, 3.0], [-1.0, 3.0]])
print("same as symmetric part:", np.isclose(x @ B @ x, x @ ((B + B.T) / 2) @ x))

# classify by eigenvalues
def classify(M):
    w = np.linalg.eigvalsh((M + M.T) / 2)
    if np.all(w > 1e-12): return "positive definite"
    if np.all(w >= -1e-12): return "positive semidefinite"
    if np.all(w < -1e-12): return "negative definite"
    if np.all(w <= 1e-12): return "negative semidefinite"
    return "indefinite"
for M in (A, np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([[1.0, 2.0], [2.0, 1.0]]), -A):
    print(classify(M))

# principal axes: no cross terms after rotating
w, Q = np.linalg.eigh(A)
y = Q.T @ x
print("q in eigenbasis:", (w * y ** 2).sum(), "| original:", x @ A @ x)

# minimizer of 0.5 x^T A x - b^T x
b = np.array([1.0, 1.0])
xstar = np.linalg.solve(A, b)
f = lambda z: 0.5 * z @ A @ z - b @ z
rng = np.random.default_rng(0)
print("x* beats random points:", all(f(xstar) <= f(xstar + 0.1 * rng.normal(size=2)) for _ in range(1000)))

# gradient descent step-size condition
for eta in (0.5 * 2 / w.max(), 1.1 * 2 / w.max()):
    z = np.array([1.0, 1.0])
    for _ in range(100): z = z - eta * A @ z
    print(f"eta={eta:.3f}: |x| after 100 steps = {np.linalg.norm(z):.3e}")

# variance of a portfolio: w^T Sigma w
Sigma = np.cov(rng.normal(size=(500, 3)).T); wts = np.array([0.5, 0.3, 0.2])
R_ = rng.normal(size=(500, 3)); Sg = np.cov(R_.T)
print("portfolio variance w^T Sigma w:", (wts @ Sg @ wts).round(5), "| sample variance of w^T r:", np.var(R_ @ wts, ddof=1).round(5))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Assuming a non-symmetric $A$ gives a different form from its symmetric part.
- Using $\mathbf{x}^\top A\mathbf{x}>0$ at a few points to claim positive definiteness.
- Forgetting the factor 2 in the gradient (or 1/2 convention).
- Classifying with exact thresholds in floating point.
- Confusing quadratic form value with a norm (it can be negative).

## 9. Edge cases

- PSD forms vanish along the null space of $A$.
- Indefinite forms have saddles: no minimum.
- In 1-D: $q=ax^2$, sign of $a$ decides everything.
- Degenerate Hessians (zero eigenvalues) need higher-order analysis.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — positive definite forms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/28 - Positive Semidefinite Matrix|Positive Semidefinite Matrix]] — positive semidefinite forms
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/73 - Rayleigh Quotient|Rayleigh Quotient]] — Rayleigh quotient is the normalized quadratic form
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/61 - Spectral Theorem|Spectral Theorem]] — diagonalized via the spectral theorem
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/50 - Mahalanobis Distance|Mahalanobis Distance]] — Mahalanobis distance is a quadratic form
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/31 - Trace|Trace]] — trace trick for expectations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/18 - Symmetric Matrix|Symmetric Matrix]] — the symmetric part defines the form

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/71 - Normal Equations|Normal Equations]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/73 - Rayleigh Quotient|Rayleigh Quotient]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
