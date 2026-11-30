---
title: "Derivative of Matrix Inverse"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Derivative of Matrix Inverse

## 1. What is it?

The **derivative of the matrix inverse** follows from differentiating $XX^{-1}=I$: $d(X^{-1})=-X^{-1}\,dX\,X^{-1}$. For a parametrized matrix $X(\theta)$: $\dfrac{\partial X^{-1}}{\partial\theta}=-X^{-1}\dfrac{\partial X}{\partial\theta}X^{-1}$. For scalar functions of $X^{-1}$ this gives, for example, $\nabla_X\operatorname{tr}(AX^{-1})=-X^{-\top}A^\top X^{-\top}$ and $\nabla_X\mathbf{a}^\top X^{-1}\mathbf{b}=-X^{-\top}\mathbf{a}\mathbf{b}^\top X^{-\top}$.

Intuition: the inverse is the reciprocal for matrices; just as $(1/x)'=-1/x^2$, the derivative of $X^{-1}$ is $-X^{-1}(\cdot)X^{-1}$, with the order of non-commuting factors preserved.

## 2. Why does it exist?

Inverses of parameterized matrices appear in Gaussian processes ($K^{-1}$ and kernel hyperparameters), Kalman filters, linear-Gaussian models, precision/covariance reparameterizations, Newton steps ($H^{-1}\mathbf{g}$), implicit layers and differentiable optimization (the derivative of $\arg\min$ involves $H^{-1}$), and influence functions.

## 3. When should I use it?

- GP kernel hyperparameter gradients.
- Implicit differentiation through linear solves $A(\theta)\mathbf{x}=\mathbf{b}$.
- Sensitivity of least-squares estimators: $\hat{\mathbf{w}}=(X^\top X)^{-1}X^\top\mathbf{y}$.
- Differentiable control/optimization layers (OptNet, cvxpylayers).

## 4. How does it work?

**Derivation**: $0=d(XX^{-1})=dX\,X^{-1}+X\,d(X^{-1})\Rightarrow d(X^{-1})=-X^{-1}dXX^{-1}$.

**Solve rather than invert**: for $\mathbf{x}=A^{-1}\mathbf{b}$, differentiating $A\mathbf{x}=\mathbf{b}$ gives $dA\,\mathbf{x}+A\,d\mathbf{x}=d\mathbf{b}\Rightarrow d\mathbf{x}=A^{-1}(d\mathbf{b}-dA\,\mathbf{x})$. **Reverse mode**: given $\bar{\mathbf{x}}=\partial L/\partial\mathbf{x}$, solve $A^\top\boldsymbol\lambda=\bar{\mathbf{x}}$; then $\bar{\mathbf{b}}=\boldsymbol\lambda$, $\bar A=-\boldsymbol\lambda\mathbf{x}^\top$ (one extra solve with the transpose).

**Ridge sensitivity**: $\hat{\mathbf{w}}=(X^\top X+\lambda I)^{-1}X^\top\mathbf{y}$, $\partial\hat{\mathbf{w}}/\partial\lambda=-(X^\top X+\lambda I)^{-1}\hat{\mathbf{w}}$.

**Sherman-Morrison** as a derivative of a rank-one perturbation: $\frac d{dt}(A+t\mathbf{u}\mathbf{v}^\top)^{-1}=-A^{-1}\mathbf{u}\mathbf{v}^\top A^{-1}$ at $t=0$.

**Condition number effect**: $\|d(X^{-1})\|\le\|X^{-1}\|^2\|dX\|$; ill-conditioned inverses have huge derivatives.

## 5. Syntax, rules and mathematics

- $d(X^{-1})=-X^{-1}(dX)X^{-1}$; $d(X^{-\top})=-X^{-\top}(dX)^\top X^{-\top}$.
- $\nabla\operatorname{tr}(AX^{-1})=-X^{-\top}A^\top X^{-\top}$.
- $\nabla\mathbf{a}^\top X^{-1}\mathbf{b}=-X^{-\top}\mathbf{a}\mathbf{b}^\top X^{-\top}$.
- $\nabla\log\det X=X^{-\top}$; $\nabla\|X^{-1}\|_F^2=-2X^{-\top}X^{-1}X^{-\top}$.
- Linear solve adjoint: $\bar A=-A^{-\top}\bar{\mathbf{x}}\mathbf{x}^\top$.
- Scalar case consistency: $(1/x)'=-1/x^2$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Implementation notes: `np.linalg.solve(A, B)`/`A.T` solves, Cholesky for SPD; reuse the factorization for forward and adjoint solves; never form `inv(A)`.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import lu_factor, lu_solve

rng = np.random.default_rng(0)
def num_grad(f, X, h=1e-6):
    G = np.zeros_like(X)
    for idx in np.ndindex(*X.shape):
        E = np.zeros_like(X); E[idx] = h; G[idx] = (f(X + E) - f(X - E)) / (2 * h)
    return G

X = rng.normal(size=(4, 4)) + 3 * np.eye(4); dX = rng.normal(size=(4, 4)); Xi = np.linalg.inv(X); h = 1e-6
print("d(X^-1) = -X^-1 dX X^-1:", np.allclose((np.linalg.inv(X + h * dX) - np.linalg.inv(X - h * dX)) / (2 * h), -Xi @ dX @ Xi, atol=1e-6))

a, b, A = rng.normal(size=4), rng.normal(size=4), rng.normal(size=(4, 4))
print("grad a^T X^-1 b error:", np.abs(num_grad(lambda M: a @ np.linalg.solve(M, b), X) + Xi.T @ np.outer(a, b) @ Xi.T).max())
print("grad tr(A X^-1) error:", np.abs(num_grad(lambda M: np.trace(A @ np.linalg.inv(M)), X) + Xi.T @ A.T @ Xi.T).max())

# reverse mode of a linear solve: x = A^-1 b, loss L(x)
bvec = rng.normal(size=4); c = rng.normal(size=4)
Lfun = lambda M, bb: 0.5 * np.sum(np.linalg.solve(M, bb) ** 2) + c @ np.linalg.solve(M, bb)
x = np.linalg.solve(X, bvec); xbar = x + c                     # dL/dx
lam = np.linalg.solve(X.T, xbar)                                # one extra solve with A^T
gb, gA = lam, -np.outer(lam, x)
print("adjoint solve gradients:", np.abs(gb - num_grad(lambda bb: Lfun(X, bb), bvec)).max() < 1e-6, np.abs(gA - num_grad(lambda M: Lfun(M, bvec), X)).max() < 1e-6)

# ridge sensitivity to lambda
Xd = rng.normal(size=(50, 5)); y = rng.normal(size=50)
w = lambda lam: np.linalg.solve(Xd.T @ Xd + lam * np.eye(5), Xd.T @ y)
lam0 = 2.0; dw = -np.linalg.solve(Xd.T @ Xd + lam0 * np.eye(5), w(lam0))
print("dw/dlambda analytic vs numeric:", np.allclose(dw, (w(lam0 + 1e-6) - w(lam0 - 1e-6)) / 2e-6, atol=1e-6))

# Sherman-Morrison derivative
u, v = rng.normal(size=4), rng.normal(size=4)
d_inv = (np.linalg.inv(X + h * np.outer(u, v)) - np.linalg.inv(X - h * np.outer(u, v))) / (2 * h)
print("Sherman-Morrison derivative:", np.allclose(d_inv, -Xi @ np.outer(u, v) @ Xi, atol=1e-6))

# GP: derivative of K^-1 y wrt the length scale via a solve, not an inverse
x1 = np.linspace(0, 3, 15)[:, None]; yy = np.cos(x1[:, 0])
K = lambda ls: np.exp(-0.5 * (x1 - x1.T) ** 2 / ls ** 2) + 1e-2 * np.eye(15)
dK = lambda ls: np.exp(-0.5 * (x1 - x1.T) ** 2 / ls ** 2) * (x1 - x1.T) ** 2 / ls ** 3
alpha = np.linalg.solve(K(1.0), yy); dalpha = -np.linalg.solve(K(1.0), dK(1.0) @ alpha)
print("d(alpha)/d(ls) via a solve matches numeric:", np.allclose(dalpha, (np.linalg.solve(K(1 + 1e-6), yy) - np.linalg.solve(K(1 - 1e-6), yy)) / 2e-6, atol=1e-4))

# ill-conditioning: derivatives of the inverse blow up like ||X^-1||^2
for eps in (1.0, 1e-3, 1e-6):
    Xe = np.diag([1.0, eps]); print(f"smallest singular value {eps:g}: ||d X^-1|| for unit perturbation = {np.linalg.norm(np.linalg.inv(Xe) @ np.eye(2) @ np.linalg.inv(Xe), 2):.1e}")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Writing $d(X^{-1})=-X^{-2}dX$ (wrong for non-commuting matrices; order matters).
- Computing $X^{-1}$ explicitly instead of solving systems.
- Forgetting the transposes in the gradient.
- Ignoring conditioning: derivatives amplify errors.
- Reusing a stale factorization after $X$ changed.

## 9. Edge cases

- Singular $X$: derivative blows up; use pseudo-inverse sensitivity or regularization.
- Symmetric $X$: gradient should be symmetrized.
- Rank-one updates admit $O(n^2)$ updates (Sherman-Morrison) instead of $O(n^3)$ re-inversion.
- Pseudoinverse derivatives are more complex (Golub-Pereyra formulas).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/25 - Derivative of Trace and Determinant|Derivative of Trace and Determinant]] — derivative of the determinant and trace
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/24 - Derivatives of Matrix Expressions|Derivatives of Matrix Expressions]] — catalogue of matrix derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/38 - Implicit Differentiation|Implicit Differentiation]] — implicit differentiation uses these formulas
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — vector-Jacobian products give the adjoint solve
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/29 - Matrix Inverse|Matrix Inverse]] — the matrix inverse
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/36 - Systems of Linear Equations|Systems of Linear Equations]] — solving linear systems
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — condition number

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/25 - Derivative of Trace and Determinant|Derivative of Trace and Determinant]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
