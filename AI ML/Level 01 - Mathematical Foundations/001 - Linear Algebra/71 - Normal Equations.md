---
title: "Normal Equations"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Normal Equations

## 1. What is it?

The **normal equations** for the least-squares problem $\min_{\mathbf{x}}\|A\mathbf{x}-\mathbf{b}\|^2$ are $A^\top A\,\mathbf{x}=A^\top\mathbf{b}$. They are obtained by setting the gradient $2A^\top(A\mathbf{x}-\mathbf{b})$ to zero, or equivalently by requiring the residual to be orthogonal to the columns of $A$ ("normal" means perpendicular). If $A$ has full column rank, $A^\top A$ is symmetric positive definite and $\hat{\mathbf{x}}=(A^\top A)^{-1}A^\top\mathbf{b}$.

Intuition: the residual must be perpendicular to everything the model can express.

## 2. Why does it exist?

They give the closed-form solution of linear and polynomial regression, connect to covariance (when features are centered, $A^\top A/N$ is the sample covariance), enable Bayesian linear regression and Gaussian processes (add prior precision), and appear in Gauss-Newton updates. They are fast and simple but numerically delicate.

## 3. When should I use it?

- Closed-form linear regression for small/moderate feature counts.
- Ridge regression: $(A^\top A+\lambda I)\mathbf{x}=A^\top\mathbf{b}$.
- Online/recursive least squares by updating $A^\top A$ and $A^\top\mathbf{b}$.
- Gauss-Newton: solve $J^\top J\,\delta=-J^\top\mathbf{r}$.

## 4. How does it work?

**Derivation**: $f(\mathbf{x})=\|A\mathbf{x}-\mathbf{b}\|^2=\mathbf{x}^\top A^\top A\mathbf{x}-2\mathbf{b}^\top A\mathbf{x}+\mathbf{b}^\top\mathbf{b}$. $\nabla f=2A^\top A\mathbf{x}-2A^\top\mathbf{b}=0$. The Hessian $2A^\top A\succeq0$, so any stationary point is a global minimum.

**Cost**: forming $A^\top A$: $O(mn^2)$; Cholesky solve: $O(n^3)$. For $m\gg n$ this is faster than QR/SVD by a constant factor.

**Conditioning problem**: $\kappa(A^\top A)=\kappa(A)^2$; with $\kappa(A)=10^8$ the normal equations are hopeless in double precision.

## 5. Syntax, rules and mathematics

- $A^\top A$ is symmetric PSD; PD iff $A$ has full column rank.
- Solution via Cholesky: $A^\top A=LL^\top$.
- Sufficient statistics: only $A^\top A$ and $A^\top\mathbf{b}$ are needed (streaming data).
- Covariance of the estimator: $\sigma^2(A^\top A)^{-1}$.
- Ridge/Tikhonov: add $\lambda I$ to improve conditioning.
- Weighted: $A^\top WA\mathbf{x}=A^\top W\mathbf{b}$.
- Sherman-Morrison/Woodbury for recursive updates.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Use `scipy.linalg.solve(A.T @ A, A.T @ b, assume_a='pos')` or Cholesky. Always center/scale features first. `sklearn.linear_model.LinearRegression` uses `lstsq` (SVD), not the normal equations.

## 7. My practical examples

```python
import numpy as np
from scipy.linalg import cho_factor, cho_solve

rng = np.random.default_rng(0)
X = np.column_stack([np.ones(200), rng.normal(size=(200, 3))])
beta_true = np.array([1.0, 2.0, -1.0, 0.5]); y = X @ beta_true + 0.2 * rng.normal(size=200)

G, c = X.T @ X, X.T @ y
beta = cho_solve(cho_factor(G), c)
print("beta:", beta.round(3), "| lstsq agrees:", np.allclose(beta, np.linalg.lstsq(X, y, rcond=None)[0]))
print("gradient at solution ≈ 0:", np.linalg.norm(2 * (G @ beta - c)).round(10))

# conditioning gets squared
Xv = np.vander(np.linspace(0, 1, 30), 10, increasing=True); yv = Xv @ np.ones(10)
print(f"cond(X)={np.linalg.cond(Xv):.1e}, cond(X^T X)={np.linalg.cond(Xv.T @ Xv):.1e}")
b_ne = np.linalg.solve(Xv.T @ Xv, Xv.T @ yv); b_ls = np.linalg.lstsq(Xv, yv, rcond=None)[0]
print("error normal eq:", np.linalg.norm(b_ne - 1).round(6), "| lstsq:", np.linalg.norm(b_ls - 1).round(8))

# streaming: accumulate sufficient statistics batch by batch
G2, c2 = np.zeros((4, 4)), np.zeros(4)
for i in range(0, 200, 50):
    Xb, yb = X[i:i + 50], y[i:i + 50]; G2 += Xb.T @ Xb; c2 += Xb.T @ yb
print("streaming equals batch:", np.allclose(np.linalg.solve(G2, c2), beta))

# ridge regularization stabilizes collinear features
Xc = np.column_stack([X, X[:, 1] + 1e-8 * rng.normal(size=200)])
for lam in (0, 1e-3):
    try:
        bb = np.linalg.solve(Xc.T @ Xc + lam * np.eye(5), Xc.T @ y)
        print(f"lambda={lam}: max |coef| = {np.abs(bb).max():.2f}")
    except np.linalg.LinAlgError:
        print(f"lambda={lam}: singular")

# parameter covariance
resid = y - X @ beta; sigma2 = resid @ resid / (200 - 4)
se = np.sqrt(np.diag(sigma2 * np.linalg.inv(G)))
print("standard errors:", se.round(4))

# Gauss-Newton step for a nonlinear model y = a*exp(b*t)
t = np.linspace(0, 1, 20); yt = 2 * np.exp(1.5 * t); p = np.array([1.0, 1.0])
for _ in range(10):
    f = p[0] * np.exp(p[1] * t); J = np.column_stack([np.exp(p[1] * t), p[0] * t * np.exp(p[1] * t)])
    p = p + np.linalg.solve(J.T @ J, J.T @ (yt - f))
print("Gauss-Newton parameters:", p.round(4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using normal equations when features are highly correlated or badly scaled.
- Forgetting the intercept column.
- Using `inv(A.T @ A)` instead of a factorization/solve.
- Applying them to rank-deficient $A$ (singular system).
- Fitting and evaluating on the same data (overfitting) with many features.

## 9. Edge cases

- $m<n$ makes $A^\top A$ singular; use ridge or the pseudoinverse.
- Duplicate or constant columns create singularity.
- Large $m$: use streaming accumulation.
- Extremely tall problems: QR/TSQR or iterative solvers are safer.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/70 - Least Squares Solution|Least Squares Solution]] — the least-squares problem they solve
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]] — orthogonal projection geometry
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/66 - Cholesky Decomposition|Cholesky Decomposition]] — solved by Cholesky
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — $A^\top A$ is positive (semi)definite
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — conditioning squared by forming $A^\top A$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — QR avoids forming $A^\top A$
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/69 - Pseudoinverse|Pseudoinverse]] — pseudoinverse for rank-deficient cases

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/70 - Least Squares Solution|Least Squares Solution]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
