---
title: "Least Squares Solution"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "001 - Linear Algebra"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Least Squares Solution

## 1. What is it?

**Linear least squares** finds $\hat{\mathbf{x}}=\arg\min_{\mathbf{x}}\|A\mathbf{x}-\mathbf{b}\|_2^2$ for $A\in\mathbb{R}^{m\times n}$, typically overdetermined ($m>n$) where $A\mathbf{x}=\mathbf{b}$ has no exact solution. The fitted vector $A\hat{\mathbf{x}}$ is the orthogonal projection of $\mathbf{b}$ onto the column space of $A$, and the residual $\mathbf{r}=\mathbf{b}-A\hat{\mathbf{x}}$ is orthogonal to $\mathcal{C}(A)$.

Intuition: when no combination of columns reaches $\mathbf{b}$, take the closest reachable point.

## 2. Why does it exist?

It is linear regression and the foundation of curve fitting, signal reconstruction, calibration, system identification, polynomial/feature regression and the inner loop of Gauss-Newton and IRLS methods. Regularized variants (ridge, lasso) build on it, and its geometry explains bias-variance, leverage and residual analysis.

## 3. When should I use it?

- Linear/polynomial regression and curve fitting.
- Solving overdetermined systems from noisy measurements.
- Gauss-Newton/Levenberg-Marquardt inner solves.
- Closed-form last layer fitting (random features, kernel ridge).

## 4. How does it work?

**Methods**: (1) normal equations $A^\top A\hat{\mathbf{x}}=A^\top\mathbf{b}$ (fast, squares conditioning); (2) QR: $R\hat{\mathbf{x}}=Q^\top\mathbf{b}$ (stable default); (3) SVD: $\hat{\mathbf{x}}=A^+\mathbf{b}$ (handles rank deficiency); (4) iterative: CG on normal equations (CGLS), LSQR (huge sparse).

**Example**: fit $y=\beta_0+\beta_1t$ to points $(0,1),(1,2),(2,2.9),(3,4.1)$. Design matrix $A=[\mathbf{1},\mathbf{t}]$; solving gives $\beta\approx(0.97,1.03)$.

**Statistical view**: with Gaussian noise, least squares is the maximum likelihood estimator; $\operatorname{Cov}(\hat{\boldsymbol\beta})=\sigma^2(A^\top A)^{-1}$. Weighted least squares: minimize $\sum w_i r_i^2$.

## 5. Syntax, rules and mathematics

- Minimizer: $\hat{\mathbf{x}}=A^+\mathbf{b}$; unique iff $A$ has full column rank.
- Residual orthogonality: $A^\top\mathbf{r}=\mathbf{0}$.
- Fitted values: $\hat{\mathbf{b}}=P\mathbf{b}$, $P=A(A^\top A)^{-1}A^\top$.
- $\|\mathbf{b}\|^2=\|\hat{\mathbf{b}}\|^2+\|\mathbf{r}\|^2$.
- Condition: error sensitivity $\propto\kappa(A)$ (and $\kappa(A)^2\cdot\|\mathbf{r}\|$ for large residuals).
- Ridge: $\min\|A\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2\Rightarrow(A^\top A+\lambda I)\mathbf{x}=A^\top\mathbf{b}$.

**NumPy/SciPy**: `np.linalg.lstsq`, `scipy.linalg.lstsq`, `scipy.sparse.linalg.lsqr`, `scipy.optimize.least_squares` (nonlinear).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`np.linalg.lstsq(a, b, rcond=None)` returns `(x, residuals, rank, singular_values)`. `rcond=None` uses machine-precision-based cutoff. `residuals` is empty if rank-deficient or $m\le n$.

## 7. My practical examples

```python
import numpy as np
from scipy.sparse.linalg import lsqr
from scipy.sparse import random as sprandom

t = np.array([0.0, 1.0, 2.0, 3.0]); y = np.array([1.0, 2.0, 2.9, 4.1])
A = np.column_stack([np.ones_like(t), t])
beta, res, rank, sv = np.linalg.lstsq(A, y, rcond=None)
print("beta:", beta.round(4), "| rank:", rank, "| SSE:", res.round(4))

r = y - A @ beta
print("residual ⟂ columns:", np.allclose(A.T @ r, 0))
print("Pythagoras:", np.isclose(y @ y, (A @ beta) @ (A @ beta) + r @ r))

# polynomial regression and the effect of conditioning
rng = np.random.default_rng(0)
x = np.linspace(-1, 1, 60); ytrue = np.sin(3 * x); yn = ytrue + 0.1 * rng.normal(size=60)
for deg in (3, 9):
    V = np.vander(x, deg + 1)
    coef = np.linalg.lstsq(V, yn, rcond=None)[0]
    print(f"degree {deg}: cond={np.linalg.cond(V):.1e}, rms error vs truth={np.sqrt(np.mean((V @ coef - ytrue) ** 2)):.4f}")

# three methods agree
X = rng.normal(size=(100, 5)); w = rng.normal(size=5); yy = X @ w + 0.1 * rng.normal(size=100)
x_ne = np.linalg.solve(X.T @ X, X.T @ yy)
Q, R = np.linalg.qr(X); x_qr = np.linalg.solve(R, Q.T @ yy)
x_svd = np.linalg.pinv(X) @ yy
print("normal eq / QR / SVD agree:", np.allclose(x_ne, x_qr), np.allclose(x_qr, x_svd))

# rank-deficient: min-norm solution
Xd = np.column_stack([X, X[:, 0] + X[:, 1]])
xmn = np.linalg.lstsq(Xd, yy, rcond=None)[0]
print("rank:", np.linalg.matrix_rank(Xd), "of", Xd.shape[1], "| min-norm coef norm:", np.linalg.norm(xmn).round(4))

# ridge and weighted least squares
lam = 1.0
x_ridge = np.linalg.solve(X.T @ X + lam * np.eye(5), X.T @ yy)
wts = rng.uniform(0.5, 2, size=100)
x_wls = np.linalg.lstsq(X * np.sqrt(wts)[:, None], yy * np.sqrt(wts), rcond=None)[0]
print("ridge norm < OLS norm:", np.linalg.norm(x_ridge) < np.linalg.norm(x_qr), "| WLS:", x_wls.round(3))

# iterative LSQR on a large sparse problem
S = sprandom(5000, 200, density=0.01, random_state=0, format='csr'); xt = rng.normal(size=200)
sol = lsqr(S, S @ xt, atol=1e-12, btol=1e-12)[0]
print("LSQR recovers x:", np.allclose(sol, xt, atol=1e-6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Solving normal equations for ill-conditioned problems.
- Interpreting $\mathbb{R}^2$ without considering residual structure.
- Not including an intercept column.
- Forgetting to scale features (affects conditioning and regularization).
- Using `inv` rather than `lstsq`/QR.

## 9. Edge cases

- $m<n$: infinitely many exact solutions; `lstsq` returns the min-norm one.
- Rank-deficient or collinear columns: coefficients not identifiable.
- Outliers dominate (squared loss): use robust loss (Huber).
- Heteroscedastic noise: weight observations.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/71 - Normal Equations|Normal Equations]] — the normal equations
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/69 - Pseudoinverse|Pseudoinverse]] — pseudoinverse solution
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/65 - QR Decomposition|QR Decomposition]] — QR-based solving
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/53 - Projections|Projections]] — orthogonal projection onto the column space
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/62 - Singular Value Decomposition|Singular Value Decomposition]] — SVD handles rank deficiency
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/79 - Condition Number|Condition Number]] — condition number governs accuracy
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/81 - Iterative Solvers|Iterative Solvers]] — iterative solvers for large problems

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/69 - Pseudoinverse|Pseudoinverse]]
- **Next concept:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/71 - Normal Equations|Normal Equations]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/001 - Linear Algebra/00 - README|001 - Linear Algebra]]
- **Parent level:** Level 01 - Mathematical Foundations
