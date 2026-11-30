---
title: "Hessian Matrix"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Hessian Matrix

## 1. What is it?

The **Hessian matrix** of a twice-differentiable scalar function $f:\mathbb{R}^n\to\mathbb{R}$ is the $n\times n$ matrix of second partial derivatives: $H_{ij}=\dfrac{\partial^2f}{\partial x_i\partial x_j}$. It is the Jacobian of the gradient, $H=J_{\nabla f}$, and describes the **local curvature** of the function. It is symmetric when second partials are continuous (Schwarz).

Intuition: the gradient tells you the tilt of the surface; the Hessian tells you how the tilt changes: whether you are in a bowl, on a dome, or on a saddle, and how sharply.

## 2. Why does it exist?

The Hessian classifies critical points, determines convexity ($H\succeq0$ everywhere), sets the optimal learning rate and convergence speed of gradient descent (eigenvalues of $H$), and powers second-order methods (Newton, quasi-Newton, trust-region, natural gradient, K-FAC). Its spectrum characterizes loss-landscape sharpness and generalization, and its inverse is the covariance in the Laplace approximation of posteriors.

## 3. When should I use it?

- Newton's method: $\mathbf{x}\leftarrow\mathbf{x}-H^{-1}\nabla f$.
- Classifying stationary points: PD (min), ND (max), indefinite (saddle).
- Conditioning analysis of optimization problems ($\kappa(H)$).
- Laplace approximation, Fisher/Gauss-Newton curvature, influence functions.

## 4. How does it work?

**Second-order Taylor model**: $f(\mathbf{x}+\mathbf{h})\approx f+\nabla f^\top\mathbf{h}+\tfrac12\mathbf{h}^\top H\mathbf{h}$. Minimizing it gives the Newton step $\mathbf{h}=-H^{-1}\nabla f$.

**Second-derivative test**: at $\nabla f=0$: $H\succ0\Rightarrow$ local min; $H\prec0\Rightarrow$ local max; indefinite $\Rightarrow$ saddle; singular $\Rightarrow$ inconclusive.

**Example**: $f=x^2+3xy+y^2$: $H=\begin{pmatrix}2&3\\3&2\end{pmatrix}$, eigenvalues $5,-1$: a saddle at the origin.

**Logistic regression Hessian**: $H=X^\top\operatorname{diag}(p_i(1-p_i))X$ (PSD, so the loss is convex). **Least squares**: $H=X^\top X$ (constant).

**Gauss-Newton**: for $L=\tfrac12\|\mathbf{r}(\mathbf{w})\|^2$, $H\approx J^\top J$ (drops the second-order residual term).

## 5. Syntax, rules and mathematics

- $H=\nabla^2f$; symmetric under Schwarz; eigenvalues real.
- $\mathbf{u}^\top H\mathbf{u}$ is the curvature along unit $\mathbf{u}$; $\lambda_{\min}\le\cdot\le\lambda_{\max}$.
- $f$ convex $\iff H(\mathbf{x})\succeq0\ \forall\mathbf{x}$; strongly convex with parameter $\mu$ iff $H\succeq\mu I$; $L$-smooth iff $H\preceq LI$.
- Condition number $\kappa=\lambda_{\max}/\lambda_{\min}$ controls GD speed: rate $(\kappa-1)/(\kappa+1)$.
- Newton converges quadratically near a minimum with $H\succ0$.
- Cost: storing $O(n^2)$, inverting $O(n^3)$; use Hessian-vector products $H\mathbf{v}$ in $O(n)$ with autodiff.
- Hessian trace via Hutchinson: $\operatorname{tr}H=\mathbb{E}[\mathbf{z}^\top H\mathbf{z}]$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.optimize.minimize(method='Newton-CG', hessp=...)`, `jax.hessian`, `torch.autograd.functional.hessian`, `numdifftools.Hessian`. For networks use Hessian-vector products with power iteration/Lanczos to get top eigenvalues.

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.optimize import minimize

x, y = sp.symbols('x y')
f = x**2 + 3 * x * y + y**2
Hs = sp.hessian(f, (x, y)); print("Hessian:", Hs, "| eigenvalues:", Hs.eigenvals())

def classify(H, tol=1e-9):
    w = np.linalg.eigvalsh(H)
    if np.all(w > tol): return "local minimum"
    if np.all(w < -tol): return "local maximum"
    if w.min() < -tol and w.max() > tol: return "saddle"
    return "inconclusive"
print(classify(np.array([[2.0, 3.0], [3.0, 2.0]])), "|", classify(np.diag([2.0, 1.0])), "|", classify(np.diag([2.0, 0.0])))

# numerical Hessian vs analytic (logistic regression)
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3)); yv = (X @ [1.0, -1.0, 0.5] + rng.normal(size=200) > 0).astype(float)
sig = lambda z: 1 / (1 + np.exp(-z))
loss = lambda w: -np.mean(yv * np.log(sig(X @ w)) + (1 - yv) * np.log(1 - sig(X @ w)))
grad = lambda w: X.T @ (sig(X @ w) - yv) / len(yv)
hess = lambda w: X.T @ (X * (sig(X @ w) * (1 - sig(X @ w)))[:, None]) / len(yv)
w0 = rng.normal(size=3); h = 1e-5
Hn = np.column_stack([(grad(w0 + h * e) - grad(w0 - h * e)) / (2 * h) for e in np.eye(3)])
print("numeric vs analytic Hessian:", np.allclose(Hn, hess(w0), atol=1e-7), "| symmetric:", np.allclose(Hn, Hn.T, atol=1e-7), "| PSD (convex):", np.linalg.eigvalsh(hess(w0)).min() >= -1e-10)

# Newton's method converges quadratically
w = np.zeros(3)
for k in range(6):
    w = w - np.linalg.solve(hess(w) + 1e-12 * np.eye(3), grad(w)); print(f"Newton iter {k}: ||grad|| = {np.linalg.norm(grad(w)):.2e}")

# GD speed is set by the condition number of the Hessian
Q = np.diag([1.0, 100.0]); fq = lambda v: 0.5 * v @ Q @ v
v = np.array([1.0, 1.0]); eta = 2 / (1 + 100)
for _ in range(100): v = v - eta * Q @ v
print("GD on kappa=100 after 100 steps:", fq(v), "| Newton: one step ->", fq(np.array([1.0, 1.0]) - np.linalg.solve(Q, Q @ np.array([1.0, 1.0]))))

# Hutchinson trace estimate from Hessian-vector products
Hfull = hess(w0); Z = rng.choice([-1.0, 1.0], size=(3, 5000))
print("tr H:", np.trace(Hfull).round(5), "| Hutchinson:", np.mean(np.einsum('ij,ij->j', Z, Hfull @ Z)).round(5))

# trust-region/Newton-CG via scipy using the Hessian
res = minimize(loss, np.zeros(3), jac=grad, hess=hess, method='trust-ncg'); print("trust-ncg solution:", res.x.round(4), "| iterations:", res.nit)
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Assuming $H\succ0$ everywhere (only locally at minima; networks have indefinite Hessians).
- Forming and inverting a full Hessian for large models.
- Using Newton's method far from a minimum without damping/trust regions.
- Forgetting that the Gauss-Newton matrix omits second-order residual terms.
- Concluding a critical point with singular $H$ is a minimum.

## 9. Edge cases

- Non-smooth losses (ReLU nets): Hessian is zero a.e. or undefined at kinks; curvature then comes from the loss, not the piecewise-linear net.
- Flat directions ($\lambda=0$) cause non-unique minima.
- Negative eigenvalues indicate escape directions from saddles.
- In high dimension, most critical points of generic random losses are saddles, not minima.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradient is the first-order object
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Hessian is the Jacobian of the gradient
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/12 - Multivariate Taylor Expansion|Multivariate Taylor Expansion]] — multivariate Taylor expansion uses the Hessian
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/45 - Convex Functions and Derivatives|Convex Functions and Derivatives]] — convexity via positive semidefinite Hessian
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/37 - Higher-Order Derivatives|Higher-Order Derivatives]] — higher-order derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/28 - Jacobian-Vector Products|Jacobian-Vector Products]] — Hessian-vector products via autodiff
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/72 - Quadratic Forms|Quadratic Forms]] — quadratic forms define curvature
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — positive definite Hessians characterize minima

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
