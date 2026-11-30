---
title: "Convex Functions and Derivatives"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Convex Functions and Derivatives

## 1. What is it?

A function $f:\mathbb{R}^n\to\mathbb{R}$ is **convex** if for all $\mathbf{x},\mathbf{y}$ and $\theta\in[0,1]$: $f(\theta\mathbf{x}+(1-\theta)\mathbf{y})\le\theta f(\mathbf{x})+(1-\theta)f(\mathbf{y})$: every chord lies above the graph. Derivative characterizations make convexity testable:

- **First order**: differentiable $f$ is convex iff $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$ (the tangent plane is a global underestimator).
- **Second order**: twice-differentiable $f$ is convex iff $\nabla^2f(\mathbf{x})\succeq0$ for all $\mathbf{x}$. Strictly if $\succ0$; **$\mu$-strongly convex** iff $\nabla^2f\succeq\mu I$.

Key consequence: **every local minimum of a convex function is global**, and $\nabla f(\mathbf{x}^*)=0$ is necessary and sufficient for optimality.

## 2. Why does it exist?

Convexity is the main condition that makes optimization tractable and gives convergence guarantees. Linear/logistic regression, SVMs, lasso/ridge, many probabilistic fitting problems and the KL divergence are convex in the right parameters. Even for non-convex deep learning, convex analysis supplies the vocabulary (subgradients, proximal operators, duality) and local convex behavior near minima explains much of optimizer behavior.

## 3. When should I use it?

- Proving that a loss has no spurious local minima.
- Deriving convergence rates of (stochastic) gradient methods.
- Using subgradients/proximal methods for nonsmooth convex terms ($\ell_1$, hinge).
- Constructing convex combinations/compositions: sums, maxima, affine compositions preserve convexity.

## 4. How does it work?

**Examples**: $x^2$, $e^x$, $-\log x$, $|x|$, $\|\mathbf{x}\|_p$ ($p\ge1$), $\max_ix_i$, log-sum-exp, $\mathbf{x}^\top A\mathbf{x}$ with $A\succeq0$, negative entropy $\sum x_i\log x_i$, quadratic-over-linear $x^2/y$. **Non-examples**: $\sin x$, $x^3$ on $\mathbb{R}$, products $xy$.

**Convexity-preserving operations**: nonnegative combinations $\sum\alpha_if_i$; affine composition $f(A\mathbf{x}+\mathbf{b})$; pointwise maximum/supremum; partial minimization of jointly convex functions; composition $h(g(\mathbf{x}))$ with $h$ convex nondecreasing and $g$ convex.

**Logistic regression**: Hessian $X^\top\operatorname{diag}(p(1-p))X\succeq0$ so the loss is convex; with $\ell_2$ regularization it is strongly convex.

**Subgradients**: $\mathbf{g}\in\partial f(\mathbf{x})$ iff $f(\mathbf{y})\ge f(\mathbf{x})+\mathbf{g}^\top(\mathbf{y}-\mathbf{x})$ for all $\mathbf{y}$; for $|x|$ at 0: $\partial|x|=[-1,1]$. Optimality: $0\in\partial f(\mathbf{x}^*)$.

**Proximal operator** for the $\ell_1$ norm (soft-thresholding): $\operatorname{prox}_{\lambda|\cdot|}(v)=\operatorname{sign}(v)\max(|v|-\lambda,0)$.

## 5. Syntax, rules and mathematics

- Jensen: $f(\mathbb{E}X)\le\mathbb{E}f(X)$.
- First-order condition and second-order condition above.
- Strong convexity: $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f^\top(\mathbf{y}-\mathbf{x})+\tfrac\mu2\|\mathbf{y}-\mathbf{x}\|^2$; PL inequality $\|\nabla f\|^2\ge2\mu(f-f^*)$.
- Gradient monotone: $(\nabla f(\mathbf{x})-\nabla f(\mathbf{y}))^\top(\mathbf{x}-\mathbf{y})\ge0$.
- GD rates: convex & $L$-smooth: $O(1/T)$; $\mu$-strongly convex: $O((1-\mu/L)^T)$; subgradient method on Lipschitz convex: $O(1/\sqrt T)$.
- Convex conjugate $f^*(\mathbf{y})=\sup_{\mathbf{x}}\mathbf{y}^\top\mathbf{x}-f(\mathbf{x})$ (Fenchel duality).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Test convexity numerically via Hessian eigenvalues at many points or random chord tests; formally with disciplined convex programming (`cvxpy.is_convex()`).

## 7. My practical examples

```python
import numpy as np
import sympy as sp

x, y = sp.symbols('x y', real=True)
for name, f in (("x^2", x**2), ("exp(x)", sp.exp(x)), ("-log(x)", -sp.log(x)), ("sin(x)", sp.sin(x)), ("x^3", x**3)):
    print(f"{name:>8}: f'' = {sp.simplify(sp.diff(f, x, 2))}")
H = sp.hessian(x**2 / y, (x, y)); print("x^2/y Hessian eigenvalue signs (y>0):", [sp.simplify(e) for e in sp.Matrix(H).eigenvals()])

# random chord test for convexity
rng = np.random.default_rng(0)
def chord_violations(f, dim, trials=20000):
    bad = 0
    for _ in range(trials):
        a, b = rng.normal(size=dim) * 2, rng.normal(size=dim) * 2; t = rng.uniform()
        if f(t * a + (1 - t) * b) > t * f(a) + (1 - t) * f(b) + 1e-9: bad += 1
    return bad
lse = lambda v: np.log(np.exp(v).sum())
print("violations: logsumexp", chord_violations(lse, 3), "| ||x||_2", chord_violations(np.linalg.norm, 3), "| sin(x1)", chord_violations(lambda v: np.sin(v[0]), 1), "| x1*x2", chord_violations(lambda v: v[0] * v[1], 2))

# first-order condition: tangent plane underestimates a convex function
N, d = 200, 4; Xd = rng.normal(size=(N, d)); yd = (Xd @ rng.normal(size=d) + rng.normal(size=N) > 0).astype(float); sig = lambda z: 1 / (1 + np.exp(-z))
loss = lambda w: -np.mean(yd * np.log(sig(Xd @ w)) + (1 - yd) * np.log(1 - sig(Xd @ w))); grad = lambda w: Xd.T @ (sig(Xd @ w) - yd) / N
ok = all(loss(b) >= loss(a) + grad(a) @ (b - a) - 1e-12 for a, b in (rng.normal(size=(2, d)) for _ in range(2000)))
print("logistic loss: tangent-plane inequality holds:", ok)
Hl = lambda w: Xd.T @ (Xd * (sig(Xd @ w) * (1 - sig(Xd @ w)))[:, None]) / N
print("min Hessian eigenvalue over random points:", np.round(min(np.linalg.eigvalsh(Hl(rng.normal(size=d) * 2)).min() for _ in range(200)), 6))

# gradient descent: strongly convex -> linear rate; plain convex -> sublinear
A = np.diag([1.0, 5.0]); w = np.array([1.0, 1.0]); L_, mu = 5.0, 1.0
errs = []
for t in range(60): w = w - (1 / L_) * A @ w; errs.append(0.5 * w @ A @ w)
print("observed contraction per step:", np.round(errs[-1] / errs[-2], 4), "| theory (1 - mu/L)^2 =", np.round((1 - mu / L_) ** 2, 4))

# subgradient method on a nonsmooth convex function f = |x - 1| + |x + 1| (minimized anywhere in [-1, 1])
f_ns = lambda v: abs(v - 1) + abs(v + 1); v = 4.0
for t in range(1, 200): v -= (1 / np.sqrt(t)) * (np.sign(v - 1) + np.sign(v + 1))
print("subgradient method ends near the flat minimum region:", np.round(v, 3), "f =", np.round(f_ns(v), 3))

# proximal operator of the l1 norm (soft thresholding) solves lasso-type problems
soft = lambda v, lam: np.sign(v) * np.maximum(np.abs(v) - lam, 0)
Xl = rng.normal(size=(100, 8)); wl = np.array([3, 0, 0, -2, 0, 0, 1.5, 0.]); yl = Xl @ wl + 0.1 * rng.normal(size=100)
wh = np.zeros(8); L_l = np.linalg.eigvalsh(Xl.T @ Xl / 100).max()
for _ in range(2000): wh = soft(wh - (1 / L_l) * Xl.T @ (Xl @ wh - yl) / 100, 0.1 / L_l)
print("ISTA lasso solution:", np.round(wh, 2))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Assuming deep-network losses are convex.
- Testing convexity at a single point (the Hessian must be PSD everywhere in the domain).
- Using the first-order condition with non-differentiable $f$ without subgradients.
- Forgetting that composition rules require monotonicity conditions.
- Confusing convex with strictly/strongly convex (uniqueness requires strictness).

## 9. Edge cases

- Convex functions need not be differentiable (|x|, hinge).
- Minimizers may not be unique (flat regions) unless strictly convex.
- Convex on a domain only (e.g. $-\log x$ for $x>0$).
- Local convexity near minima in non-convex problems (positive-definite Hessian) gives local rates only.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — Hessian characterizes convexity
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/12 - Multivariate Taylor Expansion|Multivariate Taylor Expansion]] — Taylor expansion underlies the first-order condition
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/39 - Lagrange Multipliers|Lagrange Multipliers]] — duality and KKT conditions for convex problems
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/44 - Smoothness and Lipschitz Continuity|Smoothness and Lipschitz Continuity]] — smoothness combined with convexity
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — stochastic gradient rates
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradient optimality condition
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/27 - Positive Definite Matrix|Positive Definite Matrix]] — positive (semi)definite Hessians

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/44 - Smoothness and Lipschitz Continuity|Smoothness and Lipschitz Continuity]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/46 - Special Functions|Special Functions]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
