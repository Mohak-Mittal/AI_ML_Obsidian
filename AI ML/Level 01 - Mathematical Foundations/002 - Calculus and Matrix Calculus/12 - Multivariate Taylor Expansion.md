---
title: "Multivariate Taylor Expansion"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Multivariate Taylor Expansion

## 1. What is it?

The **multivariate Taylor expansion** of $f:\mathbb{R}^n\to\mathbb{R}$ about $\mathbf{a}$ is
$$f(\mathbf{a}+\mathbf{h})=f(\mathbf{a})+\nabla f(\mathbf{a})^\top\mathbf{h}+\tfrac12\mathbf{h}^\top H(\mathbf{a})\mathbf{h}+\tfrac1{3!}D^3f(\mathbf{a})[\mathbf{h},\mathbf{h},\mathbf{h}]+\dots$$
First order: the tangent plane (linearization); second order: adds curvature through the Hessian; the $k$-th term is a degree-$k$ homogeneous polynomial in $\mathbf{h}$ built from the order-$k$ derivative tensor. With remainder: $f(\mathbf{a}+\mathbf{h})=f(\mathbf{a})+\nabla f^\top\mathbf{h}+\tfrac12\mathbf{h}^\top H(\mathbf{a}+\theta\mathbf{h})\mathbf{h}$ for some $\theta\in(0,1)$.

For vector functions: $\mathbf{F}(\mathbf{a}+\mathbf{h})\approx\mathbf{F}(\mathbf{a})+J\mathbf{h}+\tfrac12\mathbf{h}^\top\mathcal{H}\mathbf{h}$ (the Hessian becomes a 3-tensor).

## 2. Why does it exist?

It underlies nearly all optimization theory and algorithms: gradient descent is justified by the linear model plus smoothness bound, Newton and quasi-Newton by the quadratic model, trust-region methods by where the model is trustworthy. It is also the basis for Laplace approximations, the delta method for error propagation, linearized neural networks (NTK), sensitivity analysis, and local loss-landscape analysis (sharpness).

## 3. When should I use it?

- Deriving and analyzing optimizers (GD, Newton, trust regions).
- Laplace approximation of a posterior around its mode: $\log p(\boldsymbol\theta)\approx\log p(\hat{\boldsymbol\theta})-\tfrac12(\boldsymbol\theta-\hat{\boldsymbol\theta})^\top H(\boldsymbol\theta-\hat{\boldsymbol\theta})$.
- Error propagation (delta method): $\operatorname{Var}f(X)\approx\nabla f^\top\Sigma\nabla f$.
- Linearizing networks (NTK regime), influence functions, sharpness measures.

## 4. How does it work?

**Example**: $f(x,y)=e^{x}\cos y$ at $(0,0)$: $f=1$, $\nabla f=(1,0)$, $H=\begin{pmatrix}1&0\\0&-1\end{pmatrix}$, so $f\approx1+x+\tfrac12(x^2-y^2)$.

**Gradient descent from the quadratic bound**: if $\|H\|\le L$ then $f(\mathbf{x}-\eta\mathbf{g})\le f(\mathbf{x})-\eta\|\mathbf{g}\|^2(1-\tfrac{L\eta}2)$, so $\eta\le1/L$ guarantees descent.

**Newton step**: minimize $m(\mathbf{h})=f+\mathbf{g}^\top\mathbf{h}+\tfrac12\mathbf{h}^\top H\mathbf{h}$: $\mathbf{h}=-H^{-1}\mathbf{g}$ (if $H\succ0$).

**Delta method**: $\mathbf{X}\approx\mathcal{N}(\boldsymbol\mu,\Sigma)\Rightarrow f(\mathbf{X})\approx\mathcal{N}(f(\boldsymbol\mu),\nabla f^\top\Sigma\nabla f)$.

**Multi-index form**: $f(\mathbf{a}+\mathbf{h})=\sum_{|\alpha|\le k}\frac{\partial^\alpha f(\mathbf{a})}{\alpha!}\mathbf{h}^\alpha+R_k$.

## 5. Syntax, rules and mathematics

- First order: $f(\mathbf{a}+\mathbf{h})=f+\nabla f^\top\mathbf{h}+O(\|\mathbf{h}\|^2)$.
- Second order: error $O(\|\mathbf{h}\|^3)$ when $f\in C^3$.
- Remainder (Lagrange): uses the Hessian at an intermediate point.
- Smoothness bound: $f(\mathbf{y})\le f(\mathbf{x})+\nabla f^\top(\mathbf{y}-\mathbf{x})+\tfrac L2\|\mathbf{y}-\mathbf{x}\|^2$.
- Strong convexity bound: $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f^\top(\mathbf{y}-\mathbf{x})+\tfrac\mu2\|\mathbf{y}-\mathbf{x}\|^2$.
- The directional restriction $\phi(t)=f(\mathbf{a}+t\mathbf{h})$ has univariate Taylor coefficients $\phi^{(k)}(0)/k!=D^kf[\mathbf{h}^k]/k!$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Parameters: expansion point, order, step $\mathbf{h}$. SymPy can expand multivariate functions by substituting $x\to a+th$ and expanding in $t$. For neural nets, `torch.func.jvp/hvp`.

## 7. My practical examples

```python
import numpy as np
import sympy as sp

x, y, t = sp.symbols('x y t')
f = sp.exp(x) * sp.cos(y)
grad = sp.Matrix([sp.diff(f, v) for v in (x, y)]); H = sp.hessian(f, (x, y))
a = {x: 0, y: 0}
print("f(a) =", f.subs(a), "| grad =", list(grad.subs(a)), "| H =", H.subs(a).tolist())
T2 = f.subs(a) + (grad.subs(a).T * sp.Matrix([x, y]))[0] + sp.Rational(1, 2) * (sp.Matrix([[x, y]]) * H.subs(a) * sp.Matrix([x, y]))[0]
print("second-order model:", sp.simplify(T2))

# approximation error scales like h^2 (first order) and h^3 (second order)
F = sp.lambdify((x, y), f, 'numpy'); T1 = lambda h: 1 + h[0]; T2n = lambda h: 1 + h[0] + 0.5 * (h[0] ** 2 - h[1] ** 2)
d = np.array([0.6, 0.8])
for s in (0.1, 0.05, 0.025):
    h = s * d; print(f"|h|={s}: 1st-order error {abs(F(*h) - T1(h)):.2e}, 2nd-order error {abs(F(*h) - T2n(h)):.2e}")

# the smoothness (descent) lemma with a logistic-regression loss
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 4)); yv = (X @ rng.normal(size=4) > 0).astype(float); sig = lambda z: 1 / (1 + np.exp(-z))
loss = lambda w: -np.mean(yv * np.log(sig(X @ w)) + (1 - yv) * np.log(1 - sig(X @ w)))
grad_ = lambda w: X.T @ (sig(X @ w) - yv) / 100
L = np.linalg.eigvalsh(X.T @ X / 100).max() / 4
w = rng.normal(size=4); g = grad_(w); eta = 1 / L
print("descent lemma:", loss(w - eta * g) <= loss(w) - eta / 2 * g @ g + 1e-12)

# Newton step minimizes the quadratic model exactly
A = np.array([[3.0, 1.0], [1.0, 2.0]]); b = np.array([1.0, -1.0]); fq = lambda v: 0.5 * v @ A @ v - b @ v
v0 = np.array([5.0, 5.0]); step = -np.linalg.solve(A, A @ v0 - b)
print("one Newton step reaches the minimum:", np.allclose(v0 + step, np.linalg.solve(A, b)))

# delta method: variance of f(X) = x1 * x2 for X ~ N(mu, Sigma)
mu = np.array([2.0, 3.0]); Sigma = np.array([[0.04, 0.01], [0.01, 0.09]])
gfun = np.array([mu[1], mu[0]]); var_delta = gfun @ Sigma @ gfun
samples = rng.multivariate_normal(mu, Sigma, size=400000)
print("delta-method variance:", var_delta.round(5), "| Monte Carlo:", np.var(samples[:, 0] * samples[:, 1]).round(5))

# Laplace approximation of a 1-D posterior
th = np.linspace(-1, 6, 4000); logp = lambda t_: -0.5 * (t_ - 2) ** 2 + np.log(1 + np.exp(-(t_ - 1) ** 2))
mode = th[np.argmax(logp(th))]; hh = 1e-4
curv = -(logp(mode + hh) - 2 * logp(mode) + logp(mode - hh)) / hh ** 2
print("mode:", mode.round(3), "| Laplace std = 1/sqrt(curvature):", (1 / np.sqrt(curv)).round(4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting the $\tfrac12$ in the quadratic term or the symmetric structure of the Hessian.
- Using a second-order model far from the expansion point (large steps).
- Newton steps with an indefinite Hessian (they can go to saddles or maxima).
- Ignoring the remainder when deciding step sizes.
- Applying the delta method when $f$ is far from linear over the spread of $X$.

## 9. Edge cases

- Non-differentiable functions have no Taylor expansion (use subgradient models).
- The quadratic model is unbounded below if $H$ has a negative eigenvalue (trust regions fix this).
- Higher-order terms are tensors with $n^k$ entries (rarely stored).
- At a critical point of a degenerate Hessian the cubic terms decide behavior.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]] — univariate Taylor series
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradient is the linear term
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — Hessian is the quadratic term
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/45 - Convex Functions and Derivatives|Convex Functions and Derivatives]] — convexity bounds from Taylor expansions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/39 - Lagrange Multipliers|Lagrange Multipliers]] — constrained problems use second-order conditions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — stochastic gradient analysis uses these bounds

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/13 - Integrals|Integrals]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
