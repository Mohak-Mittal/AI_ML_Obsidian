---
title: "Partial Derivatives"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Partial Derivatives

## 1. What is it?

For a function of several variables $f(x_1,\dots,x_n)$, the **partial derivative** with respect to $x_i$ is the derivative treating all other variables as constants: $\dfrac{\partial f}{\partial x_i}=\lim_{h\to0}\dfrac{f(\dots,x_i+h,\dots)-f(\dots,x_i,\dots)}{h}$. It measures the rate of change along the $i$-th coordinate axis. Collecting all of them gives the gradient $\nabla f=(\partial_1f,\dots,\partial_nf)$.

Notation: $\partial_if$, $f_{x_i}$, $\dfrac{\partial f}{\partial x_i}$. Second partials: $\dfrac{\partial^2f}{\partial x_i\partial x_j}$.

Intuition: hold every dial fixed except one and see how the output responds to turning that dial.

## 2. Why does it exist?

Models have many parameters; training needs the sensitivity of the loss to each. Partial derivatives are the entries of the gradient, Jacobian and Hessian. Mixed partials appear in curvature and second-order methods; partial differential equations (heat, wave, diffusion; score-based generative models) are relations between partial derivatives.

## 3. When should I use it?

- Computing gradients of losses with many parameters.
- Sensitivity of an output to each input feature.
- Building Jacobians and Hessians.
- Physics-informed models and PDE constraints.

## 4. How does it work?

**Example**: $f(x,y)=x^2y+\sin(xy)$. $f_x=2xy+y\cos(xy)$, $f_y=x^2+x\cos(xy)$.

**Mixed partials**: $f_{xy}=2x+\cos(xy)-xy\sin(xy)=f_{yx}$ (equal, by Schwarz/Clairaut when the second partials are continuous).

**Differentiability vs partial derivatives**: all partials existing at a point does *not* guarantee differentiability or even continuity there; but continuous partials in a neighbourhood do guarantee (continuous) differentiability, and then $f(\mathbf{x}+\mathbf{h})\approx f(\mathbf{x})+\nabla f^\top\mathbf{h}$.

**Total differential**: $df=\sum_i\frac{\partial f}{\partial x_i}dx_i$.

**Linear regression** $L=\frac1{2N}\sum(\mathbf{w}^\top\mathbf{x}_i-y_i)^2$: $\partial L/\partial w_j=\frac1N\sum(\mathbf{w}^\top\mathbf{x}_i-y_i)x_{ij}$.

## 5. Syntax, rules and mathematics

- $\partial_i$ is linear and obeys product/quotient/chain rules.
- Clairaut-Schwarz: if $f_{ij},f_{ji}$ are continuous, $f_{ij}=f_{ji}$.
- Chain rule: $\frac{\partial f}{\partial t}=\sum_i\frac{\partial f}{\partial x_i}\frac{\partial x_i}{\partial t}$.
- Continuous partial derivatives $\Rightarrow$ differentiable $\Rightarrow$ continuous.
- Stationary point: all $\partial_if=0$.
- Counter-example: $f=\frac{xy}{x^2+y^2}$ ($f(0,0)=0$) has both partials at the origin but is not continuous there.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`sp.diff(f, x, y)` for mixed partials; numerically use central differences along each axis or autodiff. Shape: for $f:\mathbb{R}^n\to\mathbb{R}$ there are $n$ first and $n^2$ second partials.

## 7. My practical examples

```python
import numpy as np
import sympy as sp

x, y = sp.symbols('x y')
f = x**2 * y + sp.sin(x * y)
fx, fy = sp.diff(f, x), sp.diff(f, y)
print("f_x =", fx, "\nf_y =", fy)
fxy, fyx = sp.diff(f, x, y), sp.diff(f, y, x)
print("mixed partials equal:", sp.simplify(fxy - fyx) == 0)

# numeric partials by central differences
F = sp.lambdify((x, y), f, 'numpy'); Fx = sp.lambdify((x, y), fx, 'numpy')
p = (1.2, 0.7); h = 1e-6
print("numeric f_x:", (F(p[0] + h, p[1]) - F(p[0] - h, p[1])) / (2 * h), "| analytic:", Fx(*p))

# partial derivatives of a linear-regression loss
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 3)); w_true = np.array([1.0, -2.0, 0.5]); yv = X @ w_true + 0.1 * rng.normal(size=100)
loss = lambda w: 0.5 * np.mean((X @ w - yv) ** 2)
w = rng.normal(size=3)
grad = X.T @ (X @ w - yv) / len(yv)
num = np.array([(loss(w + h * e) - loss(w - h * e)) / (2 * h) for e in np.eye(3)])
print("analytic partials:", grad.round(6), "| numeric:", num.round(6))

# partial derivatives exist but function is discontinuous
g = lambda a, b: 0.0 if (a == 0 and b == 0) else a * b / (a**2 + b**2)
print("partials at origin:", (g(h, 0) - g(0, 0)) / h, (g(0, h) - g(0, 0)) / h, "| value along y=x:", g(1e-3, 1e-3), "(not 0 -> discontinuous)")

# Schwarz theorem can fail without continuity of second partials
def fpeano(a, b): return 0.0 if (a == 0 and b == 0) else a * b * (a**2 - b**2) / (a**2 + b**2)
d = 1e-4
fx_at0 = lambda yy: (fpeano(d, yy) - fpeano(-d, yy)) / (2 * d)       # f_x(0, y)
fy_at0 = lambda xx: (fpeano(xx, d) - fpeano(xx, -d)) / (2 * d)       # f_y(x, 0)
f_xy = (fx_at0(d) - fx_at0(-d)) / (2 * d); f_yx = (fy_at0(d) - fy_at0(-d)) / (2 * d)
print("Peano example at the origin: d/dy[f_x] =", round(f_xy, 4), "| d/dx[f_y] =", round(f_yx, 4), "-> mixed partials differ (second partials are not continuous)")

# total differential approximates change
a0 = np.array([1.2, 0.7]); da = np.array([0.01, -0.02])
approx = sp.lambdify((x, y), fx)(*a0) * da[0] + sp.lambdify((x, y), fy)(*a0) * da[1]
print("df approx:", approx, "| actual change:", F(*(a0 + da)) - F(*a0))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting to treat other variables as constants (or treating a dependent variable as constant).
- Confusing $\frac{\partial f}{\partial x}$ with the total derivative $\frac{df}{dx}$ when other variables depend on $x$.
- Assuming mixed partials are always equal (continuity needed).
- Believing existence of all partials implies differentiability.
- Mixing up the order notation for mixed partials.

## 9. Edge cases

- Partials may exist at a point where $f$ is not continuous.
- At kinks (ReLU, max) partial derivatives may fail to exist; autodiff chooses subgradients.
- Boundary of the domain: only one-sided partials.
- For parameters constrained to a manifold (e.g. unit norm), use Riemannian gradients, not raw partials.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/02 - Derivatives|Derivatives]] — single-variable derivative
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/07 - Directional Derivatives|Directional Derivatives]] — directional derivatives generalize partials
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradient collects the partial derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Jacobian collects partials of vector functions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — Hessian collects second partials
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/20 - Partial Differential Equations Basics|Partial Differential Equations Basics]] — partial differential equations
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/12 - Multivariate Taylor Expansion|Multivariate Taylor Expansion]] — multivariate Taylor expansion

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/05 - Product and Quotient Rules|Product and Quotient Rules]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/07 - Directional Derivatives|Directional Derivatives]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
