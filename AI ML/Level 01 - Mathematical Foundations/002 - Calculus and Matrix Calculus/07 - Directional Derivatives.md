---
title: "Directional Derivatives"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Directional Derivatives

## 1. What is it?

The **directional derivative** of $f:\mathbb{R}^n\to\mathbb{R}$ at $\mathbf{x}$ in the direction of a unit vector $\mathbf{u}$ is $D_{\mathbf{u}}f(\mathbf{x})=\lim_{t\to0}\dfrac{f(\mathbf{x}+t\mathbf{u})-f(\mathbf{x})}{t}=\dfrac{d}{dt}f(\mathbf{x}+t\mathbf{u})\Big|_{t=0}$. It is the rate of change of $f$ if you walk from $\mathbf{x}$ in direction $\mathbf{u}$. If $f$ is differentiable, $D_{\mathbf{u}}f(\mathbf{x})=\nabla f(\mathbf{x})^\top\mathbf{u}$.

Partial derivatives are the special cases $\mathbf{u}=\mathbf{e}_i$.

Intuition: standing on a hillside, the slope you feel depends on the direction you face; the directional derivative is that slope.

## 2. Why does it exist?

It explains why the gradient points in the direction of steepest ascent: among all unit directions, $\nabla f^\top\mathbf{u}$ is maximized by $\mathbf{u}=\nabla f/\|\nabla f\|$. It underlies line searches (restrict $f$ to a line and optimize in $t$), Hessian-vector products ($D_{\mathbf{v}}\nabla f$), forward-mode autodiff (JVP), adversarial attacks (perturb along a chosen direction), and curvature analysis along a direction.

## 3. When should I use it?

- Gradient descent/ascent direction analysis.
- Line search and step-size selection ($\phi(t)=f(\mathbf{x}+t\mathbf{d})$).
- Forward-mode derivatives (Jacobian-vector products).
- Probing loss-landscape slices and sharpness along specific directions.

## 4. How does it work?

**Compute**: $D_{\mathbf{u}}f=\sum_iu_i\,\partial_if=\nabla f\cdot\mathbf{u}$. For a non-unit direction $\mathbf{v}$ the quantity $\nabla f\cdot\mathbf{v}$ is the derivative along the *curve* with velocity $\mathbf{v}$ (normalize if you want per-unit-length slope).

**Example**: $f(x,y)=x^2+3y$ at $(1,2)$: $\nabla f=(2,3)$. Direction $\mathbf{u}=(1,1)/\sqrt2$: $D_{\mathbf{u}}f=5/\sqrt2\approx3.54$. Steepest ascent: $(2,3)/\sqrt{13}$ with slope $\sqrt{13}\approx3.61$.

**Steepest ascent/descent**: $\max_{\|\mathbf{u}\|=1}D_{\mathbf{u}}f=\|\nabla f\|$ at $\mathbf{u}=\nabla f/\|\nabla f\|$; minimum $-\|\nabla f\|$ at $-\nabla f/\|\nabla f\|$; zero along level curves (directions orthogonal to $\nabla f$).

**Second directional derivative**: $\frac{d^2}{dt^2}f(\mathbf{x}+t\mathbf{u})=\mathbf{u}^\top H\mathbf{u}$ (curvature along $\mathbf{u}$).

## 5. Syntax, rules and mathematics

- $D_{\mathbf{u}}f=\nabla f\cdot\mathbf{u}$ (differentiable $f$).
- $|D_{\mathbf{u}}f|\le\|\nabla f\|$ (Cauchy-Schwarz), with equality iff $\mathbf{u}\parallel\nabla f$.
- $D_{\mathbf{u}}f=0$ iff $\mathbf{u}\perp\nabla f$ (tangent to the level set).
- Linear in $\mathbf{u}$ if $f$ is differentiable (not in general otherwise: existence of all directional derivatives does not imply differentiability).
- Vector-valued $\mathbf{F}$: $D_{\mathbf{v}}\mathbf{F}=J_{\mathbf{F}}\mathbf{v}$ (Jacobian-vector product).
- Curvature along $\mathbf{u}$: $\mathbf{u}^\top H\mathbf{u}$; Hessian-vector product $H\mathbf{v}=D_{\mathbf{v}}\nabla f$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Direction must be normalized for a "per unit length" slope: `u / np.linalg.norm(u)`. Numerically: `(f(x + h*u) - f(x - h*u)) / (2*h)`.

## 7. My practical examples

```python
import numpy as np

f = lambda p: p[0] ** 2 + 3 * p[1]
grad = lambda p: np.array([2 * p[0], 3.0])
p = np.array([1.0, 2.0])

u = np.array([1.0, 1.0]) / np.sqrt(2)
h = 1e-6
print("directional derivative (gradient):", grad(p) @ u, "| numeric:", (f(p + h * u) - f(p - h * u)) / (2 * h))

# steepest ascent direction attains the maximum slope ||grad||
th = np.linspace(0, 2 * np.pi, 3601); U = np.vstack([np.cos(th), np.sin(th)])
slopes = grad(p) @ U
print("max slope over unit directions:", slopes.max().round(6), "| ||grad||:", np.linalg.norm(grad(p)).round(6))
print("direction of max slope:", U[:, slopes.argmax()].round(3), "| grad/||grad||:", (grad(p) / np.linalg.norm(grad(p))).round(3))
print("slope along the level-curve tangent:", grad(p) @ np.array([-3.0, 2.0]) / np.sqrt(13))

# line search along the negative gradient
g = lambda q: (q[0] - 3) ** 2 + 2 * (q[1] + 1) ** 2; gg = lambda q: np.array([2 * (q[0] - 3), 4 * (q[1] + 1)])
x0 = np.array([0.0, 0.0]); d = -gg(x0)
phi = lambda t: g(x0 + t * d)
ts = np.linspace(0, 1, 1001); t_best = ts[np.argmin([phi(t) for t in ts])]
print("best step along -grad:", t_best.round(3), "| decrease:", (g(x0) - phi(t_best)).round(4))
print("slope of phi at t=0 equals -||grad||^2:", ((phi(h) - phi(-h)) / (2 * h)).round(4), (-d @ d).round(4))

# curvature along a direction u^T H u via second difference
Hm = np.array([[2.0, 0.0], [0.0, 4.0]])
v = np.array([0.6, 0.8])
curv_num = (g(x0 + h * 100 * v) - 2 * g(x0) + g(x0 - h * 100 * v)) / (h * 100) ** 2
print("second directional derivative:", curv_num.round(4), "| u^T H u:", (v @ Hm @ v).round(4))

# existence of all directional derivatives without differentiability
def weird(q):
    a, b = q
    return 0.0 if (a == 0 and b == 0) else a**2 * b / (a**4 + b**2)
for ang in (0.3, 1.0, 2.0):
    uu = np.array([np.cos(ang), np.sin(ang)]); t = 1e-7
    print(f"direction {ang}: D_u f(0) ≈ {(weird(t * uu) - weird(np.zeros(2))) / t:.4f}")
print("along the parabola y=x^2 the function stays at", weird(np.array([1e-3, 1e-6])), "(not continuous at 0)")

# Hessian-vector product as a directional derivative of the gradient
Hvp = (gg(x0 + h * v) - gg(x0 - h * v)) / (2 * h)
print("Hv via directional derivative of the gradient:", Hvp.round(4), "| exact:", (Hm @ v).round(4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using a non-unit direction and calling the result "the slope per unit distance".
- Believing directional derivatives in every direction guarantee differentiability.
- Forgetting the sign: descent uses $-\nabla f$.
- Mixing the gradient (a vector) with the directional derivative (a scalar).
- Using $D_{\mathbf{u}}f=\nabla f\cdot\mathbf{u}$ when $f$ is not differentiable at the point.

## 9. Edge cases

- At critical points ($\nabla f=0$) all first directional derivatives vanish; second-order analysis is needed.
- Non-smooth functions (e.g. $|x|+|y|$, ReLU nets) have direction-dependent one-sided derivatives (not linear in $\mathbf{u}$).
- Zero direction ($\mathbf{u}=0$) trivially gives 0.
- Along level sets the rate of change is zero.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/06 - Partial Derivatives|Partial Derivatives]] — partial derivatives are the axis-aligned cases
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — the gradient gives all directional derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — Hessian gives the curvature along a direction
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/28 - Jacobian-Vector Products|Jacobian-Vector Products]] — Jacobian-vector products
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/36 - Gradient Checking|Gradient Checking]] — gradient checking uses directional derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — stochastic gradients choose descent directions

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/06 - Partial Derivatives|Partial Derivatives]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
