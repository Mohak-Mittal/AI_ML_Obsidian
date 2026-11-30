---
title: "Jacobian-Vector Products"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Jacobian-Vector Products

## 1. What is it?

A **Jacobian-vector product (JVP)** computes $J\mathbf{v}$ for a tangent vector $\mathbf{v}\in\mathbb{R}^n$ and the Jacobian $J\in\mathbb{R}^{m\times n}$ of $\mathbf{f}:\mathbb{R}^n\to\mathbb{R}^m$, *without forming $J$*. It is the directional derivative of $\mathbf{f}$ along $\mathbf{v}$: $J\mathbf{v}=\frac d{dt}\mathbf{f}(\mathbf{x}+t\mathbf{v})\big|_{t=0}$. Forward-mode autodiff computes it by propagating (value, tangent) pairs through the program in a single forward pass.

Intuition: "if I nudge the input along $\mathbf{v}$, how do all the outputs move?" This is the natural question for forward-mode, and one pass answers it for all outputs simultaneously.

## 2. Why does it exist?

JVPs are efficient when there are few inputs (or few directions of interest) and many outputs: sensitivity analysis, Jacobian columns, tangent propagation, **forward-over-reverse Hessian-vector products**, directional derivatives for gradient checking, Gauss-Newton and natural-gradient products ($J^\top J\mathbf{v}$ = VJP of a JVP), Fisher-vector products, neural tangent kernel computations and "forward gradient" methods that avoid backpropagation.

## 3. When should I use it?

- Computing Jacobian columns or directional derivatives.
- Hessian-vector products (JVP of the gradient).
- Gauss-Newton/Fisher products $J^\top(J\mathbf{v})$.
- Forward-mode gradients (stochastic estimators $\nabla f\approx(\nabla f\cdot\mathbf{v})\mathbf{v}$ with random $\mathbf{v}$).

## 4. How does it work?

**JVP rules**: $\dot{\mathbf{y}}=J\dot{\mathbf{x}}$ propagated through each primitive: linear $\dot{\mathbf{y}}=W\dot{\mathbf{x}}$; elementwise $\dot{\mathbf{y}}=\phi'(\mathbf{x})\circ\dot{\mathbf{x}}$; product $\dot{(uv)}=\dot uv+u\dot v$; $\dot{\sin u}=\cos u\,\dot u$; matmul $\dot C=\dot AB+A\dot B$.

**Dual numbers**: represent $x+\varepsilon\dot x$ with $\varepsilon^2=0$; evaluating $f$ on dual numbers gives $f(x)+\varepsilon f'(x)\dot x$.

**Cost**: one JVP $\approx$ a small constant multiple of one function evaluation. Jacobian via JVPs needs $n$ passes (columns); via VJPs $m$ passes (rows). Choose forward mode when $n\le m$, reverse when $n\gg m$.

**Forward gradient**: sample $\mathbf{v}\sim\mathcal{N}(0,I)$, compute $(\nabla f^\top\mathbf{v})\mathbf{v}$ with one JVP: an unbiased gradient estimate without a backward pass (high variance).

**Forward-over-reverse HVP**: $H\mathbf{v}=\text{JVP}(\nabla f,\mathbf{v})$.

## 5. Syntax, rules and mathematics

- $\mathrm{JVP}(\mathbf{x},\mathbf{v})=J(\mathbf{x})\mathbf{v}$; chain: tangents pass through each primitive in order.
- VJP and JVP are transposes: $\langle\mathbf{u},J\mathbf{v}\rangle=\langle J^\top\mathbf{u},\mathbf{v}\rangle$.
- Directional derivative: $D_{\mathbf{v}}f=\nabla f^\top\mathbf{v}$ (scalar case).
- Cost per JVP $\sim2$-$3\times$ forward pass; memory $O(1)$ extra (no need to store the graph).
- Gauss-Newton product: $G\mathbf{v}=J^\top(\nabla^2_{\mathbf{y}}\ell)(J\mathbf{v})$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`jax.jvp(f, (x,), (v,))`, `torch.func.jvp`, `torch.autograd.functional.jvp`. Dual-number implementation is a good way to learn: override `+`, `*`, `sin`, etc.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
def num_jac(f, v, h=1e-6):
    return np.column_stack([(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(len(v))])

# forward mode with dual numbers
class Dual:
    def __init__(self, val, tan=0.0): self.val, self.tan = val, tan
    def __add__(s, o): o = o if isinstance(o, Dual) else Dual(o); return Dual(s.val + o.val, s.tan + o.tan)
    __radd__ = __add__
    def __mul__(s, o): o = o if isinstance(o, Dual) else Dual(o); return Dual(s.val * o.val, s.tan * o.val + s.val * o.tan)
    __rmul__ = __mul__
    def __sub__(s, o): o = o if isinstance(o, Dual) else Dual(o); return Dual(s.val - o.val, s.tan - o.tan)
    def __truediv__(s, o): o = o if isinstance(o, Dual) else Dual(o); return Dual(s.val / o.val, (s.tan * o.val - s.val * o.tan) / o.val ** 2)
def dsin(a): return Dual(np.sin(a.val), np.cos(a.val) * a.tan)
def dexp(a): return Dual(np.exp(a.val), np.exp(a.val) * a.tan)

f = lambda x, y: dsin(x * y) + dexp(x) / (y * y + 1.0)          # f(x,y) = sin(xy) + e^x/(y^2+1)
x0, y0 = 0.7, 1.3
v = (0.6, -0.8)                                                  # direction
out = f(Dual(x0, v[0]), Dual(y0, v[1]))
fnum = lambda xx, yy: np.sin(xx * yy) + np.exp(xx) / (yy ** 2 + 1)
d_num = (fnum(x0 + 1e-6 * v[0], y0 + 1e-6 * v[1]) - fnum(x0 - 1e-6 * v[0], y0 - 1e-6 * v[1])) / 2e-6
print("dual-number directional derivative:", np.round(out.tan, 8), "| numeric:", np.round(d_num, 8))

# JVP rules for a small network, verified against J v
W1, W2 = rng.normal(size=(4, 3)), rng.normal(size=(2, 4)); x = rng.normal(size=3); v = rng.normal(size=3)
def f_net(z): return W2 @ np.tanh(W1 @ z)
a = W1 @ x; ta = W1 @ v; h = np.tanh(a); th = (1 - h ** 2) * ta; jvp = W2 @ th
print("manual JVP equals J v:", np.allclose(jvp, num_jac(f_net, x) @ v, atol=1e-6))

# transpose relation: <u, J v> = <J^T u, v>
u = rng.normal(size=2); Jn = num_jac(f_net, x)
print("<u, Jv> = <J^T u, v>:", np.isclose(u @ (Jn @ v), (Jn.T @ u) @ v))

# Jacobian columns by JVPs (n=3 passes) vs rows by VJPs (m=2 passes)
cols = np.column_stack([ (W2 @ ((1 - np.tanh(a) ** 2) * (W1 @ e))) for e in np.eye(3)])
rows = np.vstack([ W1.T @ ((1 - np.tanh(a) ** 2) * (W2.T @ e)) for e in np.eye(2)])
print("columns via JVP == rows via VJP:", np.allclose(cols, rows))

# forward-over-reverse Hessian-vector product of a loss
A = rng.normal(size=(3, 3)); fl = lambda z: np.sin(z).sum() + z @ A @ z; gl = lambda z: np.cos(z) + (A + A.T) @ z
hvp = (gl(x + 1e-6 * v) - gl(x - 1e-6 * v)) / 2e-6
print("HVP equals H v:", np.allclose(hvp, (-np.diag(np.sin(x)) + A + A.T) @ v, atol=1e-5))

# forward-gradient estimator: unbiased with a single JVP per sample
g_true = gl(x); est = np.zeros(3); N = 200000
for _ in range(2000):
    vv = rng.normal(size=3); est += (g_true @ vv) * vv
est /= 2000; print("forward-gradient estimate (2000 samples):", np.round(est, 2), "| true gradient:", np.round(g_true, 2))

# Gauss-Newton vector product J^T (J v) for a least-squares model
Jn = num_jac(f_net, x); print("Gauss-Newton product via JVP then VJP:", np.allclose(Jn.T @ (Jn @ v), (Jn.T @ Jn) @ v))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using forward mode when there are many inputs and a scalar output (reverse mode is far cheaper).
- Confusing tangent (input-space direction) with cotangent (output-space direction).
- Forgetting that each JVP handles a single direction.
- Mixing up $J\mathbf{v}$ and $J^\top\mathbf{u}$ dimensions.
- Ignoring the variance of forward-gradient estimators.

## 9. Edge cases

- Branching/control flow: tangents follow the executed branch.
- Non-differentiable points (ReLU at 0) give a subgradient tangent.
- Dual-number overloading doubles arithmetic cost and memory of values.
- Higher-order forward mode (Taylor mode) is more efficient for repeated derivatives of the same function.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]] — VJPs are the adjoint operation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/30 - Forward Mode Autodiff|Forward Mode Autodiff]] — forward mode autodiff
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]] — autodiff overview
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Jacobian
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/07 - Directional Derivatives|Directional Derivatives]] — directional derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — Hessian-vector products
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/36 - Gradient Checking|Gradient Checking]] — gradient checking can use JVPs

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/27 - Vector-Jacobian Products|Vector-Jacobian Products]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
