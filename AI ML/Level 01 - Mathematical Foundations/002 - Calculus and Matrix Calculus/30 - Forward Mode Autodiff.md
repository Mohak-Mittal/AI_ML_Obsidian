---
title: "Forward Mode Autodiff"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Forward Mode Autodiff

## 1. What is it?

**Forward mode automatic differentiation** computes derivatives by propagating, alongside each intermediate value $v_i$, its **tangent** $\dot v_i=\partial v_i/\partial\mathbf{x}\cdot\dot{\mathbf{x}}$ (the derivative with respect to the input along a chosen direction $\dot{\mathbf{x}}$) through the computation in the same order as evaluation. A single forward sweep yields $f(\mathbf{x})$ and the directional derivative $J\dot{\mathbf{x}}$. Seeding $\dot{\mathbf{x}}=\mathbf{e}_j$ yields the $j$-th column of the Jacobian.

Implementation by **dual numbers**: $a+b\varepsilon$ with $\varepsilon^2=0$ so $f(x+\varepsilon)=f(x)+f'(x)\varepsilon$.

## 2. Why does it exist?

Forward mode is simple, needs no stored graph (constant extra memory), handles any control flow naturally, composes for higher-order derivatives (Taylor mode), and is the best choice when inputs are few and outputs many (Jacobian of a map $\mathbb{R}^n\to\mathbb{R}^m$ with $n\le m$), for sensitivity analysis, for directional derivatives and as the inner mode of forward-over-reverse Hessian-vector products.

## 3. When should I use it?

- Jacobians of functions with few inputs (e.g. physical parameter calibration).
- Hessian-vector products and Hessian computation (`jacfwd(jacrev)`).
- Directional derivatives, gradient checking.
- Higher-order derivatives via Taylor-mode AD (e.g. for PDE residuals in PINNs).

## 4. How does it work?

**Worked example**: $f(x_1,x_2)=x_1x_2+\sin x_1$ at $(2,3)$ with seed $\dot x_1=1,\dot x_2=0$.
- $v_1=x_1=2$, $\dot v_1=1$; $v_2=x_2=3$, $\dot v_2=0$
- $v_3=v_1v_2=6$, $\dot v_3=\dot v_1v_2+v_1\dot v_2=3$
- $v_4=\sin v_1=0.909$, $\dot v_4=\cos v_1\,\dot v_1=-0.416$
- $v_5=v_3+v_4=6.909$, $\dot v_5=3-0.416=2.584=\partial f/\partial x_1$.
A second pass with seed $(0,1)$ gives $\partial f/\partial x_2=2$.

**Primitive tangent rules**: $\dot{(a+b)}=\dot a+\dot b$; $\dot{(ab)}=\dot ab+a\dot b$; $\dot{(a/b)}=(\dot ab-a\dot b)/b^2$; $\dot{(\phi(a))}=\phi'(a)\dot a$.

**Cost**: one pass per input direction. With vectorized (batched) tangents ($k$ directions at once) the Jacobian in $\lceil n/k\rceil$ sweeps.

**Higher order (Taylor mode)**: propagate truncated Taylor series $v(t)=v_0+v_1t+\dots+v_kt^k$ for derivatives up to order $k$ in one sweep.

## 5. Syntax, rules and mathematics

- Tangent of a composition is propagated multiplicatively: $\dot{y}=\sum_j\frac{\partial\phi}{\partial u_j}\dot u_j$.
- Cost per direction: $\approx2$-$3\times$ forward evaluation; memory $O(1)$ beyond the evaluation.
- Jacobian ($m\times n$) by forward mode: $n$ sweeps.
- Hessian-vector product: forward over reverse in $O(1)\times$ gradient cost.
- Dual number algebra: $(a+b\varepsilon)(c+d\varepsilon)=ac+(ad+bc)\varepsilon$.
- Exact (no truncation error); equals the derivative of the implemented program.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`jax.jvp`, `jax.jacfwd`; PyTorch `torch.func.jvp/jacfwd`; Julia ForwardDiff; manual dual-number classes for learning.

## 7. My practical examples

```python
import numpy as np

class Dual:
    __slots__ = ("v", "d")
    def __init__(self, v, d=0.0): self.v, self.d = v, d
    @staticmethod
    def lift(o): return o if isinstance(o, Dual) else Dual(o, 0.0)
    def __add__(s, o): o = Dual.lift(o); return Dual(s.v + o.v, s.d + o.d)
    __radd__ = __add__
    def __sub__(s, o): o = Dual.lift(o); return Dual(s.v - o.v, s.d - o.d)
    def __rsub__(s, o): return Dual.lift(o) - s
    def __mul__(s, o): o = Dual.lift(o); return Dual(s.v * o.v, s.d * o.v + s.v * o.d)
    __rmul__ = __mul__
    def __truediv__(s, o): o = Dual.lift(o); return Dual(s.v / o.v, (s.d * o.v - s.v * o.d) / o.v ** 2)
    def __pow__(s, n): return Dual(s.v ** n, n * s.v ** (n - 1) * s.d)
    def __neg__(s): return Dual(-s.v, -s.d)
def sin(a): return Dual(np.sin(a.v), np.cos(a.v) * a.d)
def cos(a): return Dual(np.cos(a.v), -np.sin(a.v) * a.d)
def exp(a): return Dual(np.exp(a.v), np.exp(a.v) * a.d)
def log(a): return Dual(np.log(a.v), a.d / a.v)
def tanh(a): t = np.tanh(a.v); return Dual(t, (1 - t * t) * a.d)

# worked example: f(x1, x2) = x1*x2 + sin(x1) at (2, 3)
f = lambda x1, x2: x1 * x2 + sin(x1)
d1 = f(Dual(2.0, 1.0), Dual(3.0, 0.0)); d2 = f(Dual(2.0, 0.0), Dual(3.0, 1.0))
print("f =", np.round(d1.v, 4), "| df/dx1 =", np.round(d1.d, 4), "(3 + cos 2) | df/dx2 =", np.round(d2.d, 4), "(= x1 = 2)")

# Jacobian of a vector function with a loop, column by column
def fvec(x):  # R^3 -> R^2
    s = Dual.lift(0.0)
    for xi in x[:2]: s = s + xi * xi
    return [sin(s) + x[2], exp(x[0]) * cos(x[1])]
def jacobian_fwd(f, x0):
    n = len(x0); cols = []
    for j in range(n):
        out = f([Dual(x0[i], 1.0 if i == j else 0.0) for i in range(n)]); cols.append([o.d for o in out])
    return np.array(cols).T
x0 = np.array([0.4, -0.7, 1.1]); Jfwd = jacobian_fwd(fvec, x0)
fn = lambda x: np.array([np.sin(x[0] ** 2 + x[1] ** 2) + x[2], np.exp(x[0]) * np.cos(x[1])])
Jnum = np.column_stack([(fn(x0 + 1e-6 * e) - fn(x0 - 1e-6 * e)) / 2e-6 for e in np.eye(3)])
print("forward-mode Jacobian error:", np.abs(Jfwd - Jnum).max())

# forward mode needs no stored graph and handles control flow
def collatz_like(x):
    for _ in range(4): x = x * x - 0.3 if x.v > 0.5 else x * 1.5 + 0.1
    return x
r = collatz_like(Dual(0.8, 1.0)); h = 1e-6
fn2 = lambda x: (lambda x_: x_)(__import__('functools').reduce(lambda a, _: a * a - 0.3 if a > 0.5 else a * 1.5 + 0.1, range(4), x))
print("control flow derivative:", np.round(r.d, 6), "| numeric:", np.round((fn2(0.8 + h) - fn2(0.8 - h)) / (2 * h), 6))

# dual numbers give machine-precision derivatives (finite differences do not)
g = lambda a: exp(sin(a * a) + a ** 3); xa = 0.9
exact = np.exp(np.sin(xa ** 2) + xa ** 3) * (np.cos(xa ** 2) * 2 * xa + 3 * xa ** 2)
print("dual error:", f"{abs(g(Dual(xa, 1.0)).d - exact):.1e}", "| finite-difference error (h=1e-6):", f"{abs((np.exp(np.sin((xa + 1e-6) ** 2) + (xa + 1e-6) ** 3) - np.exp(np.sin((xa - 1e-6) ** 2) + (xa - 1e-6) ** 3)) / 2e-6 - exact):.1e}")

# second derivatives with a hyper-dual number (value, first and second tangent)
class D2:
    def __init__(self, v, d=0.0, dd=0.0): self.v, self.d, self.dd = v, d, dd
    def __mul__(s, o): o = o if isinstance(o, D2) else D2(o); return D2(s.v * o.v, s.v * o.d + s.d * o.v, s.v * o.dd + 2 * s.d * o.d + s.dd * o.v)
    __rmul__ = __mul__
def d2sin(a): return D2(np.sin(a.v), np.cos(a.v) * a.d, np.cos(a.v) * a.dd - np.sin(a.v) * a.d ** 2)
def d2exp(a): return D2(np.exp(a.v), np.exp(a.v) * a.d, np.exp(a.v) * (a.dd + a.d ** 2))
x_ = 0.9
r2 = d2exp(d2sin(D2(x_, 1.0, 0.0)))                      # f(x) = exp(sin x)
print("f' =", np.round(r2.d, 8), "| f'' =", np.round(r2.dd, 8), "| exact f'' =", np.round(np.exp(np.sin(x_)) * (np.cos(x_) ** 2 - np.sin(x_)), 8))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using forward mode to get the gradient of a scalar loss over many parameters (needs $n$ passes).
- Forgetting to reset tangents (seeds) between passes.
- Mixing real and dual numbers incorrectly (constants must be lifted with zero tangent).
- Numerical issues: tangents can overflow/underflow like values.
- Expecting speedups without vectorizing multiple tangent directions.

## 9. Edge cases

- Non-smooth points (|x|, ReLU) produce a one-sided derivative.
- Functions that call non-overloaded external code lose their derivative.
- Nested forward mode (perturbation confusion) needs careful tagging.
- Complex-step differentiation is a related trick: $f'(x)\approx\operatorname{Im}f(x+ih)/h$.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]] — automatic differentiation overview
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]] — reverse mode is the complement
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/28 - Jacobian-Vector Products|Jacobian-Vector Products]] — JVPs are the primitive operation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/07 - Directional Derivatives|Directional Derivatives]] — directional derivative
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/09 - Jacobian Matrix|Jacobian Matrix]] — Jacobian columns
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/37 - Higher-Order Derivatives|Higher-Order Derivatives]] — higher-order derivatives via Taylor mode
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/34 - Numerical Differentiation|Numerical Differentiation]] — contrast with numerical differentiation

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/31 - Reverse Mode Autodiff|Reverse Mode Autodiff]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
