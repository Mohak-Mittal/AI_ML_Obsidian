---
title: "Derivatives"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Derivatives

## 1. What is it?

The **derivative** of a function $f$ at a point $a$ is the instantaneous rate of change: $f'(a)=\lim_{h\to0}\dfrac{f(a+h)-f(a)}{h}$, when the limit exists. Geometrically it is the slope of the tangent line to the graph at $a$. Analytically it is the best **linear approximation**: $f(a+h)=f(a)+f'(a)h+o(h)$.

Notations: $f'(x)$, $\dfrac{df}{dx}$, $\dot f$, $Df$. The differential $df=f'(x)\,dx$.

Intuition: zoom in far enough on a smooth curve and it looks like a straight line; the derivative is that line's slope.

## 2. Why does it exist?

Learning is derivative-driven: gradient descent moves parameters opposite to the derivative of the loss. Derivatives measure sensitivity (how much does output change if input moves), define critical points ($f'=0$), classify them (via second derivatives), and underpin backpropagation, optimization theory, probability densities ($f=F'$) and physical laws expressed as ODEs.

## 3. When should I use it?

- Training any model by gradient-based optimization.
- Sensitivity analysis and feature attribution (saliency = gradient of output w.r.t. input).
- Finding minima/maxima: $f'(x)=0$.
- Linearizing nonlinear models locally (Taylor, Newton's method).

## 4. How does it work?

**From the definition**: $f(x)=x^2$: $\frac{(x+h)^2-x^2}{h}=\frac{2xh+h^2}{h}=2x+h\to2x$.

**Tangent line** at $a$: $y=f(a)+f'(a)(x-a)$. **Newton's method** solves $f(x)=0$ by repeatedly following tangent lines: $x_{k+1}=x_k-f(x_k)/f'(x_k)$.

**Differentiability**: $f$ is differentiable at $a$ if the limit exists; this requires continuity and the absence of corners, cusps and vertical tangents. Examples: $|x|$ has a corner at 0; $x^{1/3}$ has a vertical tangent at 0.

**Interpretations**: velocity (derivative of position), marginal cost, slope of the loss surface, sensitivity $\partial\text{output}/\partial\text{input}$.

**Monotonicity & extrema**: $f'>0$ increasing; $f'<0$ decreasing; local extrema occur where $f'=0$ (or does not exist); $f''>0$ minimum, $f''<0$ maximum.

## 5. Syntax, rules and mathematics

- Linearity: $(af+bg)'=af'+bg'$.
- $f$ differentiable at $a\Rightarrow$ continuous at $a$.
- Mean value theorem: $\exists c\in(a,b)$: $f'(c)=\frac{f(b)-f(a)}{b-a}$.
- Rolle: $f(a)=f(b)\Rightarrow\exists c: f'(c)=0$.
- Fermat: a local extremum at an interior point implies $f'=0$ there.
- Common derivatives: $(x^n)'=nx^{n-1}$, $(e^x)'=e^x$, $(\ln x)'=1/x$, $(\sin x)'=\cos x$, $(\cos x)'=-\sin x$, $(a^x)'=a^x\ln a$.
- Linear approximation error: $|f(a+h)-f(a)-f'(a)h|\le\tfrac12\sup|f''|h^2$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

No parameters for the derivative itself. In numerical work the step size $h$ is a hyperparameter (see Finite Differences); in symbolic work use `sp.diff(expr, x, n)` for the $n$-th derivative.

## 7. My practical examples

```python
import numpy as np
import sympy as sp

x = sp.symbols('x')
f = x**3 * sp.sin(x)
print("symbolic derivative:", sp.diff(f, x))

# definition: difference quotient converges to f'(a)
fn = lambda t: t**2; a = 3.0
for h in (1e-1, 1e-3, 1e-5):
    print(f"h={h:.0e}: (f(a+h)-f(a))/h = {(fn(a + h) - fn(a)) / h:.6f}   (exact 6)")

# the derivative is the best linear approximation: error is O(h^2)
g = np.exp
for h in (1e-1, 1e-2, 1e-3):
    lin = g(1.0) + g(1.0) * h; print(f"h={h:.0e}: linearization error {abs(g(1.0 + h) - lin):.2e}")

# Newton's method
def newton(f, df, x0, iters=10):
    xk = x0
    for _ in range(iters): xk = xk - f(xk) / df(xk)
    return xk
print("sqrt(2) via Newton:", newton(lambda t: t**2 - 2, lambda t: 2 * t, 1.0))

# corners and cusps
absf = lambda t: np.abs(t); h = 1e-6
print("|x| at 0: right slope", (absf(h) - absf(0)) / h, "left slope", (absf(0) - absf(-h)) / h)
cube_root = lambda t: np.cbrt(t); print("x^(1/3) slope near 0 explodes:", (cube_root(1e-9) - cube_root(0)) / 1e-9)

# critical points and classification
fx = x**3 - 3 * x
crit = sp.solve(sp.diff(fx, x), x)
for c in crit: print("critical point", c, "-> f'' =", sp.diff(fx, x, 2).subs(x, c), "(", "min" if sp.diff(fx, x, 2).subs(x, c) > 0 else "max", ")")

# mean value theorem check
fm = lambda t: t**3; aa, bb = 0.0, 2.0; c = np.sqrt((fm(bb) - fm(aa)) / (bb - aa) / 3)
print("MVT point c =", c, "| f'(c) =", 3 * c**2, "= average slope", (fm(bb) - fm(aa)) / (bb - aa))

# gradient descent on a 1-D loss
loss = lambda w: (w - 3) ** 2; dloss = lambda w: 2 * (w - 3); w = 0.0
for _ in range(50): w -= 0.1 * dloss(w)
print("GD minimum near:", round(w, 6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Confusing $f'(a)$ (a number) with $f'(x)$ (a function).
- Forgetting the chain rule when differentiating compositions.
- Believing $f'(a)=0$ always indicates an extremum (it may be a saddle/inflection: $x^3$ at 0).
- Assuming continuous functions are differentiable.
- Using a too-small $h$ in numerical derivatives (rounding error) or too large (truncation error).
- Mixing up the derivative of $a^x$ with that of $x^a$.

## 9. Edge cases

- Derivative may exist at a point but not be continuous (e.g. $x^2\sin(1/x)$).
- $\tanh$, sigmoid derivatives vanish in saturation, leading to vanishing gradients.
- Non-differentiable points (ReLU at 0): frameworks pick a subgradient (usually 0).
- Weierstrass function: continuous everywhere, differentiable nowhere.
- At boundaries only one-sided derivatives exist.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/01 - Limits and Continuity|Limits and Continuity]] — defined through limits
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/03 - Differentiation Rules|Differentiation Rules]] — rules for computing derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/06 - Partial Derivatives|Partial Derivatives]] — partial derivatives for several variables
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — the gradient generalizes the derivative
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]] — Taylor series use higher derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/17 - Fundamental Theorem of Calculus|Fundamental Theorem of Calculus]] — fundamental theorem links derivatives and integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/34 - Numerical Differentiation|Numerical Differentiation]] — numerical approximation of derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — stochastic gradients drive training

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/01 - Limits and Continuity|Limits and Continuity]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/03 - Differentiation Rules|Differentiation Rules]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
