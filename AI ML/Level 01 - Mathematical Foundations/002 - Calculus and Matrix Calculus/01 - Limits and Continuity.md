---
title: "Limits and Continuity"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Limits and Continuity

## 1. What is it?

A **limit** describes the value a function approaches as its input approaches a point: $\lim_{x\to a}f(x)=L$ means $f(x)$ can be made arbitrarily close to $L$ by taking $x$ sufficiently close to $a$ (but not necessarily equal to $a$). Formally (the $\varepsilon$-$\delta$ definition): for every $\varepsilon>0$ there exists $\delta>0$ such that $0<|x-a|<\delta\Rightarrow|f(x)-L|<\varepsilon$.

A function $f$ is **continuous** at $a$ if $\lim_{x\to a}f(x)=f(a)$: the limit exists, the function is defined there, and the two agree. Intuition: you can draw the graph without lifting the pen.

Limits also exist at infinity ($\lim_{x\to\infty}f(x)$), can be one-sided ($x\to a^\pm$), and can be infinite (vertical asymptotes).

## 2. Why does it exist?

Everything in calculus is built on limits: the derivative is a limit of difference quotients, the integral a limit of sums, an infinite series a limit of partial sums. In ML, convergence of gradient descent, of training loss, of estimators (consistency), and of sequences of parameters are all limit statements. Continuity is the minimal regularity needed for optimizers to behave and for the extreme value theorem (a continuous function on a compact set attains its minimum).

## 3. When should I use it?

- Defining derivatives, integrals, and series convergence.
- Reasoning about asymptotic behaviour (activation saturation: $\sigma(x)\to1$ as $x\to\infty$).
- Checking continuity of loss functions and activations (ReLU is continuous but not differentiable at 0; step functions are discontinuous).
- Understanding convergence of iterative algorithms ($\lim_{k\to\infty}\mathbf{x}_k=\mathbf{x}^*$).

## 4. How does it work?

**Evaluating limits**: (1) direct substitution when $f$ is continuous; (2) factor/cancel for $0/0$ forms: $\lim_{x\to2}\frac{x^2-4}{x-2}=\lim(x+2)=4$; (3) rationalize; (4) use known limits: $\lim_{x\to0}\frac{\sin x}{x}=1$, $\lim_{n\to\infty}(1+\frac1n)^n=e$, $\lim_{x\to0}\frac{e^x-1}{x}=1$; (5) **L'Hôpital's rule**: for $0/0$ or $\infty/\infty$, $\lim\frac{f}{g}=\lim\frac{f'}{g'}$ if the latter exists; (6) squeeze theorem.

**Dominant-term rule at infinity** for rational functions: compare the highest powers.

**Types of discontinuity**: removable (limit exists, value missing/wrong), jump (one-sided limits differ), infinite (blows up), oscillating ($\sin(1/x)$ at 0).

**Uniform vs pointwise convergence** matters for sequences of functions (e.g. neural networks as width $\to\infty$).

## 5. Syntax, rules and mathematics

- Limit laws: $\lim(f\pm g)=\lim f\pm\lim g$; $\lim(fg)=\lim f\cdot\lim g$; $\lim\frac fg=\frac{\lim f}{\lim g}$ if $\lim g\neq0$; $\lim f(g(x))=f(\lim g)$ if $f$ continuous.
- Continuity is preserved by sums, products, quotients (nonzero denominator) and compositions.
- Intermediate value theorem: continuous $f$ on $[a,b]$ takes every value between $f(a)$ and $f(b)$.
- Extreme value theorem: continuous $f$ on $[a,b]$ attains max and min.
- Differentiable $\Rightarrow$ continuous; the converse fails ($|x|$ at 0).
- Sequential limits: $x_n\to L$ iff $\forall\varepsilon\ \exists N: n>N\Rightarrow|x_n-L|<\varepsilon$.
- Lipschitz continuity $|f(x)-f(y)|\le L|x-y|$ is a quantitative, uniform strengthening.

**SymPy**: `sp.limit(expr, x, a, dir='+')`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`sp.limit(expr, symbol, point, dir='+'|'-'|'+-')`; use `sp.oo` for infinity. Numerically approximate limits by evaluating at $a\pm h$ for shrinking $h$, but beware of cancellation (see Numerical Differentiation).

## 7. My practical examples

```python
import numpy as np
import sympy as sp

x = sp.symbols('x')
print("limit (x^2-4)/(x-2) at 2:", sp.limit((x**2 - 4) / (x - 2), x, 2))
print("sin(x)/x at 0:", sp.limit(sp.sin(x) / x, x, 0), "| (1+1/n)^n at inf:", sp.limit((1 + 1 / x) ** x, x, sp.oo))
print("one-sided limits of 1/x at 0:", sp.limit(1 / x, x, 0, '+'), sp.limit(1 / x, x, 0, '-'))
print("L'Hopital  (e^x-1-x)/x^2 at 0:", sp.limit((sp.exp(x) - 1 - x) / x**2, x, 0))

# sigmoid saturates
sig = lambda z: 1 / (1 + np.exp(-z))
print("sigmoid at ±30:", sig(-30.0), sig(30.0))

# epsilon-delta numerically: find delta for f(x)=x^2 at a=2, L=4
f = lambda t: t ** 2
for eps in (1e-1, 1e-2, 1e-3):
    delta = 1.0
    while abs(f(2 + delta) - 4) >= eps or abs(f(2 - delta) - 4) >= eps: delta /= 2
    print(f"eps={eps}: delta ~ {delta:.2e}")

# a removable discontinuity vs a jump
g = lambda t: np.where(t == 1, 0.0, (t**2 - 1) / (t - 1))
print("removable: values near 1:", g(np.array([0.999, 1.001])), "(limit 2, value at 1 is 0)")
step = lambda t: np.where(t >= 0, 1.0, 0.0); print("jump: left/right:", step(-1e-9), step(1e-9))

# oscillating: sin(1/x) has no limit at 0
xs = np.array([1 / (np.pi / 2 + 2 * np.pi * k) for k in range(5)]); xs2 = np.array([1 / (3 * np.pi / 2 + 2 * np.pi * k) for k in range(5)])
print("sin(1/x) along two sequences to 0:", np.sin(1 / xs).round(2), np.sin(1 / xs2).round(2))

# intermediate value theorem -> bisection finds a root
def bisect(f, a, b, tol=1e-12):
    while b - a > tol:
        m = (a + b) / 2; a, b = (m, b) if f(a) * f(m) > 0 else (a, m)
    return (a + b) / 2
print("root of x^3 - x - 2:", round(bisect(lambda t: t**3 - t - 2, 1, 2), 10))

# differentiable implies continuous, not conversely: |x| has no derivative at 0
h = 1e-8; print("one-sided slopes of |x| at 0:", (abs(h) - 0) / h, (abs(-h) - 0) / (-h))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Plugging in the point for $0/0$ forms and giving up (simplify first).
- Thinking the limit must equal the function value (that is continuity, a separate property).
- Applying L'Hôpital when the form is not $0/0$ or $\infty/\infty$.
- Forgetting to check one-sided limits for piecewise functions.
- Confusing "the limit is $\infty$" (unbounded growth) with "the limit exists".
- Treating numerical evaluation at a tiny $h$ as exact (floating-point error).

## 9. Edge cases

- Limits can exist at points outside the domain (removable singularities).
- Oscillating functions (e.g. $\sin(1/x)$) have no limit at 0 though they are bounded.
- $\lim_{x\to\infty}f(x)=0$ does not imply $\lim f'(x)=0$.
- In several variables a limit must be the same along *every* path: $\frac{xy}{x^2+y^2}$ has no limit at the origin.
- ReLU is continuous but its derivative has a jump at 0; the step activation is discontinuous.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/02 - Derivatives|Derivatives]] — the derivative is a limit of difference quotients
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/14 - Definite and Improper Integrals|Definite and Improper Integrals]] — improper integrals are limits
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/44 - Smoothness and Lipschitz Continuity|Smoothness and Lipschitz Continuity]] — Lipschitz continuity is a quantitative form of continuity
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]] — Taylor series converge as limits
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/34 - Numerical Differentiation|Numerical Differentiation]] — numerical limits and their pitfalls
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/45 - Convex Functions and Derivatives|Convex Functions and Derivatives]] — convexity and continuity of derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/49 - Sigmoid and Tanh Derivatives|Sigmoid and Tanh Derivatives]] — sigmoid and tanh saturate at their limits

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

- **Previous concept:** — (first concept in this topic)
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/02 - Derivatives|Derivatives]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
