---
title: "Taylor Series"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Taylor Series

## 1. What is it?

The **Taylor series** of a function $f$ infinitely differentiable at $a$ is the power series $\sum_{k=0}^\infty\dfrac{f^{(k)}(a)}{k!}(x-a)^k$. Truncating after the term of degree $n$ gives the **Taylor polynomial** $T_n(x)$, the polynomial of degree $n$ that best matches $f$ near $a$ (agreeing in value and first $n$ derivatives). The error is the **remainder** $R_n(x)=f(x)-T_n(x)$; Lagrange form: $R_n(x)=\dfrac{f^{(n+1)}(\xi)}{(n+1)!}(x-a)^{n+1}$ for some $\xi$ between $a$ and $x$. With $a=0$ it is the Maclaurin series.

Intuition: complicated smooth functions look like polynomials locally; more derivatives give a better and wider-fitting polynomial.

## 2. Why does it exist?

Taylor expansions are the theoretical engine of numerical analysis and optimization: gradient descent uses the first-order model, Newton's method the second-order model; finite-difference formulas and their error orders come from Taylor remainders; activations are approximated by polynomials (GELU, tanh approximations); stable formulas (`log1p`, `expm1`) use series; Laplace approximations and delta methods in statistics are second-order Taylor expansions.

## 3. When should I use it?

- Deriving optimization methods (GD, Newton) and error bounds.
- Approximating functions (`exp`, `sin`, GELU) cheaply.
- Deriving finite-difference formulas and their accuracy.
- Delta method / Laplace approximation, small-learning-rate analysis.

## 4. How does it work?

**Key Maclaurin series**: $e^x=\sum\frac{x^k}{k!}$; $\sin x=x-\frac{x^3}{3!}+\frac{x^5}{5!}-\dots$; $\cos x=1-\frac{x^2}2+\dots$; $\frac1{1-x}=\sum x^k$ ($|x|<1$); $\ln(1+x)=x-\frac{x^2}2+\frac{x^3}3-\dots$ ($-1<x\le1$); $(1+x)^\alpha=\sum\binom\alpha kx^k$; $\tanh x=x-\frac{x^3}3+\frac{2x^5}{15}-\dots$; $\sigma(x)=\frac12+\frac x4-\frac{x^3}{48}+\dots$.

**Radius of convergence** $R$: the series converges for $|x-a|<R$ (ratio test); it may converge to something other than $f$ (non-analytic functions like $e^{-1/x^2}$ have all derivatives 0 at 0).

**Using the remainder**: to approximate $e^{0.5}$ within $10^{-4}$: $|R_n|\le\frac{e^{0.5}0.5^{n+1}}{(n+1)!}$, so $n=5$ suffices.

**Optimization link**: gradient descent minimizes the linear model plus a proximity term $\tfrac1{2\eta}\|\mathbf{x}-\mathbf{x}_k\|^2$; Newton minimizes the quadratic model.

## 5. Syntax, rules and mathematics

- $T_n(x)=\sum_{k=0}^n\frac{f^{(k)}(a)}{k!}(x-a)^k$; $f(x)=T_n(x)+R_n(x)$.
- Lagrange remainder: $R_n=\frac{f^{(n+1)}(\xi)}{(n+1)!}(x-a)^{n+1}$; integral form also exists.
- $f(x+h)=f(x)+hf'(x)+\frac{h^2}2f''(x)+O(h^3)$.
- Analytic $\iff$ Taylor series converges to $f$ locally.
- Series can be added, multiplied, composed, differentiated and integrated termwise within the radius of convergence.
- $\sigma$'s radius of convergence is $\pi$ (poles at $\pm i\pi$); $\tanh$'s is $\pi/2$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`sp.series(expr, x, a, n)` returns the expansion with an $O(\cdot)$ term; `.removeO()` gives the polynomial. For numerics use `numpy.polynomial` and compare with the exact function.

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from math import factorial

x = sp.symbols('x')
for name, expr in (("exp", sp.exp(x)), ("sin", sp.sin(x)), ("ln(1+x)", sp.log(1 + x)), ("tanh", sp.tanh(x)), ("sigmoid", 1 / (1 + sp.exp(-x)))):
    print(f"{name:>8}:", sp.series(expr, x, 0, 6))

# convergence and error vs degree
def taylor_exp(xv, n): return sum(xv ** k / factorial(k) for k in range(n + 1))
for n in (2, 4, 6, 8):
    print(f"exp(1) degree {n}: error {abs(np.exp(1.0) - taylor_exp(1.0, n)):.2e}")

# Lagrange remainder bound holds
xv, n = 0.5, 5
bound = np.exp(0.5) * xv ** (n + 1) / factorial(n + 1)
print("actual error:", abs(np.exp(xv) - taylor_exp(xv, n)), "<= bound:", bound)

# radius of convergence: ln(1+x) diverges for |x| > 1
for xv in (0.9, 1.5):
    partial = [sum((-1) ** (k + 1) * xv ** k / k for k in range(1, N + 1)) for N in (10, 20, 40)]
    print(f"ln(1+{xv}) partial sums:", np.round(partial, 4), "| true:", round(np.log(1 + xv), 4))

# a non-analytic function: e^{-1/x^2} has the zero Taylor series at 0
fna = sp.exp(-1 / x**2); print("all derivatives at 0 vanish:", [sp.limit(sp.diff(fna, x, k), x, 0) for k in range(4)])

# optimization link: second-order Taylor model gives the Newton step
f = lambda t: np.exp(t) - 2 * t; df = lambda t: np.exp(t) - 2; d2f = lambda t: np.exp(t)
t = 2.0
for _ in range(6): t = t - df(t) / d2f(t)
print("Newton minimum:", t, "| exact ln 2 =", np.log(2))

# GELU tanh approximation and error
from scipy.special import erf
gelu = lambda z: 0.5 * z * (1 + erf(z / np.sqrt(2))); gelu_t = lambda z: 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))
zz = np.linspace(-4, 4, 1001); print("max GELU approximation error:", np.abs(gelu(zz) - gelu_t(zz)).max())

# numerically stable small-argument formulas
print("log(1+1e-18):", np.log(1 + 1e-18), "| log1p:", np.log1p(1e-18), "| expm1(1e-18):", np.expm1(1e-18))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using the series outside its radius of convergence.
- Believing a convergent Taylor series always equals the function (non-analytic counterexamples).
- Truncating too early and trusting the result at large $|x-a|$.
- Forgetting the $1/k!$ factor or alternating signs.
- Treating the Lagrange $\xi$ as known; it provides bounds, not exact values.
- Using Taylor polynomials for extrapolation far from the expansion point.

## 9. Edge cases

- Functions with singularities (e.g. $1/(1+x^2)$ has radius 1 even though it is smooth on $\mathbb{R}$).
- Smooth but non-analytic functions (bump functions) have trivial Taylor series.
- Asymptotic (divergent) series can still give good approximations for small arguments.
- Floating-point: alternating series may suffer cancellation; use Horner's rule and stable reformulations.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/02 - Derivatives|Derivatives]] — derivatives provide the coefficients
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]] — second-order Taylor model uses the Hessian
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/12 - Multivariate Taylor Expansion|Multivariate Taylor Expansion]] — multivariate Taylor expansion
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/01 - Limits and Continuity|Limits and Continuity]] — convergence of series as limits
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/35 - Finite Differences|Finite Differences]] — finite-difference error orders from Taylor
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/49 - Sigmoid and Tanh Derivatives|Sigmoid and Tanh Derivatives]] — series of sigmoid and tanh
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/47 - Gamma and Beta Functions|Gamma and Beta Functions]] — gamma function asymptotics via Stirling series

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/10 - Hessian Matrix|Hessian Matrix]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/12 - Multivariate Taylor Expansion|Multivariate Taylor Expansion]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
