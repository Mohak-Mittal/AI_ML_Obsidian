---
title: "Fundamental Theorem of Calculus"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Fundamental Theorem of Calculus

## 1. What is it?

The **Fundamental Theorem of Calculus (FTC)** links differentiation and integration in two parts.

**Part 1**: if $f$ is continuous on $[a,b]$ and $F(x)=\int_a^xf(t)\,dt$, then $F'(x)=f(x)$ (the integral of a rate, viewed as a function of its upper limit, differentiates back to the rate).

**Part 2**: if $F'=f$ on $[a,b]$ then $\int_a^bf(x)\,dx=F(b)-F(a)$ (total change equals the integral of the rate of change).

Intuition: accumulating a rate gives the total; the rate of accumulation is the original rate. Derivatives and integrals are inverse operations.

## 2. Why does it exist?

FTC is why we can compute areas with antiderivatives rather than infinite sums, and it generalizes to the gradient theorem ($\int_C\nabla f\cdot d\mathbf{r}=f(\text{end})-f(\text{start})$), Stokes/divergence theorems, and probability: the CDF is the integral of the PDF and the PDF is its derivative, $p=F'$. It also drives the Leibniz rule, sensitivity of integrals to their limits, and continuous-time models such as neural ODEs.

## 3. When should I use it?

- Computing definite integrals exactly.
- Relating PDF and CDF: $P(a<X\le b)=F(b)-F(a)$.
- Differentiating integrals with variable limits (e.g. $\frac{d}{dx}\int_0^{x^2}e^{-t^2}dt$).
- Continuous-time dynamics: $\mathbf{x}(T)=\mathbf{x}(0)+\int_0^Tf(\mathbf{x},t)dt$ (neural ODEs).

## 4. How does it work?

**Part 1 with chain rule**: $\frac{d}{dx}\int_0^{g(x)}f(t)dt=f(g(x))g'(x)$. Example: $\frac{d}{dx}\int_0^{x^2}e^{-t^2}dt=2xe^{-x^4}$.

**Part 2 computation**: $\int_0^{\pi}\sin x\,dx=[-\cos x]_0^\pi=2$.

**Proof idea (Part 1)**: $\frac{F(x+h)-F(x)}h=\frac1h\int_x^{x+h}f(t)dt\to f(x)$ by continuity (mean value theorem for integrals).

**Gradient theorem**: for a conservative field $\nabla f$, line integrals depend only on endpoints, so $\oint\nabla f\cdot d\mathbf{r}=0$.

**Neural ODE view**: residual networks $\mathbf{h}_{k+1}=\mathbf{h}_k+\epsilon f(\mathbf{h}_k)$ are Euler discretizations of $\mathbf{h}(T)=\mathbf{h}(0)+\int_0^Tf(\mathbf{h}(t))dt$.

**Probability**: $F(x)=\int_{-\infty}^xp(t)dt\Rightarrow p=F'$; $F^{-1}$ gives the quantile function used for inverse-transform sampling.

## 5. Syntax, rules and mathematics

- Part 1: $\frac d{dx}\int_a^xf=f(x)$; with variable limits: $\frac d{dx}\int_{u(x)}^{v(x)}f(t)dt=f(v)v'-f(u)u'$.
- Part 2: $\int_a^bF'=F(b)-F(a)$ ($F'$ integrable).
- Net change theorem: $\int_a^bf'=f(b)-f(a)$.
- Mean value theorem for integrals: $\int_a^bf=f(c)(b-a)$.
- Integration by parts follows from FTC + product rule.
- Generalization: $\int_\Omega d\omega=\int_{\partial\Omega}\omega$ (Stokes).

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Nothing to tune; verify numerically by differentiating a quadrature (`quad`) with finite differences or compare symbolic `sp.diff(sp.integrate(...))`.

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy import stats

t, x = sp.symbols('t x', positive=True)
F = sp.integrate(sp.sin(t) ** 2, (t, 0, x))
print("F(x) = ∫_0^x sin²t dt =", sp.simplify(F), "| F'(x) =", sp.simplify(sp.diff(F, x)), "(= sin² x)")
print("Part 2: ∫_0^π sin = ", sp.integrate(sp.sin(t), (t, 0, sp.pi)))

# Part 1 with variable upper limit: d/dx ∫_0^{x²} e^{-t²} dt = 2x e^{-x⁴}
G = lambda xv: quad(lambda s: np.exp(-s**2), 0, xv**2)[0]
xv, h = 0.9, 1e-5
print("numeric derivative:", (G(xv + h) - G(xv - h)) / (2 * h), "| formula 2x e^{-x^4}:", 2 * xv * np.exp(-xv**4))

# variable lower and upper limits
H = lambda xv: quad(np.cos, xv**2, np.exp(xv))[0]
d_formula = np.cos(np.exp(xv)) * np.exp(xv) - np.cos(xv**2) * 2 * xv
print("two variable limits:", (H(xv + h) - H(xv - h)) / (2 * h), "|", d_formula)

# PDF and CDF are related by FTC
xs = np.linspace(-3, 3, 7); cdf = lambda v: quad(stats.norm.pdf, -np.inf, v)[0]
print("CDF from integrating the pdf:", np.allclose([cdf(v) for v in xs], stats.norm.cdf(xs)))
print("pdf from differentiating the CDF:", np.allclose([(stats.norm.cdf(v + h) - stats.norm.cdf(v - h)) / (2 * h) for v in xs], stats.norm.pdf(xs), atol=1e-8))

# inverse-transform sampling uses the quantile function
rng = np.random.default_rng(0); u = rng.uniform(size=100000)
samples = -np.log(1 - u) / 2.0                          # Exp(rate=2) via F^-1
print("sample mean:", samples.mean().round(4), "(theory 0.5)")

# gradient theorem: line integral of grad f depends only on endpoints
f = lambda p: p[0] ** 2 * p[1] + np.sin(p[1]); gradf = lambda p: np.array([2 * p[0] * p[1], p[0] ** 2 + np.cos(p[1])])
path = lambda s: np.array([s, s**3 + np.sin(2 * s)]); dpath = lambda s: np.array([1.0, 3 * s**2 + 2 * np.cos(2 * s)])
line = quad(lambda s: gradf(path(s)) @ dpath(s), 0, 1.5)[0]
print("line integral:", line, "| f(end) - f(start):", f(path(1.5)) - f(path(0)))

# residual network as an Euler discretization of the integral/ODE
fx = lambda hh: -hh + np.sin(hh)
for steps in (10, 100, 1000):
    hh = 1.0
    for _ in range(steps): hh = hh + (2.0 / steps) * fx(hh)
    print(f"{steps:>4} residual steps: h(2) = {hh:.6f}")
print("solve_ivp reference:", solve_ivp(lambda tt, y_: fx(y_), [0, 2], [1.0], rtol=1e-10, atol=1e-12).y[0, -1].round(6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting the chain-rule factor $g'(x)$ when the upper limit is a function.
- Using FTC on functions with discontinuities or singularities inside the interval.
- Swapping $F(b)-F(a)$ order (sign error).
- Assuming an antiderivative must be elementary.
- Differentiating $\int_a^bf(x,t)dt$ without the Leibniz rule when $f$ depends on the variable.

## 9. Edge cases

- If $f$ is only integrable (not continuous), $F$ is continuous but may fail to be differentiable at some points.
- Antiderivative of a function with a jump is continuous with a corner.
- Improper integrals require limits before applying FTC.
- The theorem fails for functions like $1/x^2$ on $[-1,1]$ (singularity at 0).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/02 - Derivatives|Derivatives]] — derivatives
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/13 - Integrals|Integrals]] — integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/14 - Definite and Improper Integrals|Definite and Improper Integrals]] — definite and improper integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/40 - Leibniz Integral Rule|Leibniz Integral Rule]] — Leibniz integral rule extends part 1
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/18 - Differential Equations Basics|Differential Equations Basics]] — differential equations are solved via FTC
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/19 - Ordinary Differential Equations|Ordinary Differential Equations]] — ordinary differential equations as integrals of rates
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/31 - Trace|Trace]] — trace and integrals as sums of local contributions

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/16 - Change of Variables|Change of Variables]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/18 - Differential Equations Basics|Differential Equations Basics]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
