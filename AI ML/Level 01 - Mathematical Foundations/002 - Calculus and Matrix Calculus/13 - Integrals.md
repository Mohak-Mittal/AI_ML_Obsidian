---
title: "Integrals"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Integrals

## 1. What is it?

The **integral** accumulates a quantity. The **indefinite integral** (antiderivative) $\int f(x)\,dx=F(x)+C$ is any function with $F'=f$. The **definite integral** $\int_a^bf(x)\,dx$ is the signed area under the graph of $f$ between $a$ and $b$, defined as the limit of Riemann sums $\lim_{n\to\infty}\sum_{i=1}^nf(x_i^*)\Delta x$ as the partition becomes finer.

Intuition: slice the region into thin rectangles, add up their areas, and let the slices become infinitely thin. Integration is the "undo" of differentiation (Fundamental Theorem of Calculus).

## 2. Why does it exist?

Integrals compute totals from rates: probabilities from densities ($P(a<X<b)=\int_a^bp(x)dx$), expectations ($\mathbb{E}[g(X)]=\int g(x)p(x)dx$), normalizing constants, marginals ($p(x)=\int p(x,z)dz$), areas under ROC curves, losses over continuous distributions (KL divergence, cross-entropy), and solutions of differential equations. Most intractable integrals in ML (posteriors, evidence) motivate Monte Carlo and variational inference.

## 3. When should I use it?

- Probability and expectations of continuous variables.
- Normalization constants and marginalization.
- Accumulating rates (physics, cumulative distribution functions).
- Area/AUC computations and numerical quadrature.

## 4. How does it work?

**Basic antiderivatives**: $\int x^ndx=\frac{x^{n+1}}{n+1}+C$ ($n\ne-1$); $\int\frac1xdx=\ln|x|+C$; $\int e^xdx=e^x+C$; $\int\sin x\,dx=-\cos x+C$; $\int\cos x\,dx=\sin x+C$; $\int\frac1{1+x^2}dx=\arctan x+C$.

**Techniques**: *substitution* (reverse chain rule): $\int f(g(x))g'(x)dx=\int f(u)du$; *integration by parts* (reverse product rule): $\int u\,dv=uv-\int v\,du$; *partial fractions* for rational functions; trigonometric substitution; completing the square.

**Examples**: $\int2xe^{x^2}dx=e^{x^2}+C$ ($u=x^2$). $\int xe^xdx=xe^x-e^x+C$ (parts with $u=x$, $dv=e^xdx$).

**Gaussian integral**: $\int_{-\infty}^\infty e^{-x^2}dx=\sqrt\pi$ has no elementary antiderivative but is evaluated via polar coordinates; it fixes the normalization of the normal distribution.

**Numerical integration (quadrature)**: trapezoid, Simpson, Gauss-Legendre, adaptive methods; Monte Carlo for high dimensions.

## 5. Syntax, rules and mathematics

- Linearity: $\int(af+bg)=a\int f+b\int g$.
- Additivity: $\int_a^c=\int_a^b+\int_b^c$; reversing limits flips the sign.
- Monotonicity: $f\le g\Rightarrow\int f\le\int g$; $|\int f|\le\int|f|$.
- Mean value: $\int_a^bf=f(c)(b-a)$ for some $c$ (continuous $f$).
- Substitution (definite): $\int_a^bf(g(x))g'(x)dx=\int_{g(a)}^{g(b)}f(u)du$.
- Parts: $\int_a^bu\,v'=[uv]_a^b-\int_a^bu'v$.
- Quadrature error: trapezoid $O(h^2)$, Simpson $O(h^4)$, Gauss-Legendre exponentially fast for smooth $f$.

**SciPy/SymPy**: `sp.integrate`, `scipy.integrate.quad`, `np.trapezoid`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.integrate.quad(f, a, b, epsabs=1.49e-8, epsrel=1.49e-8)` returns `(value, error_estimate)`. `sp.integrate(expr, (x, a, b))` is symbolic. `np.trapezoid(y, x)` integrates sampled data.

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.integrate import quad, simpson

x = sp.symbols('x')
print("∫ x e^x dx          =", sp.integrate(x * sp.exp(x), x))
print("∫ 2x e^{x^2} dx     =", sp.integrate(2 * x * sp.exp(x**2), x))
print("∫ 1/(1+x^2) dx      =", sp.integrate(1 / (1 + x**2), x))
print("∫_{-inf}^{inf} e^{-x^2} =", sp.integrate(sp.exp(-x**2), (x, -sp.oo, sp.oo)))

# Riemann sums converge to the integral
f = lambda t: np.sin(t) ** 2
exact = np.pi / 2
for n in (10, 100, 1000):
    xs = np.linspace(0, np.pi, n + 1); left = np.sum(f(xs[:-1]) * np.diff(xs)); mid = np.sum(f((xs[:-1] + xs[1:]) / 2) * np.diff(xs))
    print(f"n={n:>4}: left-Riemann error {abs(left - exact):.2e}, midpoint error {abs(mid - exact):.2e}")

# order of accuracy of quadrature rules on a smooth function
g = np.exp; true = np.e - 1
for n in (8, 16, 32):
    xs = np.linspace(0, 1, n + 1)
    print(f"n={n:>2}: trapezoid {abs(np.trapezoid(g(xs), xs) - true):.2e} | Simpson {abs(simpson(g(xs), x=xs) - true):.2e}")
val, err = quad(g, 0, 1); print("quad:", val, "| est. error:", err)

# probability from a density: P(-1 < Z < 1) and normalization
pdf = lambda z: np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)
print("∫ pdf =", quad(pdf, -np.inf, np.inf)[0], "| P(|Z|<1) =", quad(pdf, -1, 1)[0])

# expectation and variance as integrals
mean = quad(lambda z: z * pdf(z), -np.inf, np.inf)[0]; var = quad(lambda z: z**2 * pdf(z), -np.inf, np.inf)[0]
print("mean:", round(mean, 10), "| variance:", round(var, 10))

# integration by parts check numerically: ∫_0^1 x e^x dx = [x e^x - e^x]_0^1 = 1
print("by parts:", quad(lambda t: t * np.exp(t), 0, 1)[0])

# Monte Carlo integration in 10 dimensions: volume of unit ball (exact pi^5/120)
rng = np.random.default_rng(0); pts = rng.uniform(-1, 1, size=(2_000_000, 10))
print("MC volume of 10-ball:", (np.sum(pts ** 2, axis=1) <= 1).mean() * 2 ** 10, "| exact:", np.pi ** 5 / 120)

# AUC as an integral of the ROC curve
from sklearn.metrics import roc_curve, roc_auc_score
yt = rng.integers(0, 2, 500); sc = yt + rng.normal(size=500)
fpr, tpr, _ = roc_curve(yt, sc); print("trapezoid AUC:", np.trapezoid(tpr, fpr).round(5), "| sklearn:", round(roc_auc_score(yt, sc), 5))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting the constant $C$ in indefinite integrals.
- Forgetting the Jacobian factor $g'(x)$ when substituting, or not changing limits in definite integrals.
- Sign errors from reversing limits.
- Assuming every integral has an elementary closed form.
- Using grids too coarse for peaked integrands in numerical quadrature.
- Mixing signed area with total (unsigned) area.

## 9. Edge cases

- Integrals can be negative (signed area).
- Improper integrals need limits (see next note).
- Discontinuities: Riemann integral exists if the function is bounded with finitely many discontinuities; Lebesgue integral handles more.
- In high dimensions grid quadrature fails ($n^d$ points); use Monte Carlo/quasi-Monte Carlo.
- Oscillatory integrands need specialized methods.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/14 - Definite and Improper Integrals|Definite and Improper Integrals]] — definite and improper integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/15 - Multiple Integrals|Multiple Integrals]] — multiple integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/16 - Change of Variables|Change of Variables]] — change of variables
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/17 - Fundamental Theorem of Calculus|Fundamental Theorem of Calculus]] — the fundamental theorem connects derivatives and integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/18 - Differential Equations Basics|Differential Equations Basics]] — differential equations are solved by integration
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/47 - Gamma and Beta Functions|Gamma and Beta Functions]] — gamma and beta functions are integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — Monte Carlo and stochastic estimation of integrals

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/12 - Multivariate Taylor Expansion|Multivariate Taylor Expansion]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/14 - Definite and Improper Integrals|Definite and Improper Integrals]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
