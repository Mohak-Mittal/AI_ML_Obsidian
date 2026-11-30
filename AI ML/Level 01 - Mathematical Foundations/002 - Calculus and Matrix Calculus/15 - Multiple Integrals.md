---
title: "Multiple Integrals"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Multiple Integrals

## 1. What is it?

A **multiple integral** integrates a function of several variables over a region of $\mathbb{R}^n$: $\iint_Rf(x,y)\,dA$ (double), $\iiint_Vf\,dV$ (triple), in general $\int_\Omega f(\mathbf{x})\,d\mathbf{x}$. It is defined as the limit of sums $\sum f(\mathbf{x}_i^*)\Delta V_i$ over finer and finer partitions of the region, and gives volume under a surface, mass, probability, or expected value in several dimensions.

**Fubini's theorem**: for continuous (or absolutely integrable) $f$ on a rectangle, a multiple integral can be computed as an **iterated integral** in any order: $\iint f\,dx\,dy=\int\left(\int f\,dx\right)dy=\int\left(\int f\,dy\right)dx$.

Intuition: integrate one variable at a time, like summing slices of a loaf of bread.

## 2. Why does it exist?

Joint probability distributions, marginalization ($p(x)=\int p(x,y)dy$), expectations $\mathbb{E}[g(\mathbf{X})]$, normalizing multivariate densities, partition functions, evidence integrals and marginal likelihoods are all multiple integrals. They are typically intractable in high dimension, which motivates Monte Carlo, variational and MCMC methods; understanding exact cases (Gaussians) tells you what to approximate.

## 3. When should I use it?

- Joint/marginal/conditional probabilities of continuous vectors.
- Normalization of multivariate densities.
- Expected loss over a continuous data distribution.
- Volumes, masses, moments of inertia; Bayesian evidence $\int p(D|\theta)p(\theta)d\theta$.

## 4. How does it work?

**Iterated integral over a general region**: for $a\le x\le b$, $g_1(x)\le y\le g_2(x)$: $\iint f\,dA=\int_a^b\int_{g_1(x)}^{g_2(x)}f(x,y)\,dy\,dx$. Choosing the order of integration can turn a hard integral into an easy one.

**Example**: $\int_0^1\int_0^xe^{-y^2}\,dy\,dx$ is hard in this order, but swapping gives $\int_0^1\int_y^1e^{-y^2}dx\,dy=\int_0^1(1-y)e^{-y^2}dy$.

**Separable integrands over rectangles**: $\iint f(x)g(y)=\int f\int g$. A product of independent densities integrates to 1.

**Gaussian**: $\int_{\mathbb{R}^n}e^{-\frac12\mathbf{x}^\top\Sigma^{-1}\mathbf{x}}d\mathbf{x}=(2\pi)^{n/2}\sqrt{\det\Sigma}$.

**Curse of dimensionality**: a grid with $m$ points per axis needs $m^n$ evaluations; Monte Carlo error is $O(N^{-1/2})$ regardless of dimension.

## 5. Syntax, rules and mathematics

- Linearity, additivity over disjoint regions.
- Fubini/Tonelli: order can be swapped when $|f|$ is integrable (or $f\ge0$).
- Volume: $\operatorname{vol}(\Omega)=\int_\Omega1\,d\mathbf{x}$.
- Marginalization: $p_X(x)=\int p_{X,Y}(x,y)dy$.
- Expectation: $\mathbb{E}[g]=\int g\,p$; independence $\Rightarrow p=\prod p_i$.
- Change of variables (next notes) introduces $|\det J|$.
- Unit ball volume: $V_n=\frac{\pi^{n/2}}{\Gamma(n/2+1)}$ (peaks at $n=5$ then $\to0$).

**SciPy**: `dblquad`, `tplquad`, `nquad`; `sp.integrate(f, (x,a,b), (y,c,d))`.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.integrate.dblquad(func, a, b, gfun, hfun)` integrates `func(y, x)` (note the argument order: inner variable first). `nquad(func, ranges)` for arbitrary dimension (slow beyond 3-4 dims).

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.integrate import dblquad, nquad

x, y = sp.symbols('x y', positive=True)
print("∫∫_[0,1]^2 x*y dA =", sp.integrate(x * y, (x, 0, 1), (y, 0, 1)))
print("triangle region ∫_0^1∫_0^x (x+y) dy dx =", sp.integrate(x + y, (y, 0, x), (x, 0, 1)))

# swapping the order of integration makes a hard integral easy
val_hard = dblquad(lambda yy, xx: np.exp(-yy**2), 0, 1, lambda xx: 0, lambda xx: xx)[0]
val_swapped = sp.integrate((1 - y) * sp.exp(-y**2), (y, 0, 1))
print("original order (numeric):", val_hard, "| swapped (symbolic):", sp.N(val_swapped))

# Gaussian normalization in 2-D
Sigma = np.array([[2.0, 0.6], [0.6, 1.0]]); Si = np.linalg.inv(Sigma)
dens = lambda yy, xx: np.exp(-0.5 * np.array([xx, yy]) @ Si @ np.array([xx, yy]))
num = dblquad(dens, -10, 10, lambda xx: -10, lambda xx: 10)[0]
print("∫ exp(-x^T Σ^-1 x/2):", num, "| (2π) sqrt(det Σ) =", 2 * np.pi * np.sqrt(np.linalg.det(Sigma)))

# marginalization: integrate the joint over y to get the marginal of x (should be N(0, 2))
from scipy.integrate import quad
joint = lambda xx, yy: dens(yy, xx) / (2 * np.pi * np.sqrt(np.linalg.det(Sigma)))
x0 = 1.0; marg = quad(lambda yy: joint(x0, yy), -np.inf, np.inf)[0]
print("marginal density at x=1:", marg, "| N(0,2) pdf:", np.exp(-x0**2 / 4) / np.sqrt(4 * np.pi))

# curse of dimensionality: grid cost and Monte Carlo accuracy
for d in (2, 5, 10, 20): print(f"d={d:>2}: grid with 20 points/axis needs {20**d:.1e} evaluations")
rng = np.random.default_rng(0)
for N in (10**3, 10**5, 10**7):
    pts = rng.uniform(size=(N, 3)); est = np.prod(np.sin(pts * np.pi / 2), axis=1).mean()
    print(f"N={N:.0e}: MC integral {est:.5f} (exact {(2 / np.pi) ** 3:.5f})")

# volume of the unit ball across dimension
from scipy.special import gamma
V = lambda n: np.pi ** (n / 2) / gamma(n / 2 + 1)
print("unit ball volumes:", {n: round(V(n), 4) for n in (1, 2, 3, 5, 10, 20)})

# independence factorizes the integral
f1, f2 = lambda t: np.exp(-t), lambda t: 1 / (1 + t**2)
print("product integral:", round(dblquad(lambda yy, xx: f1(xx) * f2(yy), 0, 5, lambda xx: 0, lambda xx: 5)[0], 6), "| product of integrals:", round(quad(f1, 0, 5)[0] * quad(f2, 0, 5)[0], 6))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Mixing up the argument order of `dblquad` (inner variable first).
- Setting limits incorrectly for non-rectangular regions (dependent bounds).
- Swapping integration order without swapping the limits properly.
- Assuming Fubini applies when the integrand is not absolutely integrable.
- Using grid quadrature in high dimensions.
- Forgetting the normalization constant of multivariate densities.

## 9. Edge cases

- Tonelli: nonnegative integrands can always be swapped (value may be $\infty$).
- Non-absolutely integrable functions can give different iterated integrals.
- Sets of measure zero (boundaries) do not affect the integral.
- High-dimensional probability mass concentrates in thin shells; uniform grid/rejection sampling fails.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/13 - Integrals|Integrals]] — single-variable integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/16 - Change of Variables|Change of Variables]] — change of variables for multiple integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/14 - Definite and Improper Integrals|Definite and Improper Integrals]] — infinite domains for joint densities
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/47 - Gamma and Beta Functions|Gamma and Beta Functions]] — Gaussian integrals and the gamma function
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — Monte Carlo estimation of high-dimensional integrals
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/31 - Trace|Trace]] — determinant and covariance appear in Gaussian normalizers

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/14 - Definite and Improper Integrals|Definite and Improper Integrals]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/16 - Change of Variables|Change of Variables]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
