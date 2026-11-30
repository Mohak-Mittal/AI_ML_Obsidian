---
title: "Definite and Improper Integrals"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Definite and Improper Integrals

## 1. What is it?

The **definite integral** $\int_a^bf(x)dx$ is the signed area under $f$ on a finite interval, evaluated by the Fundamental Theorem: $\int_a^bf=F(b)-F(a)$ for an antiderivative $F$. An **improper integral** extends the idea to infinite intervals ($\int_a^\infty f=\lim_{R\to\infty}\int_a^Rf$) or to integrands that blow up at a point ($\int_0^1\frac{dx}{\sqrt x}=\lim_{\epsilon\to0^+}\int_\epsilon^1\frac{dx}{\sqrt x}$). The integral **converges** if the limit exists and is finite, otherwise it **diverges**.

Intuition: even an unbounded region can have finite area if the function decays fast enough.

## 2. Why does it exist?

Probability densities live on infinite domains: normalization $\int_{-\infty}^\infty p(x)dx=1$, moments $\int x^kp(x)dx$ (which may diverge, e.g. Cauchy), Laplace and Fourier transforms, the Gamma function, expected values of heavy-tailed variables, and tail bounds. Convergence criteria decide whether expectations (and thus losses) exist.

## 3. When should I use it?

- Probability normalization and moments on $\mathbb{R}$ or $[0,\infty)$.
- Checking whether means/variances exist (heavy tails).
- Laplace/Fourier/Mellin transforms.
- Integrals with singular endpoints (e.g. $\int_0^1\ln x\,dx$).

## 4. How does it work?

**$p$-test**: $\int_1^\infty x^{-p}dx$ converges iff $p>1$; $\int_0^1x^{-p}dx$ converges iff $p<1$. So $\int_1^\infty\frac{dx}x$ diverges (logarithmically) but $\int_1^\infty\frac{dx}{x^2}=1$.

**Comparison test**: if $0\le f\le g$ and $\int g$ converges then $\int f$ converges; if $\int f$ diverges then $\int g$ diverges.

**Absolute convergence** implies convergence; conditional convergence (e.g. $\int_0^\infty\frac{\sin x}xdx=\frac\pi2$) can occur.

**Cauchy distribution** $p(x)=\frac1{\pi(1+x^2)}$: normalized, but $\mathbb{E}|X|=\int\frac{|x|}{\pi(1+x^2)}dx$ diverges: no mean, no variance, sample averages do not converge.

**Principal value**: $\operatorname{PV}\int_{-\infty}^\infty x\,p(x)dx$ symmetric limit may exist where the ordinary improper integral does not.

## 5. Syntax, rules and mathematics

- $\int_a^bf=F(b)-F(a)$ (FTC part 2).
- $\int_a^\infty f=\lim_{R\to\infty}\int_a^Rf$; for doubly infinite integrals take both limits independently.
- $p$-test as above; exponential decay $\int_0^\infty e^{-ax}dx=1/a$.
- $\int_0^\infty x^{s-1}e^{-x}dx=\Gamma(s)$.
- Gaussian: $\int_{-\infty}^\infty e^{-x^2/2}dx=\sqrt{2\pi}$.
- Comparison/limit comparison tests; integral test for series: $\sum a_n$ and $\int f$ converge together for decreasing positive $f$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.integrate.quad(f, a, np.inf)` handles infinite limits via variable transformation; `points=[...]` lists known singularities. Use `sp.integrate(..., (x, 0, sp.oo))` for exact symbolic results (may return `oo` for divergent integrals).

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.integrate import quad

x = sp.symbols('x', positive=True)
for name, expr, lims in (("1/x^2 on [1,inf)", 1 / x**2, (1, sp.oo)), ("1/x on [1,inf)", 1 / x, (1, sp.oo)),
                         ("1/sqrt(x) on (0,1]", 1 / sp.sqrt(x), (0, 1)), ("ln x on (0,1]", sp.log(x), (0, 1)), ("e^{-x}", sp.exp(-x), (0, sp.oo))):
    print(f"{name:>20}:", sp.integrate(expr, (x, *lims)))

# numerical behaviour of the truncated integral: 1/x diverges slowly, 1/x^2 converges
for R in (1e2, 1e4, 1e6):
    print(f"R={R:.0e}: ∫1/x = {np.log(R):.3f}, ∫1/x^2 = {1 - 1 / R:.6f}")

# Cauchy vs normal: partial means of ∫|x| p(x) dx
cauchy = lambda t: 1 / (np.pi * (1 + t**2))
for R in (10, 1e3, 1e5): print(f"R={R:.0e}: ∫_(-R)^R |x| cauchy = {2 * quad(lambda t: t * cauchy(t), 0, R)[0]:.3f}")
rng = np.random.default_rng(0)
cs = rng.standard_cauchy(10**6); ns = rng.normal(size=10**6)
print("running means at 1e3,1e6 samples:  Cauchy", cs[:10**3].mean().round(3), cs.mean().round(3), "| normal", ns[:10**3].mean().round(4), ns.mean().round(4))

# conditionally convergent: ∫_0^inf sin(x)/x dx = pi/2
print("∫ sin x / x on [0, 2000π]:", quad(lambda t: np.sinc(t / np.pi), 0, 2000 * np.pi, limit=5000)[0], "| pi/2 =", np.pi / 2)

# singular endpoint handled by quad
print("∫_0^1 1/sqrt(x) dx =", quad(lambda t: 1 / np.sqrt(t), 0, 1)[0], "| ∫_0^1 ln x dx =", quad(np.log, 0, 1)[0])

# infinite limits and the Gamma function
from scipy.special import gamma
for s in (0.5, 3.0, 5.5): print(f"Gamma({s}): quad {quad(lambda t: t ** (s - 1) * np.exp(-t), 0, np.inf)[0]:.6f} | scipy {gamma(s):.6f}")

# integral test: harmonic series diverges, 1/n^2 converges
n = np.arange(1, 10**6 + 1); print("sum 1/n:", (1 / n).sum().round(3), "(~ln N + 0.577 =", (np.log(1e6) + 0.5772).round(3), ") | sum 1/n^2:", (1 / n**2).sum().round(6), "(pi^2/6 =", round(np.pi**2 / 6, 6), ")")

# Student-t with 1.5 degrees of freedom: finite mean, infinite variance
t_samples = rng.standard_t(1.5, size=10**6)
print("t(1.5) sample variances at growing n:", [np.var(t_samples[:m]).round(1) for m in (10**3, 10**5, 10**6)])
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Plugging in $\infty$ as if it were a number.
- Splitting $\int_{-\infty}^\infty$ into a symmetric limit ($\lim_R\int_{-R}^R$) when each half diverges.
- Missing an interior singularity (e.g. $\int_{-1}^1\frac{dx}{x^2}$ diverges, not $=-2$).
- Trusting numerical quadrature for divergent integrals (it returns a finite number with warnings).
- Assuming a density with finite integral has finite mean/variance.

## 9. Edge cases

- Heavy tails: Cauchy has no mean; Pareto/Student-$t$ may lack variance, making SGD noise heavy-tailed.
- $\int_1^\infty\frac{\sin x}xdx$ converges but $\int_1^\infty\left|\frac{\sin x}x\right|dx$ diverges.
- Singularities at endpoints can still be integrable ($\int_0^1\ln x$).
- Finite-sample averages of heavy-tailed variables are dominated by outliers.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/13 - Integrals|Integrals]] — integrals in general
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/01 - Limits and Continuity|Limits and Continuity]] — improper integrals are limits
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/47 - Gamma and Beta Functions|Gamma and Beta Functions]] — gamma function as an improper integral
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/15 - Multiple Integrals|Multiple Integrals]] — multiple integrals extend the idea to several variables
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/17 - Fundamental Theorem of Calculus|Fundamental Theorem of Calculus]] — evaluated with the fundamental theorem
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — heavy-tailed noise in stochastic gradients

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/13 - Integrals|Integrals]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/15 - Multiple Integrals|Multiple Integrals]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
