---
title: "Special Functions"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Special Functions

## 1. What is it?

**Special functions** are named functions defined by integrals, series or differential equations that arise repeatedly in mathematics and ML but are not elementary: **Gamma** $\Gamma(z)$ and **Beta** $B(a,b)$, **error function** $\operatorname{erf}$, **digamma/polygamma**, **Bessel** functions, **logistic/softplus**, **log-sum-exp**, **hypergeometric** functions, **Lambert W**, **incomplete gamma/beta** (CDFs of gamma/beta/chi-square/binomial), **Gaussian CDF** $\Phi$, **zeta**, **polylogarithm**.

They provide closed forms and numerically stable implementations for normalizing constants, CDFs, moments and expectations: the Gaussian CDF via $\operatorname{erf}$, Student-$t$ and Beta normalizers via Gamma functions, KL divergences between Gamma/Dirichlet distributions via digamma, von Mises (Bessel $I_0$), Matérn kernels (Bessel $K_\nu$), and activation functions like GELU ($x\Phi(x)$).

## 2. Why does it exist?

ML code calls these functions constantly (`scipy.special`, `torch.special`, `jax.scipy.special`). Knowing their definitions, derivatives, and stable log-forms (`gammaln`, `log_ndtr`, `logsumexp`) prevents overflow and loss of precision, and their derivatives (digamma, polygamma) appear in gradients of Dirichlet/Gamma likelihoods and variational inference.

## 3. When should I use it?

- Probability distributions: densities, CDFs, normalizers.
- Activation functions (GELU, erf-based) and kernels (Matérn, RBF).
- Variational inference with Dirichlet/Gamma/Beta families.
- Stable numerical computation of tails and log-probabilities.

## 4. How does it work?

**Key definitions and facts**
- $\operatorname{erf}(x)=\frac2{\sqrt\pi}\int_0^xe^{-t^2}dt$; $\Phi(x)=\tfrac12\bigl(1+\operatorname{erf}(x/\sqrt2)\bigr)$.
- $\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}dt$; $\Gamma(n)=(n-1)!$; $\Gamma(\tfrac12)=\sqrt\pi$.
- $\psi(z)=\frac d{dz}\log\Gamma(z)$ (digamma); $\psi'(z)$ trigamma.
- $B(a,b)=\frac{\Gamma(a)\Gamma(b)}{\Gamma(a+b)}$.
- Logistic $\sigma(x)=\frac1{1+e^{-x}}$; softplus $\log(1+e^x)$; $\sigma'=\sigma(1-\sigma)$.
- Modified Bessel $I_\nu$: von Mises normalizer $2\pi I_0(\kappa)$.
- Lambert $W$: solves $we^w=x$.
- Stirling: $\log\Gamma(z)\approx(z-\tfrac12)\log z-z+\tfrac12\log2\pi$.

**Stable log-forms**: `gammaln`, `betaln`, `log_ndtr` (log of the normal CDF, accurate for large negative arguments), `logsumexp`, `log1p`, `expm1`.

**Derivatives**: $\frac d{dx}\operatorname{erf}=\frac2{\sqrt\pi}e^{-x^2}$; $\frac d{dz}\log\Gamma=\psi$; $\frac d{dx}\log\Phi(x)=\phi(x)/\Phi(x)$ (inverse Mills ratio).

## 5. Syntax, rules and mathematics

- $\Gamma(z+1)=z\Gamma(z)$; reflection $\Gamma(z)\Gamma(1-z)=\pi/\sin\pi z$.
- Duplication/Legendre relations; $\psi(z+1)=\psi(z)+1/z$.
- Incomplete gamma $P(a,x)$ is the CDF of Gamma($a$,1) and chi-square: $\chi^2_k$ CDF $=P(k/2,x/2)$.
- Regularized incomplete beta $I_x(a,b)$ is the Beta CDF and binomial/Student-$t$ tail.
- $\operatorname{erf}(x)\to1$ exponentially fast: $1-\operatorname{erf}(x)\approx\frac{e^{-x^2}}{x\sqrt\pi}$.
- Gauss-Hermite quadrature integrates against $e^{-x^2}$ weights.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

`scipy.special`: `gamma, gammaln, digamma, polygamma, beta, betaln, erf, erfc, erfinv, ndtr, log_ndtr, ive, kve, expit, logit, lambertw, gammainc, betainc`. Use `erfc` for tails, `ive` (exponentially scaled) for large arguments.

## 7. My practical examples

```python
import numpy as np
from scipy import special as sps, integrate, stats

# definitions and checks by quadrature
print("Gamma(5) =", sps.gamma(5), "| integral:", np.round(integrate.quad(lambda t: t**4 * np.exp(-t), 0, np.inf)[0], 6), "| Gamma(1/2)^2 =", np.round(sps.gamma(0.5) ** 2, 6), "= pi")
print("Beta(2.5, 1.5):", np.round(sps.beta(2.5, 1.5), 6), "| integral:", np.round(integrate.quad(lambda t: t**1.5 * (1 - t) ** 0.5, 0, 1)[0], 6))
print("erf via integral:", np.round(2 / np.sqrt(np.pi) * integrate.quad(lambda t: np.exp(-t**2), 0, 1.3)[0], 8), "| scipy:", np.round(sps.erf(1.3), 8))
print("Normal CDF Φ(1.5):", np.round(0.5 * (1 + sps.erf(1.5 / np.sqrt(2))), 8), "|", np.round(stats.norm.cdf(1.5), 8))

# derivatives: digamma is d/dz log Gamma
z = 2.7; h = 1e-6
print("digamma:", np.round(sps.digamma(z), 7), "| numeric d/dz gammaln:", np.round((sps.gammaln(z + h) - sps.gammaln(z - h)) / (2 * h), 7))

# stable log forms: gamma overflows, gammaln does not; log_ndtr stays accurate for extreme tails
print("gamma(200):", sps.gamma(200), "| gammaln(200) =", np.round(sps.gammaln(200), 3))
print("log Φ(-40): naive", np.log(stats.norm.cdf(-40.0)), "| log_ndtr:", np.round(sps.log_ndtr(-40.0), 3))
print("1 - erf(6) loses precision:", 1 - sps.erf(6), "| erfc(6):", sps.erfc(6))

# KL divergence between Dirichlets uses gammaln and digamma
def kl_dirichlet(a, b):
    a0, b0 = a.sum(), b.sum()
    return sps.gammaln(a0) - sps.gammaln(a).sum() - sps.gammaln(b0) + sps.gammaln(b).sum() + ((a - b) * (sps.digamma(a) - sps.digamma(a0))).sum()
a, b = np.array([2.0, 3.0, 1.5]), np.array([1.0, 1.0, 1.0])
samples = np.random.default_rng(0).dirichlet(a, size=400000)
mc = np.mean(stats.dirichlet(a).logpdf(samples.T) - stats.dirichlet(b).logpdf(samples.T))
print("KL(Dir(a)||Dir(b)) closed form:", np.round(kl_dirichlet(a, b), 4), "| Monte Carlo:", np.round(mc, 4))

# CDF identities: chi-square CDF is a regularized incomplete gamma, Beta CDF is the incomplete beta
print("chi2 CDF vs gammainc:", np.round(stats.chi2(5).cdf(4.0), 8), np.round(sps.gammainc(2.5, 2.0), 8))
print("Beta CDF vs betainc :", np.round(stats.beta(2, 3).cdf(0.4), 8), np.round(sps.betainc(2, 3, 0.4), 8))

# GELU and its tail behavior, softplus/logistic derivatives
gelu = lambda v: v * 0.5 * (1 + sps.erf(v / np.sqrt(2)))
print("GELU at -3, 0, 3:", np.round(gelu(np.array([-3.0, 0, 3.0])), 5), "| sigma'(0.5) =", np.round(sps.expit(0.5) * (1 - sps.expit(0.5)), 6))

# von Mises normalizer with the exponentially scaled Bessel function
kappa = 800.0; print("I0(800) overflows:", sps.iv(0, kappa), "| log I0 via ive:", np.round(np.log(sps.ive(0, kappa)) + kappa, 3))

# Lambert W and Stirling's approximation
print("W(1) =", np.round(sps.lambertw(1).real, 6), "| Stirling for log Gamma(50):", np.round((50 - 0.5) * np.log(50) - 50 + 0.5 * np.log(2 * np.pi), 4), "vs", np.round(sps.gammaln(50), 4))
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Computing `gamma`/`factorial` directly for large arguments (overflow) instead of `gammaln`.
- Using `1 - cdf` for tail probabilities (cancellation); use survival functions/`erfc`/`log_ndtr`.
- Taking `log(norm.cdf(x))` for extreme $x$ (gives $-\infty$).
- Using Bessel `iv` for large arguments (overflow); use `ive`.
- Forgetting domain restrictions (Gamma poles at non-positive integers).

## 9. Edge cases

- $\Gamma$ has poles at $0,-1,-2,\dots$; $\psi$ too.
- `erfinv` near $\pm1$ is ill-conditioned.
- Beta function with tiny parameters underflows; use `betaln`.
- Different libraries parametrize Gamma/Beta/Wishart differently (shape/rate vs shape/scale).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/47 - Gamma and Beta Functions|Gamma and Beta Functions]] — gamma and beta functions in depth
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/48 - Softmax and Log-Sum-Exp Derivatives|Softmax and Log-Sum-Exp Derivatives]] — softmax and log-sum-exp
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/49 - Sigmoid and Tanh Derivatives|Sigmoid and Tanh Derivatives]] — sigmoid and tanh
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/13 - Integrals|Integrals]] — special functions defined by integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/14 - Definite and Improper Integrals|Definite and Improper Integrals]] — improper integrals define $\Gamma$
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/11 - Taylor Series|Taylor Series]] — Taylor/Stirling series for asymptotics
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/80 - Numerical Stability|Numerical Stability]] — stable numerical formulas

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/45 - Convex Functions and Derivatives|Convex Functions and Derivatives]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/47 - Gamma and Beta Functions|Gamma and Beta Functions]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
