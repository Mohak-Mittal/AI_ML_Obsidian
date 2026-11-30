---
title: "Gamma and Beta Functions"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Gamma and Beta Functions

## 1. What is it?

The **Gamma function** extends the factorial to real and complex numbers: $\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$ for $\operatorname{Re}z>0$, with $\Gamma(n)=(n-1)!$, $\Gamma(z+1)=z\Gamma(z)$ and $\Gamma(\tfrac12)=\sqrt\pi$. The **Beta function** is $B(a,b)=\int_0^1t^{a-1}(1-t)^{b-1}dt=\dfrac{\Gamma(a)\Gamma(b)}{\Gamma(a+b)}$.

They are the normalizing constants of whole families of distributions: Gamma, chi-square, Student-$t$, Beta, Dirichlet, inverse-gamma, Wishart. The **digamma** $\psi(z)=\frac d{dz}\log\Gamma(z)$ and **trigamma** $\psi'(z)$ give expectations of logarithms and gradients of their log-densities.

## 2. Why does it exist?

Bayesian models with conjugate priors (Beta-Bernoulli, Dirichlet-multinomial, Gamma-Poisson, Normal-Gamma) have posteriors and marginal likelihoods expressed with $\Gamma$ and $B$. Variational inference for Dirichlet/Gamma families uses $\psi$ in the ELBO gradients; Student-$t$ and Wishart densities use $\Gamma$ in their normalization; Stirling-type asymptotics control large-count behavior.

## 3. When should I use it?

- Beta-Bernoulli and Dirichlet-multinomial Bayesian updating (marginal likelihoods).
- LDA topic models (Dirichlet priors, digamma updates in variational inference).
- Student-$t$ likelihoods, Wishart priors, Gamma priors on precisions.
- Combinatorics with non-integer arguments (generalized binomial coefficients).

## 4. How does it work?

**Integral evaluations**: $\int_0^\infty x^{a-1}e^{-bx}dx=\Gamma(a)/b^a$; $\int_0^\infty x^{2}e^{-x^2}dx=\tfrac{\sqrt\pi}4$ (sub $t=x^2$); Gaussian integral $=\Gamma(\tfrac12)$.

**Distributions**: Gamma($\alpha,\beta$): $p(x)=\frac{\beta^\alpha}{\Gamma(\alpha)}x^{\alpha-1}e^{-\beta x}$, $\mathbb{E}x=\alpha/\beta$, $\mathbb{E}\log x=\psi(\alpha)-\log\beta$. Beta($a,b$): $p(x)=\frac{x^{a-1}(1-x)^{b-1}}{B(a,b)}$, $\mathbb{E}x=\frac a{a+b}$. Dirichlet($\boldsymbol\alpha$): normalizer $\frac{\prod\Gamma(\alpha_i)}{\Gamma(\sum\alpha_i)}$.

**Conjugacy**: prior Beta($a,b$) with $k$ successes in $n$ trials gives posterior Beta($a+k,b+n-k$), marginal likelihood $\binom nk\frac{B(a+k,b+n-k)}{B(a,b)}$.

**Stirling**: $\log\Gamma(z)\approx(z-\tfrac12)\log z-z+\tfrac12\log2\pi+\frac1{12z}$; $n!\approx\sqrt{2\pi n}(n/e)^n$.

**Volume of the $n$-ball**: $V_n=\frac{\pi^{n/2}}{\Gamma(n/2+1)}$.

## 5. Syntax, rules and mathematics

- $\Gamma(z+1)=z\Gamma(z)$; reflection $\Gamma(z)\Gamma(1-z)=\frac\pi{\sin\pi z}$.
- $B(a,b)=B(b,a)$; $B(a,b)=\int_0^\infty\frac{t^{a-1}}{(1+t)^{a+b}}dt$.
- $\psi(z+1)=\psi(z)+\frac1z$; $\psi(1)=-\gamma\approx-0.5772$.
- Dirichlet moments: $\mathbb{E}\log p_i=\psi(\alpha_i)-\psi(\alpha_0)$.
- Gamma sampling: sum of $\alpha$ exponentials (integer $\alpha$); Beta from Gamma ratio: $X/(X+Y)$ with $X\sim\Gamma(a),Y\sim\Gamma(b)$.
- Student-$t$ density normalizer: $\frac{\Gamma(\frac{\nu+1}2)}{\sqrt{\nu\pi}\Gamma(\frac\nu2)}$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Use `scipy.special.gammaln`, `betaln`, `digamma`, `multigammaln` (for Wishart), `polygamma(n, x)`. Prefer log forms to avoid overflow.

## 7. My practical examples

```python
import numpy as np
from scipy import special as sps, integrate, stats

# basic identities
print("Gamma(n) = (n-1)!:", [sps.gamma(n) for n in (1, 2, 3, 4, 5)], "| Gamma(1/2) =", np.round(sps.gamma(0.5), 6), "= sqrt(pi)", np.round(np.sqrt(np.pi), 6))
a, b = 2.3, 4.1
print("B(a,b) = G(a)G(b)/G(a+b):", np.isclose(sps.beta(a, b), sps.gamma(a) * sps.gamma(b) / sps.gamma(a + b)))
print("recurrence Gamma(z+1) = z Gamma(z):", np.isclose(sps.gamma(3.7), 2.7 * sps.gamma(2.7)), "| reflection:", np.isclose(sps.gamma(0.3) * sps.gamma(0.7), np.pi / np.sin(0.3 * np.pi)))
print("∫ x^2 e^{-x^2} dx over (0,∞) = sqrt(pi)/4:", np.round(integrate.quad(lambda x: x**2 * np.exp(-x**2), 0, np.inf)[0], 8), np.round(np.sqrt(np.pi) / 4, 8))

# expectation of log x for a Gamma variable uses digamma
rng = np.random.default_rng(0); alpha, beta = 3.5, 2.0
x = rng.gamma(alpha, 1 / beta, size=2_000_000)
print("E[log x] Monte Carlo:", np.round(np.log(x).mean(), 4), "| digamma formula:", np.round(sps.digamma(alpha) - np.log(beta), 4))

# Dirichlet: E[log p_i] and the normalizer
alpha_v = np.array([2.0, 5.0, 1.5]); P = rng.dirichlet(alpha_v, size=500000)
print("E[log p]:", np.round(np.log(P).mean(0), 4), "| formula:", np.round(sps.digamma(alpha_v) - sps.digamma(alpha_v.sum()), 4))
logZ = sps.gammaln(alpha_v).sum() - sps.gammaln(alpha_v.sum()); print("Dirichlet log normalizer:", np.round(logZ, 4))

# Beta-Bernoulli conjugacy and the marginal likelihood
a0, b0, n, k = 2.0, 3.0, 20, 14
post = stats.beta(a0 + k, b0 + n - k)
print("posterior mean:", np.round(post.mean(), 4), "= (a+k)/(a+b+n):", np.round((a0 + k) / (a0 + b0 + n), 4))
print("log marginal likelihood:", np.round(sps.gammaln(n + 1) - sps.gammaln(k + 1) - sps.gammaln(n - k + 1) + sps.betaln(a0 + k, b0 + n - k) - sps.betaln(a0, b0), 4),
      "| scipy betabinom:", np.round(stats.betabinom(n, a0, b0).logpmf(k), 4))

# Beta from a ratio of Gamma variables
X, Y = rng.gamma(2.3, size=400000), rng.gamma(4.1, size=400000); ratio = X / (X + Y)
print("Beta via Gamma ratio: mean", np.round(ratio.mean(), 4), "vs", np.round(2.3 / 6.4, 4), "| KS test p-value:", np.round(stats.kstest(ratio[:5000], stats.beta(2.3, 4.1).cdf).pvalue, 3))

# Stirling's approximation error
for n in (5, 20, 100): print(f"n={n:>3}: log n! = {sps.gammaln(n + 1):.5f}, Stirling {(n + 0.5) * np.log(n) - n + 0.5 * np.log(2 * np.pi) :.5f}, with 1/(12n) {(n + 0.5) * np.log(n) - n + 0.5 * np.log(2 * np.pi) + 1 / (12 * n):.5f}")

# ball volume peaks in dimension 5
V = lambda n: np.pi ** (n / 2) / sps.gamma(n / 2 + 1)
print("unit-ball volume by dimension 1..12:", np.round([V(n) for n in range(1, 13)], 3))

# a gradient with digamma: maximum-likelihood for a Gamma shape via Newton steps
data = rng.gamma(4.0, 1.5, size=50000); s = np.log(data.mean()) - np.log(data).mean()
k_hat = 1.0
for _ in range(20): k_hat -= (np.log(k_hat) - sps.digamma(k_hat) - s) / (1 / k_hat - sps.polygamma(1, k_hat))
print("Gamma shape MLE via digamma/trigamma Newton:", np.round(k_hat, 3), "(true 4.0)")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using factorials/gamma directly for large arguments (overflow); use `gammaln`.
- Mixing up Gamma parameterizations: shape-rate vs shape-scale.
- Evaluating $B(a,b)$ for tiny/huge arguments without `betaln`.
- Forgetting that $\Gamma(n)=(n-1)!$ (off-by-one).
- Applying Stirling for very small arguments.

## 9. Edge cases

- Poles at non-positive integers; Gamma is negative on $(-1,0)$.
- $\Gamma$ grows super-exponentially; products of Gamma values underflow/overflow quickly.
- Dirichlet with $\alpha_i<1$ concentrates mass near simplex corners (sparse draws).
- Small parameters make Beta/Dirichlet sampling numerically delicate (underflow to exact 0/1).

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/46 - Special Functions|Special Functions]] — special functions overview
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/14 - Definite and Improper Integrals|Definite and Improper Integrals]] — defined by an improper integral
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/13 - Integrals|Integrals]] — integral techniques used in the derivations
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/16 - Change of Variables|Change of Variables]] — substitutions in Beta/Gamma integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/12 - Multivariate Taylor Expansion|Multivariate Taylor Expansion]] — Stirling and Taylor expansions
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/40 - Leibniz Integral Rule|Leibniz Integral Rule]] — differentiating under the integral gives digamma moments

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/46 - Special Functions|Special Functions]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/48 - Softmax and Log-Sum-Exp Derivatives|Softmax and Log-Sum-Exp Derivatives]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
