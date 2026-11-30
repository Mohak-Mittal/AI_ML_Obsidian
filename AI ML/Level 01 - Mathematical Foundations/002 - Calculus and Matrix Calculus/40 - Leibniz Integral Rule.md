---
title: "Leibniz Integral Rule"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Leibniz Integral Rule

## 1. What is it?

The **Leibniz integral rule** differentiates an integral whose limits and integrand depend on a parameter: $\dfrac{d}{dt}\displaystyle\int_{a(t)}^{b(t)}f(x,t)\,dx=f(b(t),t)\,b'(t)-f(a(t),t)\,a'(t)+\int_{a(t)}^{b(t)}\frac{\partial f}{\partial t}(x,t)\,dx.$ For fixed limits: $\frac d{dt}\int_a^bf(x,t)dx=\int_a^b\partial_tf\,dx$ ("differentiation under the integral sign"), valid under mild regularity (e.g. $\partial_tf$ continuous or dominated by an integrable function, Lebesgue's dominated convergence theorem).

In probability: $\dfrac{d}{d\theta}\mathbb{E}_{p_\theta}[g(X)]=\dfrac d{d\theta}\int g(x)p_\theta(x)dx$, and the rule says when you may swap derivative and expectation.

## 2. Why does it exist?

Swapping derivative and integral is the key step in deriving gradients of expectations: the score-function (REINFORCE) estimator, reparameterization gradients, derivatives of log-partition functions ($\nabla\log Z=\mathbb{E}[\nabla\log\tilde p]$), Fisher information, sensitivity analysis and differentiable simulation. When the swap is invalid (discontinuous integrands, moving boundaries), extra boundary terms appear.

## 3. When should I use it?

- Gradient of expected loss/objective w.r.t. distribution parameters.
- Moment generating/cumulant functions: derivatives give moments.
- Derivative of the log-partition function and exponential-family identities.
- Sensitivity of integrals with parameter-dependent domains (e.g. truncated distributions).

## 4. How does it work?

**Moving limits**: $F(t)=\int_0^{t}e^{-tx}dx=\frac{1-e^{-t^2}}t$. Leibniz: $F'(t)=e^{-t\cdot t}\cdot1+\int_0^t(-x)e^{-tx}dx$.

**Exponential family**: $p_\theta(x)=h(x)e^{\theta^\top T(x)-A(\theta)}$ with $A(\theta)=\log\int h\,e^{\theta^\top T}dx$. Differentiate under the integral: $\nabla A=\mathbb{E}_\theta[T(X)]$, $\nabla^2A=\operatorname{Cov}_\theta[T(X)]$ (so $A$ is convex). 

**Gaussian trick**: $\frac{d}{d\mu}\mathbb{E}[g(X)]=\mathbb{E}[g(X)\frac{X-\mu}{\sigma^2}]$ (Stein-type identity) obtained by differentiating the density.

**Failure example**: $g(x)=\mathbf{1}[x>0]$ with $X\sim\mathcal{N}(\theta,1)$: $\mathbb{E}g=\Phi(\theta)$ differentiable though $g$ is not; the pathwise derivative $\mathbb{E}[g'(X)]=0$ is wrong because the discontinuity contributes a boundary term; the score-function form gives the right answer.

**Conditions**: $f(x,t)$ and $\partial_tf(x,t)$ continuous (Riemann), or $|\partial_tf|\le G(x)$ integrable (Lebesgue).

## 5. Syntax, rules and mathematics

- Fixed limits: $\frac d{dt}\int_a^bf=\int_a^b\partial_tf$.
- Variable limits: boundary terms $f(b,t)b'-f(a,t)a'$.
- Multivariate version: $\frac d{dt}\int_{\Omega(t)}f\,d\mathbf{x}=\int_{\Omega(t)}\partial_tf\,d\mathbf{x}+\int_{\partial\Omega(t)}f\,\mathbf{v}\cdot\mathbf{n}\,dS$ (Reynolds transport theorem).
- Exponential-family: $\nabla A(\theta)=\mathbb{E}[T]$, $\nabla^2A(\theta)=\operatorname{Cov}[T]$.
- Score function has zero mean: $\mathbb{E}_{p_\theta}[\nabla_\theta\log p_\theta]=0$.
- Fisher information: $I(\theta)=\mathbb{E}[(\nabla\log p)^2]=-\mathbb{E}[\nabla^2\log p]$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Check conditions before swapping derivative and integral; validate numerically with quadrature and finite differences (`scipy.integrate.quad`).

## 7. My practical examples

```python
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy import stats

# variable limit and parameter-dependent integrand
t, x_ = sp.symbols('t x', positive=True)
F = sp.integrate(sp.exp(-t * x_), (x_, 0, t))
lhs = sp.diff(F, t)
rhs = sp.exp(-t * t) * 1 + sp.integrate(sp.diff(sp.exp(-t * x_), t), (x_, 0, t))
print("Leibniz rule holds:", sp.simplify(lhs - rhs) == 0)

# numeric check of differentiation under the integral sign
I = lambda th: quad(lambda x: np.exp(-th * x**2) * np.cos(x), 0, 3)[0]
th0, h = 0.8, 1e-5
analytic = quad(lambda x: -x**2 * np.exp(-th0 * x**2) * np.cos(x), 0, 3)[0]
print("dI/dtheta numeric:", np.round((I(th0 + h) - I(th0 - h)) / (2 * h), 8), "| under the integral:", np.round(analytic, 8))

# exponential family: the log-partition derivatives give mean and variance. Poisson: A(theta) = exp(theta)
theta = 0.7; lam = np.exp(theta); kmax = 100; ks = np.arange(kmax)
from scipy.special import gammaln
logp = lambda th: ks * th - np.exp(th) - gammaln(ks + 1)
A = lambda th: np.log(np.sum(np.exp(ks * th - gammaln(ks + 1))))
print("A'(theta) numeric:", np.round((A(theta + 1e-5) - A(theta - 1e-5)) / 2e-5, 6), "= E[T] = lambda:", np.round(lam, 6))
print("A''(theta) numeric:", np.round((A(theta + 1e-4) - 2 * A(theta) + A(theta - 1e-4)) / 1e-8, 4), "= Var[T] = lambda:", np.round(lam, 4))

# score function has zero mean and its variance is the Fisher information (Gaussian mean)
rng = np.random.default_rng(0); mu, sg = 1.0, 2.0; xs = rng.normal(mu, sg, size=2_000_000)
score = (xs - mu) / sg**2
print("E[score] ≈ 0:", np.round(score.mean(), 4), "| Var[score] ≈ 1/sigma^2 =", np.round(score.var(), 4), "vs", 1 / sg**2)

# derivative of an expectation: d/dmu E[g(X)] = E[g(X) (X-mu)/sigma^2]
g = lambda z: np.sin(z) + z**2
print("score-function estimate:", np.round(np.mean(g(xs) * score), 4), "| quadrature d/dmu E[g]:", np.round(
    (quad(lambda z: g(z) * stats.norm.pdf(z, mu + 1e-5, sg), -20, 20)[0] - quad(lambda z: g(z) * stats.norm.pdf(z, mu - 1e-5, sg), -20, 20)[0]) / 2e-5, 4))

# discontinuous integrand: pathwise derivative misses the boundary term, score function does not
step = lambda z: (z > 0).astype(float)
print("true d/dtheta P(X>0) at theta=0 is the density at 0:", np.round(stats.norm.pdf(0.0), 4), "| the pathwise estimate E[g'(X)] = 0 misses the jump at 0")
z = rng.normal(0, 1, 4_000_000); print("score-function estimate of d/dtheta P(Z+theta>0) at theta=0:", np.round(np.mean(step(z) * z), 4), "(= pdf(0) ≈ 0.3989)")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Swapping derivative and integral when the integrand is not smooth/dominated (boundary terms are lost).
- Forgetting the boundary terms for parameter-dependent limits.
- Applying the pathwise derivative to discontinuous functions.
- Assuming the exchange holds for improper integrals without checking uniform convergence.
- Mixing up $\partial_\theta$ of the density (score trick) and of the integrand.

## 9. Edge cases

- Heavy-tailed integrands may violate the domination condition (derivatives of expectations may not exist).
- Parameter-dependent support (e.g. $\operatorname{Uniform}(0,\theta)$): extra boundary terms from the moving limit.
- Non-smooth costs (ReLU, indicators) need care or smoothing.
- Discrete variables: sums instead of integrals; use score function or relaxations.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/17 - Fundamental Theorem of Calculus|Fundamental Theorem of Calculus]] — fundamental theorem for variable limits
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/41 - Reparameterization and Pathwise Derivatives|Reparameterization and Pathwise Derivatives]] — reparameterization gradients rely on this swap
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/42 - Score Function Estimator|Score Function Estimator]] — score function estimator derived by differentiating the density
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/13 - Integrals|Integrals]] — basic integrals
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/14 - Definite and Improper Integrals|Definite and Improper Integrals]] — improper integrals and domination
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/47 - Gamma and Beta Functions|Gamma and Beta Functions]] — gamma/beta functions via parameter derivatives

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/39 - Lagrange Multipliers|Lagrange Multipliers]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/41 - Reparameterization and Pathwise Derivatives|Reparameterization and Pathwise Derivatives]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
