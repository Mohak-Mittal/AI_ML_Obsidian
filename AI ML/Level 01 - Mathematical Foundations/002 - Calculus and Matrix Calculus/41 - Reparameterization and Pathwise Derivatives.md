---
title: "Reparameterization and Pathwise Derivatives"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Reparameterization and Pathwise Derivatives

## 1. What is it?

**Reparameterization (pathwise derivative)** estimates gradients of expectations $\nabla_\phi\mathbb{E}_{z\sim q_\phi}[f(z)]$ by expressing the random variable as a deterministic, differentiable transformation of parameter-free noise: $z=g_\phi(\epsilon)$ with $\epsilon\sim p(\epsilon)$. Then $\mathbb{E}_{q_\phi}[f(z)]=\mathbb{E}_\epsilon[f(g_\phi(\epsilon))]$ and the gradient can be moved inside: $\nabla_\phi\mathbb{E}[f]=\mathbb{E}_\epsilon[\nabla_zf(g_\phi(\epsilon))\,\nabla_\phi g_\phi(\epsilon)]$. For a Gaussian: $z=\mu+\sigma\epsilon$, $\epsilon\sim\mathcal{N}(0,1)$.

Intuition: instead of asking how the *distribution* changes when parameters move, follow the *sample path*: fix the noise and see how the sample moves.

## 2. Why does it exist?

It is the **reparameterization trick** that makes Variational Autoencoders trainable with low-variance gradients, and it underlies diffusion-model training, stochastic policy gradients for continuous actions (SAC, DDPG variants), Bayesian neural network variational inference, and differentiable sampling in general. Compared with the score-function estimator it usually has far lower variance, but requires a differentiable path from parameters to samples.

## 3. When should I use it?

- VAEs (encoder outputs $\mu_\phi(x),\sigma_\phi(x)$; sample $z=\mu+\sigma\odot\epsilon$).
- Stochastic variational inference and Bayes-by-backprop.
- Continuous-action RL (soft actor-critic with tanh-squashed Gaussian policies).
- Differentiable relaxations for discrete variables (Gumbel-softmax).

## 4. How does it work?

**Common reparameterizations**: Gaussian $z=\mu+L\epsilon$ ($\Sigma=LL^\top$); log-normal $z=e^{\mu+\sigma\epsilon}$; exponential $z=-\log(u)/\lambda$; uniform location-scale; Gumbel-softmax $y=\text{softmax}((\log\pi+g)/\tau)$ with $g\sim\text{Gumbel}$; implicit reparameterization for gamma/Beta/Dirichlet via the inverse-CDF derivative.

**ELBO for VAEs**: $\mathcal{L}=\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]-\operatorname{KL}(q_\phi(z|x)\|p(z))$; the first term is differentiated by sampling $\epsilon$ and backpropagating through $z=\mu_\phi+\sigma_\phi\epsilon$.

**Variance**: for $f$ smooth, pathwise gradients have much lower variance than score-function gradients (which multiply $f$ by $\nabla\log q$).

**Requirements**: $g_\phi$ differentiable in $\phi$; $f$ differentiable in $z$ (a.e.); $\epsilon$ independent of $\phi$.

**Discrete variables**: no pathwise derivative; use score function, straight-through estimators or continuous relaxations (Gumbel-softmax, concrete distribution) accepting bias.

## 5. Syntax, rules and mathematics

- Pathwise gradient: $\nabla_\phi\mathbb{E}_{q_\phi}[f]=\mathbb{E}_\epsilon[J_{g_\phi}^\top\nabla_zf(g_\phi(\epsilon))]$.
- Gaussian: $\partial_\mu=\mathbb{E}[\nabla f]$, $\partial_\sigma=\mathbb{E}[\nabla f\cdot\epsilon]$.
- Unbiased when exchange of derivative and expectation is valid (Leibniz rule).
- Change of variables gives densities: $\log q_\phi(z)=\log p(\epsilon)-\log|\det J_{g_\phi}|$.
- Entropy of a reparameterized Gaussian: $H=\sum\log\sigma_i+\text{const}$.
- Closed-form KL between Gaussians avoids sampling for that term.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Framework switch: `torch.distributions` has `rsample()` (reparameterized) vs `sample()` (no gradient); use `.rsample()`. Monte-Carlo sample count $K$; KL annealing; logvar parameterization $\log\sigma^2$ for stability.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
# objective: E_{z ~ N(mu, sigma^2)}[ f(z) ], f(z) = sin(z) + 0.5 z^2   (known closed form)
f = lambda z: np.sin(z) + 0.5 * z ** 2; fp = lambda z: np.cos(z) + z
mu, sg = 0.5, 0.8
exact_E = lambda m, s: np.exp(-s ** 2 / 2) * np.sin(m) + 0.5 * (m ** 2 + s ** 2)
dmu = (exact_E(mu + 1e-6, sg) - exact_E(mu - 1e-6, sg)) / 2e-6; dsg = (exact_E(mu, sg + 1e-6) - exact_E(mu, sg - 1e-6)) / 2e-6
print("exact gradients:", np.round(dmu, 5), np.round(dsg, 5))

N = 100_000
eps = rng.normal(size=N); z = mu + sg * eps
path_mu = fp(z); path_sg = fp(z) * eps                                   # reparameterization (pathwise)
score_mu = f(z) * (z - mu) / sg ** 2; score_sg = f(z) * ((z - mu) ** 2 / sg ** 3 - 1 / sg)   # score function (REINFORCE)
print("pathwise  estimates:", np.round([path_mu.mean(), path_sg.mean()], 4), "| std of per-sample gradients:", np.round([path_mu.std(), path_sg.std()], 3))
print("score-fn  estimates:", np.round([score_mu.mean(), score_sg.mean()], 4), "| std of per-sample gradients:", np.round([score_mu.std(), score_sg.std()], 3))

# variance of the estimators versus the number of samples
for K in (10, 100, 1000):
    pm = [np.mean(fp(mu + sg * e)) for e in rng.normal(size=(2000, K))]
    sm = [np.mean(f(mu + sg * e) * e / sg) for e in rng.normal(size=(2000, K))]
    print(f"K={K:>4}: std pathwise {np.std(pm):.4f} | std score-function {np.std(sm):.4f}")

# VAE-style: optimize a Gaussian q to fit a target by maximizing E_q[log p(z)] + H(q) with reparameterized gradients
log_p = lambda z: -0.5 * ((z - 3.0) / 0.5) ** 2; dlog_p = lambda z: -(z - 3.0) / 0.25
m, s = 0.0, 1.0
for step in range(2000):
    e = rng.normal(size=64); zz = m + s * e
    gm = np.mean(dlog_p(zz)); gs = np.mean(dlog_p(zz) * e) + 1 / s                 # + d(entropy)/ds = 1/s
    m += 0.01 * gm; s += 0.01 * gs
print("optimized q: mean", np.round(m, 3), "std", np.round(s, 3), "(target 3.0, 0.5)")

# multivariate Gaussian reparameterization with Cholesky factor
Sigma = np.array([[1.0, 0.8], [0.8, 1.5]]); Lc = np.linalg.cholesky(Sigma); mu2 = np.array([1.0, -1.0])
zs = mu2 + rng.normal(size=(200000, 2)) @ Lc.T
print("sample covariance:\n", np.round(np.cov(zs.T), 3))

# Gumbel-softmax relaxation of a categorical variable
def gumbel_softmax(logits, tau, rng):
    g = -np.log(-np.log(rng.uniform(size=logits.shape))); y = (logits + g) / tau; y = np.exp(y - y.max(-1, keepdims=True)); return y / y.sum(-1, keepdims=True)
logits = np.log(np.array([0.2, 0.5, 0.3])); samples = gumbel_softmax(np.tile(logits, (100000, 1)), 0.1, rng)
print("Gumbel-softmax (tau=0.1) hard-sample frequencies:", np.round(np.bincount(samples.argmax(1), minlength=3) / 100000, 3), "| target [0.2 0.5 0.3]")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Using `sample()` instead of `rsample()` (no gradient flows).
- Sampling noise that depends on the parameters.
- Forgetting the $\log|\det J|$ term when computing the density of a reparameterized variable.
- Parameterizing $\sigma$ directly (can go negative); use $\log\sigma$ or softplus.
- Applying the trick to discrete variables without relaxation/estimator.
- Using a single noise sample with a high-variance objective without noting variance.

## 9. Edge cases

- Non-differentiable $f$ (indicators, rounding): pathwise gradient is zero/undefined.
- Heavy-tailed or multimodal $q$ may not have a simple reparameterization.
- Posterior collapse in VAEs is an optimization issue, not a bias of the estimator.
- Implicit reparameterization needed for gamma/Beta families.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/40 - Leibniz Integral Rule|Leibniz Integral Rule]] — Leibniz rule justifies the exchange of gradient and expectation
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/42 - Score Function Estimator|Score Function Estimator]] — score-function estimator is the alternative
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/16 - Change of Variables|Change of Variables]] — change of variables gives densities
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — stochastic gradients and variance
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/29 - Automatic Differentiation|Automatic Differentiation]] — autodiff through the sampling path
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/66 - Cholesky Decomposition|Cholesky Decomposition]] — Cholesky factor reparameterizes multivariate Gaussians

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/40 - Leibniz Integral Rule|Leibniz Integral Rule]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/42 - Score Function Estimator|Score Function Estimator]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
