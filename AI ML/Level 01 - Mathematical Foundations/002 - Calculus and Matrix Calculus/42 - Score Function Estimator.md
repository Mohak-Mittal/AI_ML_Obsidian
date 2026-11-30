---
title: "Score Function Estimator"
status: not-started
type: ai-concept
level: "Level 01 - Mathematical Foundations"
parent_topic: "002 - Calculus and Matrix Calculus"
tags:
  - ai-ml
  - ai-ml-mastery
---

# Score Function Estimator

## 1. What is it?

The **score function estimator** (also called REINFORCE or the likelihood-ratio / log-derivative trick) estimates $\nabla_\theta\mathbb{E}_{x\sim p_\theta}[f(x)]$ using only samples and the gradient of the log-probability, with no differentiation of $f$: $\nabla_\theta\mathbb{E}_{p_\theta}[f(x)]=\mathbb{E}_{p_\theta}\bigl[f(x)\,\nabla_\theta\log p_\theta(x)\bigr]$. It follows from $\nabla p=p\,\nabla\log p$ and moving the gradient under the integral.

The **score** is $\nabla_\theta\log p_\theta(x)$; it has zero mean under $p_\theta$, and its covariance is the Fisher information.

## 2. Why does it exist?

It is the estimator of choice when $f$ is non-differentiable or a black box (rewards in RL, discrete sampling, simulator outputs) or when $x$ is discrete. It gives the policy gradient theorem ($\nabla J=\mathbb{E}[\sum_t\nabla\log\pi(a_t|s_t)R]$), training of discrete latent variable models, hard attention, neural architecture search, and variational inference with non-reparameterizable families. Its major drawback is high variance, handled by baselines, control variates and variance reduction.

## 3. When should I use it?

- Policy gradient RL (REINFORCE, actor-critic).
- Discrete latent variables, hard attention, black-box rewards.
- Variational inference with discrete or non-reparameterizable $q$.
- Evolution strategies (Gaussian score with fitness-weighted perturbations).

## 4. How does it work?

**Derivation**: $\nabla\int f\,p_\theta=\int f\,\nabla p_\theta=\int f\,p_\theta\,\nabla\log p_\theta$.

**Baseline (variance reduction)**: $\nabla_\theta\mathbb{E}[f]=\mathbb{E}[(f(x)-b)\nabla\log p_\theta(x)]$ for any $b$ independent of $x$ (since $\mathbb{E}[\nabla\log p]=0$). Optimal scalar baseline $b^*=\mathbb{E}[f\|\nabla\log p\|^2]/\mathbb{E}[\|\nabla\log p\|^2]$; a simple choice is the mean of recent $f$.

**Policy gradient**: for a trajectory $\tau\sim\pi_\theta$, $\nabla J(\theta)=\mathbb{E}\bigl[\sum_t\nabla\log\pi_\theta(a_t|s_t)\,(G_t-b(s_t))\bigr]$ with return-to-go $G_t$.

**Discrete softmax example**: $p_\theta(k)=\operatorname{softmax}(\theta)_k$: $\nabla_\theta\log p(k)=\mathbf{e}_k-\mathbf{p}$.

**Evolution strategies**: $\nabla_\mu\mathbb{E}_{\epsilon}[F(\mu+\sigma\epsilon)]=\tfrac1\sigma\mathbb{E}[F(\mu+\sigma\epsilon)\epsilon]$ (finite-difference-like, gradient-free).

**Variance**: grows with the magnitude of $f$ and dimensionality; mitigated by baselines, control variates (RLOO, leave-one-out), antithetic sampling and Rao-Blackwellization.

## 5. Syntax, rules and mathematics

- $\mathbb{E}_{p_\theta}[\nabla_\theta\log p_\theta]=0$ (so adding a constant baseline keeps the estimator unbiased).
- Fisher information: $I(\theta)=\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$.
- Estimator variance $\propto\mathbb{E}[(f-b)^2\|\nabla\log p\|^2]$.
- Unbiased; works for any $f$ (even discontinuous) and discrete $x$.
- Relationship to reparameterization: both unbiased; pathwise typically lower variance when applicable.
- For Gaussian $\mathcal{N}(\mu,\sigma^2)$: score wrt $\mu$ is $(x-\mu)/\sigma^2$.

## 6. Parameters, hyperparameters and outputs

*(Only when applicable.)*

Implementation: compute `log_prob` of sampled actions, loss $=-(\text{advantage}\cdot\text{log\_prob})$ and backprop only through `log_prob` (detach the advantage/reward). Use baselines/value functions and normalize advantages.

## 7. My practical examples

```python
import numpy as np

rng = np.random.default_rng(0)
# categorical distribution with softmax parameters; reward f(k) is arbitrary and non-differentiable
theta = np.array([0.2, -0.1, 0.4]); f = np.array([1.0, 5.0, 2.0]); softmax = lambda t: np.exp(t - t.max()) / np.exp(t - t.max()).sum()
p = softmax(theta)
exact = p * (f - p @ f)                                             # d E[f] / d theta for softmax
print("exact gradient:", np.round(exact, 5))

def score_estimate(N, baseline=0.0, rng=rng):
    ks = rng.choice(3, size=N, p=p); scores = np.eye(3)[ks] - p      # grad log p(k) = e_k - p
    return ((f[ks] - baseline)[:, None] * scores).mean(0), ((f[ks] - baseline)[:, None] * scores).std(0)
est, sd = score_estimate(200_000); print("score-function estimate:", np.round(est, 4))
estb, sdb = score_estimate(200_000, baseline=p @ f); print("with baseline        :", np.round(estb, 4), "| per-sample std without/with baseline:", np.round(sd.mean(), 3), np.round(sdb.mean(), 3))

# the score has zero mean and covariance = Fisher information
ks = rng.choice(3, size=500_000, p=p); S = np.eye(3)[ks] - p
print("E[score] ≈ 0:", np.round(S.mean(0), 4), "| Fisher (cov) = diag(p) - p p^T:", np.allclose(np.cov(S.T), np.diag(p) - np.outer(p, p), atol=2e-3))

# training a policy by REINFORCE (bandit)
th = np.zeros(3); lr = 0.05; baseline = 0.0
for step in range(3000):
    pi = softmax(th); a = rng.choice(3, p=pi); reward = f[a] + 0.5 * rng.normal()
    grad = (reward - baseline) * (np.eye(3)[a] - pi); th += lr * grad; baseline += 0.05 * (reward - baseline)
print("learned policy:", np.round(softmax(th), 3), "(best arm has the highest reward: index 1)")

# non-differentiable reward on a continuous variable: indicator, d/dmu P(X > 0)
mu, sg = 0.3, 1.0; x = rng.normal(mu, sg, size=2_000_000)
est_ind = np.mean((x > 0) * (x - mu) / sg ** 2)
from scipy.stats import norm
print("score estimate of d/dmu P(X>0):", np.round(est_ind, 4), "| exact pdf:", np.round(norm.pdf(mu / sg) / sg, 4))

# evolution strategies on a black-box objective
F = lambda w: -np.sum((w - np.array([1.0, -2.0, 0.5])) ** 2); w = np.zeros(3); sigma = 0.1
for _ in range(500):
    e = rng.normal(size=(50, 3)); r = np.array([F(w + sigma * ei) for ei in e]); r = (r - r.mean()) / (r.std() + 1e-8)
    w += 0.01 / (50 * sigma) * (r[:, None] * e).sum(0)
print("ES result:", np.round(w, 2), "(target [1, -2, 0.5])")

# variance grows with reward scale; baselines remove the offset
for shift in (0, 100):
    ks = rng.choice(3, size=20000, p=p); r = f[ks] + shift
    print(f"reward offset {shift:>3}: std of per-sample gradient without baseline {((r[:, None] * (np.eye(3)[ks] - p)).std(0)).mean():.2f} | with mean baseline {(((r - r.mean())[:, None] * (np.eye(3)[ks] - p)).std(0)).mean():.2f}")
```

### Your turn

```python
# Write and test my own code here
```

## 8. Common mistakes

- Forgetting a baseline (huge variance).
- Letting gradients flow through the reward/advantage (should be detached).
- Using the score function when pathwise derivatives are available and cheaper in variance.
- Not normalizing rewards/advantages in RL.
- Baselines that depend on the sampled action introduce bias.
- Using too few samples for high-dimensional actions.

## 9. Edge cases

- Variance scales with the horizon in RL (credit assignment).
- Zero-reward/sparse reward settings give zero gradient signal.
- Heavy-tailed rewards cause unstable updates (clip or normalize).
- Importance weighting (off-policy) can explode variance.

## 10. Related concepts

- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/41 - Reparameterization and Pathwise Derivatives|Reparameterization and Pathwise Derivatives]] — reparameterization is the lower-variance alternative
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/40 - Leibniz Integral Rule|Leibniz Integral Rule]] — Leibniz rule justifies the exchange
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]] — stochastic gradient estimates
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/08 - Gradient|Gradient]] — gradient of the log-probability
- [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/44 - Smoothness and Lipschitz Continuity|Smoothness and Lipschitz Continuity]] — smoothness and variance of estimators
- [[Level 01 - Mathematical Foundations/001 - Linear Algebra/28 - Positive Semidefinite Matrix|Positive Semidefinite Matrix]] — Fisher information is a positive semidefinite covariance of scores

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

- **Previous concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/41 - Reparameterization and Pathwise Derivatives|Reparameterization and Pathwise Derivatives]]
- **Next concept:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/43 - Stochastic Gradients|Stochastic Gradients]]
- **Parent topic:** [[Level 01 - Mathematical Foundations/002 - Calculus and Matrix Calculus/00 - README|002 - Calculus and Matrix Calculus]]
- **Parent level:** Level 01 - Mathematical Foundations
